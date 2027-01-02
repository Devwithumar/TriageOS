"""Phase 1 smoke tests — run with voice (8000) and conversation (8001) services up."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

import httpx
import websockets
from pydantic import ValidationError

from libs.ai.conversation_intelligence import detect_dialogue_act, detect_intent
from libs.ai.llm import CompletionResult
from libs.ai.config import LLMConfig
from libs.ai.proposal_adapter import (
    ProposalAdapter,
    ProposalAdapterError,
    _post_with_retries,
    parse_proposal_payload,
)
from libs.ai.proposal_adapter import ProposalCompletion
from libs.ai.proposal_fallback import build_recovery_proposal
from libs.conversation.contracts import (
    ConversationState,
    DialogueAct,
    ExtractedSlot,
    IntentClassification,
    IntentName,
    ReceptionistState,
)
from libs.conversation.domain import (
    CaptureSlotCommand,
    AvailabilityResultData,
    AvailabilitySlotRecord,
    ConversationContextUpdatedEvent,
    ConversationSession,
    ConversationState as DomainConversationState,
    DomainInvariantError,
    OperationName,
    OperationRequestedEvent,
    OperationStartedEvent,
    OperationSucceededEvent,
    ProviderResultRecord,
    RequestOperationCommand,
    SlotCapturedEvent,
    SlotRecord,
    SlotSource,
    StartOperationCommand,
    StartWorkflowCommand,
    StaleOperationResultError,
    TaskName,
    TaskCancelledEvent,
    WorkflowStartedEvent,
    WorkflowState,
    command_to_event,
    reduce_session,
    reduce_state,
)
from libs.conversation.workflow import apply_receptionist_turn
from libs.conversation.transitions import TRANSITION_TABLE, transition_for
from libs.conversation.orchestrator import ConversationOrchestrator
from libs.conversation.persistence import (
    InMemorySessionRepository,
    PersistenceConflictError,
)
from libs.conversation.proposals import (
    ConversationProposal,
    ProposalConfidenceBand,
    ProposalValidationError,
    ProposedSlot,
    ToolSelectionProposal,
    validate_proposal,
)
from libs.conversation.provider_matching import resolve_provider_reference
from libs.conversation.tool_contracts import (
    ProviderRecord,
    ProviderSearchOutput,
    SearchProvidersInput,
    ToolContractError,
    ToolRequest,
    ToolResult,
    ToolResultStatus,
)
from services.conversation.app.agent import (
    _extract_location_hint,
    _guard_generated_reply,
    generate_reply,
)
from services.conversation.app.canonical_engine import CanonicalConversationEngine
from services.conversation.app.provider_directory import (
    Provider,
    ProviderDirectory,
    ProviderDirectoryError,
    ProviderDirectoryTimeout,
    ProviderSearchResult,
)
from services.conversation.app.practice_profile import PracticeProfileLookup
from services.conversation.app.scheduling import (
    AppointmentDetails,
    GoogleAccessTokenProvider,
    GoogleCalendarSchedulingService,
    MockSchedulingService,
    UnavailableSchedulingService,
    build_scheduling_service,
)

VOICE_URL = os.getenv("TRIAGEOS_VOICE_URL", "http://localhost:8000")
CONVERSATION_URL = os.getenv("TRIAGEOS_CONVERSATION_URL", "http://localhost:8001")
WS_BASE = os.getenv("TRIAGEOS_WS_BASE", "ws://localhost:8000")


@dataclass
class Results:
    passed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def ok(self, name: str) -> None:
        self.passed.append(name)
        print(f"  PASS  {name}")

    def fail(self, name: str, detail: str) -> None:
        self.failed.append(f"{name}: {detail}")
        print(f"  FAIL  {name} — {detail}")

    def warn(self, name: str, detail: str) -> None:
        self.warnings.append(f"{name}: {detail}")
        print(f"  WARN  {name} — {detail}")


def test_domain_contracts(results: Results) -> None:
    try:
        state = DomainConversationState(session_id="domain_smoke")
        state = reduce_state(
            state,
            WorkflowStartedEvent(
                aggregate_id=state.session_id,
                aggregate_version=1,
                correlation_id="corr-domain",
                task=TaskName.APPOINTMENT_REQUEST,
            ),
        )
        state = reduce_state(
            state,
            SlotCapturedEvent(
                aggregate_id=state.session_id,
                aggregate_version=2,
                correlation_id="corr-domain",
                slot="location",
                value="Lagos",
                source="user_explicit",
                confidence=1,
            ),
        )
        state = reduce_state(
            state,
            OperationRequestedEvent(
                aggregate_id=state.session_id,
                aggregate_version=3,
                correlation_id="corr-domain",
                request_id="req-provider-1",
                operation=OperationName.SEARCH_PROVIDERS,
                requested_state_version=2,
                idempotency_key="idem-provider-1",
            ),
        )
        state = reduce_state(
            state,
            OperationStartedEvent(
                aggregate_id=state.session_id,
                aggregate_version=4,
                correlation_id="corr-domain",
                request_id="req-provider-1",
            ),
        )
        state = reduce_state(
            state,
            OperationSucceededEvent(
                aggregate_id=state.session_id,
                aggregate_version=5,
                correlation_id="corr-domain",
                request_id="req-provider-1",
                requested_state_version=2,
            ),
        )
        if state.workflow_state != WorkflowState.SELECTING_PROVIDER or state.pending_operation:
            results.fail("domain contracts", "successful provider operation did not advance state")
            return
        try:
            reduce_state(
                state,
                OperationSucceededEvent(
                    aggregate_id=state.session_id,
                    aggregate_version=6,
                    correlation_id="corr-domain",
                    request_id="req-provider-1",
                    requested_state_version=2,
                ),
            )
            results.fail("domain contracts", "stale operation result was accepted")
            return
        except StaleOperationResultError:
            pass
        try:
            DomainConversationState(
                session_id="invalid-domain",
                active_task=TaskName.APPOINTMENT_REQUEST,
                workflow_state=WorkflowState.IDLE,
            )
            results.fail("domain contracts", "invalid idle state was accepted")
            return
        except (DomainInvariantError, ValidationError):
            pass
        cancelled = reduce_state(
            state,
            TaskCancelledEvent(
                aggregate_id=state.session_id,
                aggregate_version=6,
                correlation_id="corr-domain",
                reason="user cancelled the request",
            ),
        )
        if cancelled.workflow_state != WorkflowState.CANCELLED or cancelled.active_task != TaskName.NONE:
            results.fail("domain contracts", "cancellation did not clear the active task")
            return
        results.ok("domain contracts")
    except Exception as exc:
        results.fail("domain contracts", str(exc))


def test_transition_table(results: Results) -> None:
    try:
        session = ConversationSession.create("transition_smoke")
        start = StartWorkflowCommand(
            session_id=session.session_id,
            expected_state_version=0,
            correlation_id="corr-transition",
            task=TaskName.APPOINTMENT_REQUEST,
        )
        session = reduce_session(session, command_to_event(session.state, start))
        capture = CaptureSlotCommand(
            session_id=session.session_id,
            expected_state_version=session.state.state_version,
            correlation_id="corr-transition",
            slot="location",
            value="Lagos",
            source="user_explicit",
            confidence=1,
        )
        session = reduce_session(session, command_to_event(session.state, capture))
        request = RequestOperationCommand(
            session_id=session.session_id,
            expected_state_version=session.state.state_version,
            correlation_id="corr-transition",
            request_id="req-transition-1",
            operation=OperationName.SEARCH_PROVIDERS,
            idempotency_key="idem-transition-1",
        )
        session = reduce_session(session, command_to_event(session.state, request))
        start_operation = StartOperationCommand(
            session_id=session.session_id,
            expected_state_version=session.state.state_version,
            correlation_id="corr-transition",
            request_id="req-transition-1",
        )
        session = reduce_session(session, command_to_event(session.state, start_operation))
        decision = transition_for(
            session.state,
            OperationSucceededEvent(
                aggregate_id=session.session_id,
                aggregate_version=session.state.state_version + 1,
                correlation_id="corr-transition",
                request_id="req-transition-1",
                requested_state_version=2,
            ),
        )
        if decision.target_state != WorkflowState.SELECTING_PROVIDER:
            results.fail("transition table", "provider success transition is incorrect")
            return
        if len(TRANSITION_TABLE) < 10:
            results.fail("transition table", "transition table is incomplete")
            return
        results.ok("transition table")
    except Exception as exc:
        results.fail("transition table", str(exc))


def test_tool_and_persistence_contracts(results: Results) -> None:
    try:
        request = ToolRequest(
            request_id="tool-request-1",
            session_id="tool-session",
            operation=OperationName.SEARCH_PROVIDERS,
            requested_state_version=3,
            idempotency_key="tool-idem-1",
            correlation_id="tool-correlation-1",
            input=SearchProvidersInput(care_setting="hospital", location="Lagos"),
        )
        result = ToolResult(
            request_id=request.request_id,
            session_id=request.session_id,
            operation=request.operation,
            requested_state_version=request.requested_state_version,
            correlation_id=request.correlation_id,
            status=ToolResultStatus.SUCCEEDED,
            output=ProviderSearchOutput(
                resolved_location="Lagos, Nigeria",
                providers=[
                    ProviderRecord(
                        provider_id="osm:node:1",
                        name="Verified Hospital",
                        category="hospital",
                        source="test-directory",
                        observed_at=request.created_at,
                    )
                ],
            ),
        )
        if result.output is None or result.output.tool_name != request.operation:
            results.fail("tool and persistence contracts", "typed tool output was not preserved")
            return
        try:
            ToolResult(
                request_id=request.request_id,
                session_id=request.session_id,
                operation=request.operation,
                requested_state_version=request.requested_state_version,
                correlation_id=request.correlation_id,
                status=ToolResultStatus.FAILED,
            )
            results.fail("tool and persistence contracts", "failed result without error was accepted")
            return
        except (ToolContractError, ValidationError):
            pass

        repository = InMemorySessionRepository()
        session = repository.create("persist-session")
        start_command = StartWorkflowCommand(
            session_id=session.session_id,
            expected_state_version=0,
            correlation_id="persist-correlation",
            task=TaskName.APPOINTMENT_REQUEST,
        )
        event = command_to_event(session.state, start_command)
        first_commit = repository.commit(session.session_id, 0, event)
        replay = repository.commit(session.session_id, 0, event)
        if not replay.idempotent_replay or first_commit.session.state.state_version != 1:
            results.fail("tool and persistence contracts", "duplicate event was not idempotent")
            return
        try:
            repository.commit(session.session_id, 0, event.model_copy(update={"event_id": "different-event"}))
            results.fail("tool and persistence contracts", "stale persistence write was accepted")
            return
        except PersistenceConflictError:
            pass
        results.ok("tool and persistence contracts")
    except Exception as exc:
        results.fail("tool and persistence contracts", str(exc))


def test_proposal_validation(results: Results) -> None:
    try:
        state = DomainConversationState(session_id="proposal-session")
        proposal = ConversationProposal(
            session_id=state.session_id,
            based_on_state_version=state.state_version,
            correlation_id="proposal-correlation",
            intent=IntentName.APPOINTMENT_REQUEST,
            dialogue_act="request_information",
            confidence_band=ProposalConfidenceBand.HIGH,
            requested_task=TaskName.APPOINTMENT_REQUEST,
            slots=[
                ProposedSlot(name="care_setting", value="hospital", source="user_explicit", confidence=1),
                ProposedSlot(name="location", value="Lagos", source="user_explicit", confidence=1),
                ProposedSlot(name="appointment_reason", value="general consultation", source="user_explicit", confidence=1),
            ],
            tool_selection=ToolSelectionProposal(operation=OperationName.SEARCH_PROVIDERS),
            response_draft="I’ll look for verified options.",
        )
        validated = validate_proposal(state, proposal)
        if len(validated.commands) != 5 or [command.expected_state_version for command in validated.commands] != [0, 1, 2, 3, 4]:
            results.fail("proposal validation", "valid proposal did not produce sequential commands")
            return
        for invalid in (
            proposal.model_copy(update={"based_on_state_version": 1}),
            proposal.model_copy(update={"confidence_band": ProposalConfidenceBand.LOW}),
            proposal.model_copy(
                update={
                    "slots": [
                        ProposedSlot(
                            name="location",
                            value="Lagos",
                            source="model_inference",
                            confidence=1,
                        )
                    ],
                    "tool_selection": None,
                }
            ),
        ):
            try:
                validate_proposal(state, invalid)
                results.fail("proposal validation", "unsafe proposal was accepted")
                return
            except ProposalValidationError:
                pass
        results.ok("proposal validation")
    except Exception as exc:
        results.fail("proposal validation", str(exc))


def test_structured_proposal_adapter(results: Results) -> None:
    try:
        state = DomainConversationState(session_id="adapter-session")
        adapter = ProposalAdapter(LLMConfig(provider="stub", api_key=None, model="stub"))
        completion = adapter.propose(
            "I want to book an appointment",
            state,
            [],
            "adapter-correlation",
        )
        if (
            completion.proposal.session_id != state.session_id
            or completion.proposal.based_on_state_version != state.state_version
            or completion.proposal.requested_task != TaskName.APPOINTMENT_REQUEST
        ):
            results.fail("structured proposal adapter", "stub proposal metadata or task was incorrect")
            return
        valid_payload = completion.proposal.model_dump(mode="json")
        parse_proposal_payload(
            valid_payload,
            session_id=state.session_id,
            state_version=state.state_version,
            correlation_id="adapter-correlation",
        )
        for invalid_payload in (
            {**valid_payload, "session_id": "other-session"},
            {**valid_payload, "based_on_state_version": 1},
            {**valid_payload, "unexpected": True},
        ):
            try:
                parse_proposal_payload(
                    invalid_payload,
                    session_id=state.session_id,
                    state_version=state.state_version,
                    correlation_id="adapter-correlation",
                )
                results.fail("structured proposal adapter", "invalid structured output was accepted")
                return
            except ProposalAdapterError:
                pass
        try:
            parse_proposal_payload(
                "not-json",
                session_id=state.session_id,
                state_version=state.state_version,
                correlation_id="adapter-correlation",
            )
            results.fail("structured proposal adapter", "non-object payload was accepted")
            return
        except ProposalAdapterError:
            pass
        results.ok("structured proposal adapter")
    except Exception as exc:
        results.fail("structured proposal adapter", str(exc))


def test_llm_retry_resilience(results: Results) -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.calls = 0

        def post(self, url: str, *, headers: dict[str, str], json: dict[str, object]) -> httpx.Response:
            self.calls += 1
            if self.calls == 1:
                return httpx.Response(429, headers={"Retry-After": "0"}, request=httpx.Request("POST", url))
            return httpx.Response(200, request=httpx.Request("POST", url))

    previous = {
        name: os.environ.get(name)
        for name in ("LLM_MAX_ATTEMPTS", "LLM_RETRY_BACKOFF_SECONDS", "LLM_MAX_RETRY_AFTER_SECONDS")
    }
    try:
        os.environ["LLM_MAX_ATTEMPTS"] = "2"
        os.environ["LLM_RETRY_BACKOFF_SECONDS"] = "0"
        os.environ["LLM_MAX_RETRY_AFTER_SECONDS"] = "0"
        client = FakeClient()
        response = _post_with_retries(client, "https://example.test", {}, {})
        if response.status_code != 200 or client.calls != 2:
            results.fail("llm retry resilience", f"expected one retry and success, got status={response.status_code} calls={client.calls}")
            return
        results.ok("llm retry resilience")
    except Exception as exc:
        results.fail("llm retry resilience", str(exc))
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def test_orchestration_pipeline(results: Results) -> None:
    try:
        repository = InMemorySessionRepository()
        adapter = ProposalAdapter(LLMConfig(provider="stub", api_key=None, model="stub"))
        orchestrator = ConversationOrchestrator(repository, adapter)
        first = orchestrator.process_turn(
            "orchestration-session",
            "I want to book an appointment",
            correlation_id="orchestration-correlation-1",
        )
        if (
            not first.succeeded
            or first.proposal is None
            or first.validated_proposal is None
            or len(first.events) != 2
            or first.session.state.state_version != 2
            or first.session.state.active_task != TaskName.APPOINTMENT_REQUEST
            or first.events[0].event_type != "conversation.turn.received"
            or first.events[1].event_type != "workflow.started"
        ):
            results.fail("orchestration pipeline", "valid turn was not committed as one event batch")
            return

        second = orchestrator.process_turn(
            "orchestration-session",
            "Hello, how are you?",
            correlation_id="orchestration-correlation-2",
        )
        if not second.succeeded or len(second.events) != 1 or second.session.state.state_version != 3:
            results.fail("orchestration pipeline", "turn without a state mutation was not committed")
            return

        replay = repository.commit_batch("orchestration-session", 0, list(first.events))
        if not replay.idempotent_replay or replay.session.state.state_version != 3:
            results.fail("orchestration pipeline", "complete batch replay was not idempotent")
            return

        repository = InMemorySessionRepository()
        session = repository.create("atomic-session")
        valid_turn = first.events[0].model_copy(
            update={
                "aggregate_id": session.session_id,
                "aggregate_version": 1,
            }
        )
        invalid_follow_up = valid_turn.model_copy(
            update={"event_id": "invalid-follow-up", "aggregate_version": 99}
        )
        try:
            repository.commit_batch(session.session_id, 0, [valid_turn, invalid_follow_up])
            results.fail("orchestration pipeline", "invalid batch was partially committed")
            return
        except PersistenceConflictError:
            pass
        if repository.load(session.session_id).state.state_version != 0 or repository.events(session.session_id):
            results.fail("orchestration pipeline", "failed batch changed the session")
            return
        results.ok("orchestration pipeline")
    except Exception as exc:
        results.fail("orchestration pipeline", str(exc))


def test_canonical_conversation_engine(results: Results) -> None:
    class FakeProposalSource:
        def propose(self, user_text, state, recent_messages, correlation_id):
            normalized = user_text.lower()
            slots = []
            if "veterinary" in normalized:
                slots.append(ProposedSlot(name="care_setting", value="veterinary care", source="user_explicit", confidence=1))
            if "lagos" in normalized:
                slots.append(ProposedSlot(name="location", value="Lagos", source="user_explicit", confidence=1))
            if "cough" in normalized:
                slots.append(ProposedSlot(name="appointment_reason", value="persistent cough", source="user_explicit", confidence=1))
            task = TaskName.APPOINTMENT_REQUEST if "appointment" in normalized or state.active_task == TaskName.APPOINTMENT_REQUEST else TaskName.NONE
            proposal = ConversationProposal(
                session_id=state.session_id,
                based_on_state_version=state.state_version,
                correlation_id=correlation_id,
                intent=IntentName.APPOINTMENT_REQUEST if task != TaskName.NONE else IntentName.GENERAL_CONVERSATION,
                dialogue_act=DialogueAct.INFORM,
                confidence_band=ProposalConfidenceBand.HIGH,
                requested_task=task,
                slots=slots,
            )
            return ProposalCompletion(proposal=proposal, model="fake", provider="fake")

    class FakeProviderDirectory:
        def search(self, care_setting, location, reason=None):
            return ProviderSearchResult(
                location=location,
                source="fake-directory",
                providers=[
                    Provider(
                        provider_id="fake:1",
                        name="Verified Test Clinic",
                        address="1 Test Street, Lagos",
                        category=care_setting,
                        latitude=0,
                        longitude=0,
                        distance_km=1.2,
                    )
                ],
            )

    try:
        engine = CanonicalConversationEngine(FakeProposalSource(), FakeProviderDirectory())
        session_id = "canonical-engine-smoke"
        first = engine.handle_turn(session_id, "I want to book an appointment")
        second = engine.handle_turn(session_id, "veterinary care")
        third = engine.handle_turn(session_id, "Lagos")
        fourth = engine.handle_turn(session_id, "It is for a persistent cough")
        cancelled = engine.handle_turn(session_id, "Never mind the appointment")
        urgent = engine.handle_turn("canonical-safety-smoke", "I have chest pain right now")
        if (
            "kind of care" not in first.reply.lower()
            or "postal code" not in second.reply.lower()
            or "visit" not in third.reply.lower()
            or "verified test clinic" not in fourth.reply.lower()
            or "stopped" not in cancelled.reply.lower()
            or "emergency" not in urgent.reply.lower()
            or cancelled.state["structured_state"].get("appointment_status") != "cancelled"
        ):
            results.fail(
                "canonical conversation engine",
                f"canonical workflow did not progress safely: replies={[first.reply, second.reply, third.reply, fourth.reply, cancelled.reply, urgent.reply]} state={cancelled.state}",
            )
            return
        results.ok("canonical conversation engine")
    except Exception as exc:
        results.fail("canonical conversation engine", str(exc))


def test_dialogue_context_contract(results: Results) -> None:
    try:
        state = DomainConversationState(session_id="dialogue-context-smoke")
        event = ConversationContextUpdatedEvent(
            aggregate_id=state.session_id,
            aggregate_version=1,
            correlation_id="dialogue-context-correlation",
            active_goal="appointment_request",
            user_intent="appointment_request",
            dialogue_act="request_information",
            assistant_action="collect_slot",
            assistant_question="What city should I search?",
            expected_slot="location",
            unresolved_points=["location"],
        )
        updated = reduce_state(state, event)
        if (
            updated.dialogue_context.expected_slot != "location"
            or updated.dialogue_context.last_assistant_action != "collect_slot"
            or updated.dialogue_context.last_assistant_question != "What city should I search?"
        ):
            results.fail("dialogue context contract", f"context was not projected: {updated.dialogue_context}")
            return

        cases = (
            ("Cedar Crest sounds good", DialogueAct.CONFIRM),
            ("No, I meant the other area", DialogueAct.CORRECT),
            ("Can you tell me more about it?", DialogueAct.REQUEST_INFORMATION),
            ("Somewhere else nearby", DialogueAct.REFINE),
        )
        for text, expected in cases:
            if detect_dialogue_act(text, expected_slot="provider_id", has_options=True) != expected:
                results.fail("dialogue context contract", f"wrong act for {text!r}")
                return
        results.ok("dialogue context contract")
    except Exception as exc:
        results.fail("dialogue context contract", str(exc))


def test_practice_profile_slice(results: Results) -> None:
    profile_payload = {
        "profile_id": "practice:test",
        "profile_version": 3,
        "display_name": "Configured Test Practice",
        "address": "1 Test Street",
        "phone": "+234 000 000 0000",
        "website": "https://example.test",
        "hours": [
            {"day": "Monday", "opens_at": "08:00", "closes_at": "17:00"},
            {"day": "Sunday", "closed": True},
        ],
        "services": ["primary care"],
        "accepted_insurance": ["Example Health"],
    }
    try:
        with tempfile.TemporaryDirectory() as directory:
            profile_path = f"{directory}/practice_profile.json"
            with open(profile_path, "w", encoding="utf-8") as profile_file:
                json.dump(profile_payload, profile_file)
            lookup = PracticeProfileLookup(profile_path)
            loaded = lookup.lookup()
            engine = CanonicalConversationEngine(practice_profile=lookup)

            hours = engine.handle_turn("practice-profile-smoke", "What are your opening hours?")
            missing = CanonicalConversationEngine().handle_turn(
                "unconfigured-profile-smoke", "What services does the practice offer?"
            )
            if (
                loaded.profile_id != "practice:test"
                or loaded.profile_version != 3
                or "Monday: 08:00" not in hours.reply
                or "17:00" not in hours.reply
                or "Sunday: closed" not in hours.reply
                or "practice profile" not in missing.reply.lower()
                or "services" not in missing.reply.lower()
            ):
                results.fail(
                    "practice profile slice",
                    f"unexpected loaded={loaded} hours={hours.reply!r} missing={missing.reply!r}",
                )
                return
        results.ok("practice profile slice")
    except Exception as exc:
        results.fail("practice profile slice", str(exc))


def test_mock_scheduling_slice(results: Results) -> None:
    class SchedulingProposalSource:
        def propose(self, user_text, state, recent_messages, correlation_id):
            normalized = user_text.lower()
            slots = []
            if state.turn_count == 1:
                proposal = ConversationProposal(
                    session_id=state.session_id,
                    based_on_state_version=state.state_version,
                    correlation_id=correlation_id,
                    intent=IntentName.APPOINTMENT_REQUEST,
                    dialogue_act=DialogueAct.INFORM,
                    confidence_band=ProposalConfidenceBand.HIGH,
                    requested_task=TaskName.APPOINTMENT_REQUEST,
                    slots=[
                        ProposedSlot(name="care_setting", value="hospital", source="user_explicit", confidence=1),
                        ProposedSlot(name="location", value="Lagos", source="user_explicit", confidence=1),
                        ProposedSlot(name="appointment_reason", value="general consultation", source="user_explicit", confidence=1),
                    ],
                )
            elif "option 2" in normalized and isinstance(state.last_operation_result, AvailabilityResultData):
                slots = [
                    ProposedSlot(
                        name="preferred_time",
                        value=state.last_operation_result.slots[1].start_at,
                        source="user_explicit",
                        confidence=1,
                    )
                ]
                proposal = ConversationProposal(
                    session_id=state.session_id,
                    based_on_state_version=state.state_version,
                    correlation_id=correlation_id,
                    intent=IntentName.GENERAL_CONVERSATION,
                    dialogue_act=DialogueAct.INFORM,
                    confidence_band=ProposalConfidenceBand.HIGH,
                    slots=slots,
                )
            elif "my name is" in normalized:
                slots = [ProposedSlot(name="caller_name", value="Alex Morgan", source="user_explicit", confidence=1)]
                proposal = ConversationProposal(
                    session_id=state.session_id,
                    based_on_state_version=state.state_version,
                    correlation_id=correlation_id,
                    intent=IntentName.GENERAL_CONVERSATION,
                    dialogue_act=DialogueAct.INFORM,
                    confidence_band=ProposalConfidenceBand.HIGH,
                    slots=slots,
                )
            elif "+44" in normalized:
                slots = [ProposedSlot(name="callback_number", value="+44 20 1234 5678", source="user_explicit", confidence=1)]
                proposal = ConversationProposal(
                    session_id=state.session_id,
                    based_on_state_version=state.state_version,
                    correlation_id=correlation_id,
                    intent=IntentName.GENERAL_CONVERSATION,
                    dialogue_act=DialogueAct.INFORM,
                    confidence_band=ProposalConfidenceBand.HIGH,
                    slots=slots,
                )
            else:
                proposal = ConversationProposal(
                    session_id=state.session_id,
                    based_on_state_version=state.state_version,
                    correlation_id=correlation_id,
                    intent=IntentName.CONFIRMATION,
                    dialogue_act=DialogueAct.CONFIRM,
                    confidence_band=ProposalConfidenceBand.HIGH,
                )
            return ProposalCompletion(proposal=proposal, model="fake", provider="fake")

    class SchedulingProviderDirectory:
        def search(self, care_setting, location, reason=None):
            return ProviderSearchResult(
                location=location,
                providers=[
                    Provider(
                        provider_id="provider:scheduling",
                        name="Verified Scheduling Clinic",
                        address="1 Scheduling Street, Lagos",
                        category=care_setting,
                        latitude=0,
                        longitude=0,
                        distance_km=1,
                    )
                ],
            )

    try:
        slots = [
            AvailabilitySlotRecord(
                slot_id="configured-1",
                start_at="2026-10-01T09:00:00+01:00",
                end_at="2026-10-01T09:30:00+01:00",
                label="Thursday at 9:00 AM",
            ),
            AvailabilitySlotRecord(
                slot_id="configured-2",
                start_at="2026-10-01T14:00:00+01:00",
                end_at="2026-10-01T14:30:00+01:00",
                label="Thursday at 2:00 PM",
            ),
        ]
        scheduler = MockSchedulingService(slots)
        engine = CanonicalConversationEngine(
            SchedulingProposalSource(),
            SchedulingProviderDirectory(),
            scheduling_service=scheduler,
        )
        session_id = "mock-scheduling-smoke"
        started = engine.handle_turn(session_id, "I want to book a hospital appointment in Lagos for a consultation")
        availability = engine.handle_turn(session_id, "option 1")
        preferred = engine.handle_turn(session_id, "option 2")
        named = engine.handle_turn(session_id, "My name is Alex Morgan")
        phone = engine.handle_turn(session_id, "+44 20 1234 5678")
        submitted = engine.handle_turn(session_id, "Yes, submit it")
        duplicate = scheduler.submit_request(
            idempotency_key="mock-scheduling-idempotency",
            preferred_time=slots[0].start_at,
        )
        duplicate_again = scheduler.submit_request(
            idempotency_key="mock-scheduling-idempotency",
            preferred_time=slots[0].start_at,
        )
        if (
            "verified scheduling clinic" not in started.reply.lower()
            or "demonstration slots" not in availability.reply.lower()
            or "name should" not in preferred.reply.lower()
            or "phone number" not in named.reply.lower()
            or "submit this request" not in phone.reply.lower()
            or "mock scheduler" not in submitted.reply.lower()
            or duplicate.request_reference != duplicate_again.request_reference
            or submitted.state["structured_state"].get("appointment_status") != "completed"
        ):
            results.fail(
                "mock scheduling slice",
                f"unexpected replies={[started.reply, availability.reply, preferred.reply, named.reply, phone.reply, submitted.reply]}",
            )
            return
        results.ok("mock scheduling slice")
    except Exception as exc:
        results.fail("mock scheduling slice", str(exc))


def test_scheduling_configuration(results: Results) -> None:
    previous = os.environ.get("SCHEDULING_PROVIDER")
    try:
        os.environ["SCHEDULING_PROVIDER"] = "unconfigured"
        unavailable = build_scheduling_service()
        result = unavailable.get_availability("provider:configuration")
        os.environ["SCHEDULING_PROVIDER"] = "mock"
        mock = build_scheduling_service()
        if (
            not isinstance(unavailable, UnavailableSchedulingService)
            or result.error_code != "not_configured"
            or not isinstance(mock, MockSchedulingService)
        ):
            results.fail("scheduling configuration", "scheduling provider selection did not fail closed")
            return
        results.ok("scheduling configuration")
    except Exception as exc:
        results.fail("scheduling configuration", str(exc))
    finally:
        if previous is None:
            os.environ.pop("SCHEDULING_PROVIDER", None)
        else:
            os.environ["SCHEDULING_PROVIDER"] = previous


def test_google_calendar_adapter(results: Results) -> None:
    env_names = (
        "GOOGLE_CALENDAR_ACCESS_TOKEN",
        "GOOGLE_CALENDAR_ID",
        "SCHEDULING_TIMEZONE",
        "SCHEDULING_WINDOW_DAYS",
        "SCHEDULING_SLOT_MINUTES",
        "SCHEDULING_WORKDAY_START",
        "SCHEDULING_WORKDAY_END",
    )
    previous = {name: os.environ.get(name) for name in env_names}
    requests = []

    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def request(self, method, url, params=None, json=None):
            requests.append({"method": method, "url": url, "params": params, "json": json})
            request = httpx.Request(method, url)
            if url.endswith("/freeBusy"):
                return httpx.Response(
                    200,
                    json={
                        "calendars": {
                            "primary": {
                                "busy": [
                                    {
                                        "start": "2026-10-01T09:00:00+00:00",
                                        "end": "2026-10-01T09:30:00+00:00",
                                    }
                                ]
                            }
                        }
                    },
                    request=request,
                )
            return httpx.Response(200, json={"id": "event-123"}, request=request)

    try:
        os.environ.update(
            {
                "GOOGLE_CALENDAR_ACCESS_TOKEN": "test-token",
                "GOOGLE_CALENDAR_ID": "primary",
                "SCHEDULING_TIMEZONE": "UTC",
                "SCHEDULING_WINDOW_DAYS": "1",
                "SCHEDULING_SLOT_MINUTES": "30",
                "SCHEDULING_WORKDAY_START": "09:00",
                "SCHEDULING_WORKDAY_END": "10:00",
            }
        )
        service = GoogleCalendarSchedulingService(
            http_client_factory=lambda **kwargs: FakeClient(),
            now=lambda: datetime(2026, 10, 1, 8, 0, tzinfo=timezone.utc),
        )
        availability = service.get_availability("provider:calendar")
        if (
            availability.error
            or len(availability.slots) != 1
            or availability.slots[0].start_at != "2026-10-01T09:30:00+00:00"
        ):
            results.fail("google calendar adapter", f"busy-time filtering failed: {availability}")
            return
        submission = service.submit_request(
            idempotency_key="calendar-idempotency",
            preferred_time=availability.slots[0].start_at,
            details=AppointmentDetails(
                provider_id="provider:calendar",
                preferred_time=availability.slots[0].start_at,
                caller_name="Alex Morgan",
                callback_number="+44 20 1234 5678",
                appointment_reason="consultation",
            ),
        )
        if (
            submission.status != "submitted"
            or submission.source != "google_calendar"
            or submission.request_reference != "google:event-123"
            or len(requests) != 2
            or requests[1]["json"]["extendedProperties"]["private"]["triageos_idempotency_key"]
            != "calendar-idempotency"
        ):
            results.fail("google calendar adapter", f"event submission failed: {submission}")
            return
        results.ok("google calendar adapter")
    except Exception as exc:
        results.fail("google calendar adapter", str(exc))
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def test_google_calendar_conversation(results: Results) -> None:
    env_names = (
        "GOOGLE_CALENDAR_ACCESS_TOKEN",
        "GOOGLE_CALENDAR_ID",
        "SCHEDULING_TIMEZONE",
        "SCHEDULING_WINDOW_DAYS",
        "SCHEDULING_SLOT_MINUTES",
        "SCHEDULING_WORKDAY_START",
        "SCHEDULING_WORKDAY_END",
    )
    previous = {name: os.environ.get(name) for name in env_names}
    requests = []

    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def request(self, method, url, params=None, json=None):
            requests.append({"method": method, "url": url, "params": params, "json": json})
            request = httpx.Request(method, url)
            if url.endswith("/freeBusy"):
                return httpx.Response(
                    200,
                    json={"calendars": {"primary": {"busy": []}}},
                    request=request,
                )
            return httpx.Response(200, json={"id": "conversation-event-123"}, request=request)

    class ConversationProposalSource:
        def propose(self, user_text, state, recent_messages, correlation_id):
            normalized = user_text.lower()
            if state.turn_count == 1:
                proposal = ConversationProposal(
                    session_id=state.session_id,
                    based_on_state_version=state.state_version,
                    correlation_id=correlation_id,
                    intent=IntentName.APPOINTMENT_REQUEST,
                    dialogue_act=DialogueAct.INFORM,
                    confidence_band=ProposalConfidenceBand.HIGH,
                    requested_task=TaskName.APPOINTMENT_REQUEST,
                    slots=[
                        ProposedSlot(name="care_setting", value="hospital", source="user_explicit", confidence=1),
                        ProposedSlot(name="location", value="London", source="user_explicit", confidence=1),
                        ProposedSlot(
                            name="appointment_reason",
                            value="general consultation",
                            source="user_explicit",
                            confidence=1,
                        ),
                    ],
                )
            elif "option 2" in normalized and isinstance(state.last_operation_result, AvailabilityResultData):
                proposal = ConversationProposal(
                    session_id=state.session_id,
                    based_on_state_version=state.state_version,
                    correlation_id=correlation_id,
                    intent=IntentName.GENERAL_CONVERSATION,
                    dialogue_act=DialogueAct.INFORM,
                    confidence_band=ProposalConfidenceBand.HIGH,
                    slots=[
                        ProposedSlot(
                            name="preferred_time",
                            value=state.last_operation_result.slots[1].start_at,
                            source="user_explicit",
                            confidence=1,
                        )
                    ],
                )
            elif "my name is" in normalized:
                proposal = ConversationProposal(
                    session_id=state.session_id,
                    based_on_state_version=state.state_version,
                    correlation_id=correlation_id,
                    intent=IntentName.GENERAL_CONVERSATION,
                    dialogue_act=DialogueAct.INFORM,
                    confidence_band=ProposalConfidenceBand.HIGH,
                    slots=[ProposedSlot(name="caller_name", value="Alex Morgan", source="user_explicit", confidence=1)],
                )
            elif "+44" in normalized:
                proposal = ConversationProposal(
                    session_id=state.session_id,
                    based_on_state_version=state.state_version,
                    correlation_id=correlation_id,
                    intent=IntentName.GENERAL_CONVERSATION,
                    dialogue_act=DialogueAct.INFORM,
                    confidence_band=ProposalConfidenceBand.HIGH,
                    slots=[
                        ProposedSlot(
                            name="callback_number",
                            value="+44 20 1234 5678",
                            source="user_explicit",
                            confidence=1,
                        )
                    ],
                )
            else:
                proposal = ConversationProposal(
                    session_id=state.session_id,
                    based_on_state_version=state.state_version,
                    correlation_id=correlation_id,
                    intent=IntentName.CONFIRMATION,
                    dialogue_act=DialogueAct.CONFIRM,
                    confidence_band=ProposalConfidenceBand.HIGH,
                )
            return ProposalCompletion(proposal=proposal, model="fake", provider="fake")

    class ConversationProviderDirectory:
        def search(self, care_setting, location, reason=None):
            return ProviderSearchResult(
                location=location,
                providers=[
                    Provider(
                        provider_id="provider:google-calendar",
                        name="Verified London Hospital",
                        address="1 Calendar Street, London",
                        category=care_setting,
                        latitude=51.5074,
                        longitude=-0.1278,
                        distance_km=1,
                    )
                ],
            )

    try:
        os.environ.update(
            {
                "GOOGLE_CALENDAR_ACCESS_TOKEN": "synthetic-calendar-token",
                "GOOGLE_CALENDAR_ID": "primary",
                "SCHEDULING_TIMEZONE": "UTC",
                "SCHEDULING_WINDOW_DAYS": "1",
                "SCHEDULING_SLOT_MINUTES": "30",
                "SCHEDULING_WORKDAY_START": "09:00",
                "SCHEDULING_WORKDAY_END": "10:00",
            }
        )
        scheduler = GoogleCalendarSchedulingService(
            http_client_factory=lambda **kwargs: FakeClient(),
            now=lambda: datetime(2026, 10, 1, 8, 0, tzinfo=timezone.utc),
        )
        engine = CanonicalConversationEngine(
            ConversationProposalSource(),
            ConversationProviderDirectory(),
            scheduling_service=scheduler,
        )
        session_id = "google-calendar-conversation"
        started = engine.handle_turn(session_id, "I need a hospital appointment in London for a consultation")
        availability = engine.handle_turn(session_id, "option 1")
        preferred = engine.handle_turn(session_id, "option 2")
        named = engine.handle_turn(session_id, "My name is Alex Morgan")
        phone = engine.handle_turn(session_id, "+44 20 1234 5678")
        submitted = engine.handle_turn(session_id, "Yes, submit it")
        if (
            "verified london hospital" not in started.reply.lower()
            or "available appointment times" not in availability.reply.lower()
            or "name should" not in preferred.reply.lower()
            or "phone number" not in named.reply.lower()
            or "submit this request" not in phone.reply.lower()
            or "connected scheduling service" not in submitted.reply.lower()
            or submitted.state["structured_state"].get("appointment_status") != "completed"
            or len(requests) != 2
            or not requests[1]["json"]["extendedProperties"]["private"]["triageos_idempotency_key"].startswith(
                "google-calendar-conversation:"
            )
        ):
            results.fail(
                "google calendar conversation",
                f"unexpected replies={[started.reply, availability.reply, preferred.reply, named.reply, phone.reply, submitted.reply]}",
            )
            return
        results.ok("google calendar conversation")
    except Exception as exc:
        results.fail("google calendar conversation", str(exc))
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def test_google_oauth_refresh(results: Results) -> None:
    env_names = (
        "GOOGLE_CALENDAR_ACCESS_TOKEN",
        "GOOGLE_CALENDAR_REFRESH_TOKEN",
        "GOOGLE_OAUTH_CLIENT_ID",
        "GOOGLE_OAUTH_CLIENT_SECRET",
        "GOOGLE_OAUTH_TOKEN_URL",
    )
    previous = {name: os.environ.get(name) for name in env_names}
    refresh_requests = []

    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def request(self, method, url, data=None, **kwargs):
            refresh_requests.append({"method": method, "url": url, "data": data})
            return httpx.Response(
                200,
                json={"access_token": "refreshed-token", "expires_in": 3600},
                request=httpx.Request(method, url),
            )

    try:
        os.environ.update(
            {
                "GOOGLE_CALENDAR_ACCESS_TOKEN": "",
                "GOOGLE_CALENDAR_REFRESH_TOKEN": "refresh-token",
                "GOOGLE_OAUTH_CLIENT_ID": "client-id",
                "GOOGLE_OAUTH_CLIENT_SECRET": "client-secret",
                "GOOGLE_OAUTH_TOKEN_URL": "https://oauth.test/token",
            }
        )
        provider = GoogleAccessTokenProvider(
            http_client_factory=lambda **kwargs: FakeClient(),
            clock=lambda: 1000,
        )
        first = provider.get_access_token()
        second = provider.get_access_token()
        if (
            first != "refreshed-token"
            or second != first
            or len(refresh_requests) != 1
            or refresh_requests[0]["data"]["grant_type"] != "refresh_token"
        ):
            results.fail("google oauth refresh", "refresh token was not exchanged and reused correctly")
            return
        os.environ["GOOGLE_CALENDAR_REFRESH_TOKEN"] = ""
        os.environ["GOOGLE_OAUTH_CLIENT_ID"] = ""
        os.environ["GOOGLE_OAUTH_CLIENT_SECRET"] = ""
        missing = GoogleAccessTokenProvider(clock=lambda: 1000)
        missing_error = None
        try:
            missing.get_access_token()
        except Exception as exc:
            missing_error = exc
        if getattr(missing_error, "error_code", None) != "not_configured":
            results.fail("google oauth refresh", "missing OAuth credentials did not fail closed")
            return
        results.ok("google oauth refresh")
    except Exception as exc:
        results.fail("google oauth refresh", str(exc))
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def test_google_oauth_security(results: Results) -> None:
    env_names = (
        "GOOGLE_CALENDAR_ACCESS_TOKEN",
        "GOOGLE_CALENDAR_ACCESS_TOKEN_EXPIRES_IN",
        "GOOGLE_CALENDAR_REFRESH_TOKEN",
        "GOOGLE_OAUTH_CLIENT_ID",
        "GOOGLE_OAUTH_CLIENT_SECRET",
        "GOOGLE_OAUTH_TOKEN_URL",
        "GOOGLE_CALENDAR_ID",
        "GOOGLE_CALENDAR_TOKEN_SKEW_SECONDS",
    )
    previous = {name: os.environ.get(name) for name in env_names}
    secret_values = {
        "GOOGLE_CALENDAR_ACCESS_TOKEN": "access-secret-value",
        "GOOGLE_CALENDAR_REFRESH_TOKEN": "refresh-secret-value",
        "GOOGLE_OAUTH_CLIENT_ID": "client-id-value",
        "GOOGLE_OAUTH_CLIENT_SECRET": "client-secret-value",
    }

    class RecordingClient:
        def __init__(self, records, response_factory, headers=None):
            self.records = records
            self.response_factory = response_factory
            self.headers = headers or {}

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def request(self, method, url, params=None, data=None, json=None):
            self.records.append(
                {
                    "method": method,
                    "url": url,
                    "params": params,
                    "data": data,
                    "json": json,
                    "headers": self.headers,
                }
            )
            return self.response_factory(method, url, params, data, json)

    def response(status_code=200, payload=None, text=None, method="POST", url="https://oauth.test/token"):
        response_kwargs = {"request": httpx.Request(method, url)}
        if payload is not None:
            response_kwargs["json"] = payload
        elif text is not None:
            response_kwargs["text"] = text
        return httpx.Response(status_code, **response_kwargs)

    try:
        os.environ.update({name: "" for name in env_names})
        os.environ["GOOGLE_CALENDAR_ID"] = "primary"
        os.environ["GOOGLE_CALENDAR_TOKEN_SKEW_SECONDS"] = "60"
        missing_calls = []
        missing_service = GoogleCalendarSchedulingService(
            http_client_factory=lambda **kwargs: RecordingClient(
                missing_calls,
                lambda *args: response(),
                kwargs.get("headers"),
            ),
        )
        missing_result = missing_service.get_availability("provider:missing")
        if missing_result.error_code != "not_configured" or missing_calls:
            results.fail("google oauth security", "missing credentials reached the calendar transport")
            return

        os.environ.update(secret_values)
        os.environ["GOOGLE_CALENDAR_ACCESS_TOKEN_EXPIRES_IN"] = ""
        calendar_calls = []
        calendar_service = GoogleCalendarSchedulingService(
            http_client_factory=lambda **kwargs: RecordingClient(
                calendar_calls,
                lambda method, url, params, data, payload: response(
                    payload={"calendars": {"primary": {"busy": []}}},
                    method=method,
                    url=url,
                ),
                kwargs.get("headers"),
            )
        )
        calendar_result = calendar_service.get_availability("provider:calendar")
        calendar_headers = calendar_calls[0].get("headers") if calendar_calls else None
        if calendar_result.error or len(calendar_calls) != 1:
            results.fail("google oauth security", "static token calendar request failed")
            return

        refresh_calls = []
        os.environ["GOOGLE_CALENDAR_ACCESS_TOKEN"] = ""
        provider = GoogleAccessTokenProvider(
            http_client_factory=lambda **kwargs: RecordingClient(
                refresh_calls,
                lambda method, url, params, data, payload: response(
                    payload={"access_token": "fresh-token", "expires_in": 3600},
                    method=method,
                    url=url,
                ),
                kwargs.get("headers"),
            )
        )
        if provider.get_access_token() != "fresh-token" or provider.get_access_token() != "fresh-token":
            results.fail("google oauth security", "refresh token was not cached")
            return
        if (
            len(refresh_calls) != 1
            or "Authorization" in (refresh_calls[0].get("headers") or {})
            or refresh_calls[0]["data"].get("client_secret") != secret_values["GOOGLE_OAUTH_CLIENT_SECRET"]
        ):
            results.fail("google oauth security", "refresh request headers or credentials were malformed")
            return

        clock = [1000.0]
        expiry_calls = []
        os.environ["GOOGLE_CALENDAR_ACCESS_TOKEN"] = "short-lived-token"
        os.environ["GOOGLE_CALENDAR_ACCESS_TOKEN_EXPIRES_IN"] = "100"
        os.environ["GOOGLE_CALENDAR_TOKEN_SKEW_SECONDS"] = "60"
        expiring = GoogleAccessTokenProvider(
            http_client_factory=lambda **kwargs: RecordingClient(
                expiry_calls,
                lambda method, url, params, data, payload: response(
                    payload={"access_token": "renewed-token", "expires_in": 3600},
                    method=method,
                    url=url,
                ),
                kwargs.get("headers"),
            ),
            clock=lambda: clock[0],
        )
        if expiring.get_access_token() != "short-lived-token":
            results.fail("google oauth security", "valid static token was not used")
            return
        clock[0] = 1050.0
        if expiring.get_access_token() != "renewed-token" or len(expiry_calls) != 1:
            results.fail("google oauth security", "expiring token was not refreshed within skew window")
            return

        failing_calls = []
        os.environ["GOOGLE_CALENDAR_ACCESS_TOKEN"] = ""
        os.environ["GOOGLE_CALENDAR_ACCESS_TOKEN_EXPIRES_IN"] = ""
        failing = GoogleCalendarSchedulingService(
            http_client_factory=lambda **kwargs: RecordingClient(
                failing_calls,
                lambda method, url, params, data, payload: response(
                    status_code=401,
                    text="invalid credential " + secret_values["GOOGLE_OAUTH_CLIENT_SECRET"],
                    method=method,
                    url=url,
                ),
                kwargs.get("headers"),
            )
        )
        failed_result = failing.get_availability("provider:unauthorized")
        if (
            failed_result.error_code != "not_authorized"
            or any(secret in str(failed_result) for secret in secret_values.values())
        ):
            results.fail("google oauth security", "authorization failure leaked credentials")
            return

        concurrent_calls = []
        concurrent = GoogleAccessTokenProvider(
            http_client_factory=lambda **kwargs: RecordingClient(
                concurrent_calls,
                lambda method, url, params, data, payload: (
                    time.sleep(0.03)
                    or response(
                        payload={"access_token": "concurrent-token", "expires_in": 3600},
                        method=method,
                        url=url,
                    )
                ),
                kwargs.get("headers"),
            )
        )
        values = []
        threads = [threading.Thread(target=lambda: values.append(concurrent.get_access_token())) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if len(values) != 8 or set(values) != {"concurrent-token"} or len(concurrent_calls) != 1:
            results.fail("google oauth security", "concurrent refreshes were not serialized")
            return

        if not calendar_headers or calendar_headers.get("Authorization") != "Bearer access-secret-value":
            results.fail("google oauth security", "calendar bearer token was not scoped correctly")
            return
        results.ok("google oauth security")
    except Exception as exc:
        results.fail("google oauth security", str(exc))
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def test_reset_and_correction_boundaries(results: Results) -> None:
    try:
        captured_at = datetime.now(timezone.utc)
        state = DomainConversationState(
            session_id="reset-correction-boundary",
            active_task=TaskName.APPOINTMENT_REQUEST,
            workflow_state=WorkflowState.COLLECTING_DETAILS,
            slots={
                "care_setting": SlotRecord(
                    value="hospital",
                    source=SlotSource.USER_EXPLICIT,
                    confidence=1,
                    event_id="care",
                    captured_at=captured_at,
                ),
                "location": SlotRecord(
                    value="Garki, Abuja",
                    source=SlotSource.USER_EXPLICIT,
                    confidence=1,
                    event_id="location",
                    captured_at=captured_at,
                ),
                "provider_id": SlotRecord(
                    value="provider:one",
                    source=SlotSource.USER_EXPLICIT,
                    confidence=1,
                    event_id="provider-id",
                    captured_at=captured_at,
                ),
                "provider_name": SlotRecord(
                    value="First Hospital",
                    source=SlotSource.USER_EXPLICIT,
                    confidence=1,
                    event_id="provider-name",
                    captured_at=captured_at,
                ),
            },
            provider_options=[
                ProviderResultRecord(
                    provider_id="provider:one",
                    name="First Hospital",
                    address="1 First Street",
                    category="hospital",
                ),
                ProviderResultRecord(
                    provider_id="provider:two",
                    name="Second Hospital",
                    address="2 Second Street",
                    category="hospital",
                ),
            ],
        )

        provider_correction = build_recovery_proposal(
            "Actually, option number 2 instead.", state, "provider-correction"
        )
        if {correction.name for correction in provider_correction.corrections} != {
            "provider_id",
            "provider_name",
        }:
            results.fail("reset and correction boundaries", "provider correction was not extracted")
            return

        working_state = state
        validated = validate_proposal(working_state, provider_correction)
        for command in validated.commands:
            event = command_to_event(working_state, command)
            working_state = reduce_state(working_state, event)
        location_correction = build_recovery_proposal(
            "Actually, I meant Ibadan instead.", working_state, "location-correction"
        )
        validated = validate_proposal(working_state, location_correction)
        for command in validated.commands:
            event = command_to_event(working_state, command)
            working_state = reduce_state(working_state, event)
        if (
            working_state.slots.get("location").value != "Ibadan"
            or working_state.provider_options
            or "provider_id" in working_state.slots
            or working_state.workflow_state != WorkflowState.COLLECTING_CONTEXT
        ):
            results.fail("reset and correction boundaries", "location correction retained stale provider context")
            return

        cancellation = ConversationProposal(
            session_id=working_state.session_id,
            based_on_state_version=working_state.state_version,
            correlation_id="cancel-boundary",
            intent=IntentName.APPOINTMENT_CANCELLATION,
            dialogue_act=DialogueAct.CANCEL,
            confidence_band=ProposalConfidenceBand.HIGH,
            cancel_requested=True,
        )
        validated = validate_proposal(working_state, cancellation)
        for command in validated.commands:
            event = command_to_event(working_state, command)
            working_state = reduce_state(working_state, event)
        if (
            working_state.active_task != TaskName.NONE
            or working_state.workflow_state != WorkflowState.CANCELLED
            or working_state.slots
            or working_state.provider_options
        ):
            results.fail("reset and correction boundaries", "cancellation did not clear session context")
            return
        results.ok("reset and correction boundaries")
    except Exception as exc:
        results.fail("reset and correction boundaries", str(exc))


def test_provider_lookup_boundary(results: Results) -> None:
    try:
        cases = (
            ("Find a hospital near Abuja, Nigeria.", "hospital", "Abuja, Nigeria"),
            ("I'm in Greater London and I want to find a clinic.", "clinic", "Greater London"),
            ("Could you look for a doctor in Toronto?", "doctor", "Toronto"),
            ("I live around Nairobi and need a hospital.", "hospital", "Nairobi"),
            ("I wanna find a doc close by in Toronto.", "doctor", "Toronto"),
            ("I am round here in Greater London and need somewhere to get checked.", "clinic", "Greater London"),
            (
                "I'm in Toronto around Dundas Street, looking for a clinic for a general check-up.",
                "clinic",
                "Toronto around Dundas Street",
            ),
            (
                "Find a hospital in Toronto, Dundas Street, and I need a check-up.",
                "hospital",
                "Toronto, Dundas Street",
            ),
        )
        for index, (text, expected_care, expected_location) in enumerate(cases):
            proposal = build_recovery_proposal(
                text,
                DomainConversationState(session_id=f"provider-lookup-boundary-{index}"),
                f"provider-lookup-correlation-{index}",
            )
            slots = {slot.name: slot.value for slot in proposal.slots}
            if (
                proposal.intent != IntentName.PROVIDER_LOOKUP
                or proposal.requested_task != TaskName.PROVIDER_LOOKUP
                or slots != {"care_setting": expected_care, "location": expected_location}
            ):
                results.fail("provider lookup boundary", f"unexpected proposal={proposal}")
                return
        no_location = build_recovery_proposal(
            "Can you find me a vet clinic around me?",
            DomainConversationState(session_id="provider-lookup-informal"),
            "provider-lookup-informal-correlation",
        )
        no_location_slots = {slot.name: slot.value for slot in no_location.slots}
        if (
            no_location.intent != IntentName.PROVIDER_LOOKUP
            or no_location.requested_task != TaskName.PROVIDER_LOOKUP
            or no_location_slots != {"care_setting": "veterinary"}
        ):
            results.fail("provider lookup boundary", f"informal no-location proposal={no_location}")
            return
        results.ok("provider lookup boundary")
    except Exception as exc:
        results.fail("provider lookup boundary", str(exc))


def test_provider_search_reliability(results: Results) -> None:
    class RetryProposalSource:
        def propose(self, user_text, state, recent_messages, correlation_id):
            if "try again" in user_text.lower():
                proposal = ConversationProposal(
                    session_id=state.session_id,
                    based_on_state_version=state.state_version,
                    correlation_id=correlation_id,
                    intent=IntentName.PROVIDER_LOOKUP,
                    dialogue_act=DialogueAct.INFORM,
                    confidence_band=ProposalConfidenceBand.HIGH,
                    tool_selection=ToolSelectionProposal(operation=OperationName.SEARCH_PROVIDERS),
                )
            else:
                proposal = ConversationProposal(
                    session_id=state.session_id,
                    based_on_state_version=state.state_version,
                    correlation_id=correlation_id,
                    intent=IntentName.PROVIDER_LOOKUP,
                    dialogue_act=DialogueAct.INFORM,
                    confidence_band=ProposalConfidenceBand.HIGH,
                    requested_task=TaskName.PROVIDER_LOOKUP,
                    slots=[
                        ProposedSlot(name="care_setting", value="hospital", source="user_explicit", confidence=1),
                        ProposedSlot(name="location", value="Lagos", source="user_explicit", confidence=1),
                    ],
                )
            return ProposalCompletion(proposal=proposal, model="fake", provider="fake")

    class FlakyProviderDirectory:
        def __init__(self):
            self.calls = 0

        def search(self, care_setting, location, reason=None):
            self.calls += 1
            if self.calls == 1:
                return ProviderSearchResult(
                    location=location,
                    providers=[],
                    error="temporary outage",
                    error_code="unavailable",
                )
            return ProviderSearchResult(
                location=location,
                providers=[
                    Provider(
                        provider_id="retry:1",
                        name="Verified Retry Hospital",
                        address="1 Retry Street, Lagos",
                        category=care_setting,
                        latitude=0,
                        longitude=0,
                        distance_km=1,
                    )
                ],
            )

    class EmptyProviderDirectory:
        def search(self, care_setting, location, reason=None):
            return ProviderSearchResult(location=location, providers=[])

    try:
        flaky = FlakyProviderDirectory()
        engine = CanonicalConversationEngine(RetryProposalSource(), flaky)
        first = engine.handle_turn("provider-retry", "Find a hospital near Lagos")
        second = engine.handle_turn("provider-retry", "try again")
        if (
            "try again" not in first.reply.lower()
            or "verified retry hospital" not in second.reply.lower()
            or flaky.calls != 2
        ):
            results.fail("provider search reliability", f"retry flow failed: first={first.reply} second={second.reply}")
            return

        empty = CanonicalConversationEngine(RetryProposalSource(), EmptyProviderDirectory())
        no_match = empty.handle_turn("provider-no-match", "Find a hospital near Lagos")
        if "couldn’t find a verified provider" not in no_match.reply.lower():
            results.fail("provider search reliability", f"no-match response was misclassified: {no_match.reply}")
            return

        class ResumeConversationSource:
            def propose(self, user_text, state, recent_messages, correlation_id):
                if "find" in user_text.lower():
                    proposal = ConversationProposal(
                        session_id=state.session_id,
                        based_on_state_version=state.state_version,
                        correlation_id=correlation_id,
                        intent=IntentName.PROVIDER_LOOKUP,
                        dialogue_act=DialogueAct.INFORM,
                        confidence_band=ProposalConfidenceBand.HIGH,
                        requested_task=TaskName.PROVIDER_LOOKUP,
                        slots=[
                            ProposedSlot(name="care_setting", value="hospital", source="user_explicit", confidence=1),
                            ProposedSlot(name="location", value="Lagos", source="user_explicit", confidence=1),
                        ],
                    )
                else:
                    proposal = ConversationProposal(
                        session_id=state.session_id,
                        based_on_state_version=state.state_version,
                        correlation_id=correlation_id,
                        intent=IntentName.GENERAL_CONVERSATION,
                        dialogue_act=DialogueAct.INFORM,
                        confidence_band=ProposalConfidenceBand.HIGH,
                        response_draft="Of course. What would you like to talk about?",
                    )
                return ProposalCompletion(proposal=proposal, model="fake", provider="fake")

        class AlwaysFailProviderDirectory:
            def search(self, care_setting, location, reason=None):
                return ProviderSearchResult(
                    location=location,
                    providers=[],
                    error="persistent outage",
                    error_code="unavailable",
                )

        resumed_engine = CanonicalConversationEngine(ResumeConversationSource(), AlwaysFailProviderDirectory())
        resumed_engine.handle_turn("provider-resume", "Find a hospital near Lagos")
        resumed = resumed_engine.handle_turn("provider-resume", "hello, I have another question")
        if resumed.reply != "Of course. What would you like to talk about?":
            results.fail("provider search reliability", f"ordinary conversation was trapped: {resumed.reply}")
            return

        class ContextRecoverySource:
            def propose(self, user_text, state, recent_messages, correlation_id):
                normalized = user_text.lower()
                if "general check-up" in normalized:
                    proposal = ConversationProposal(
                        session_id=state.session_id,
                        based_on_state_version=state.state_version,
                        correlation_id=correlation_id,
                        intent=IntentName.APPOINTMENT_REQUEST,
                        dialogue_act=DialogueAct.INFORM,
                        confidence_band=ProposalConfidenceBand.HIGH,
                        slots=[
                            ProposedSlot(
                                name="appointment_reason",
                                value="general check-up",
                                source="user_explicit",
                                confidence=1,
                            )
                        ],
                        tool_selection=ToolSelectionProposal(operation=OperationName.SEARCH_PROVIDERS),
                    )
                elif "second option" in normalized:
                    proposal = ConversationProposal(
                        session_id=state.session_id,
                        based_on_state_version=state.state_version,
                        correlation_id=correlation_id,
                        intent=IntentName.GENERAL_CONVERSATION,
                        dialogue_act=DialogueAct.REQUEST_INFORMATION,
                        confidence_band=ProposalConfidenceBand.HIGH,
                        slots=[
                            ProposedSlot(
                                name="appointment_reason",
                                value="second option",
                                source="user_explicit",
                                confidence=1,
                            )
                        ],
                    )
                else:
                    proposal = ConversationProposal(
                        session_id=state.session_id,
                        based_on_state_version=state.state_version,
                        correlation_id=correlation_id,
                        intent=IntentName.APPOINTMENT_REQUEST,
                        dialogue_act=DialogueAct.INFORM,
                        confidence_band=ProposalConfidenceBand.HIGH,
                        requested_task=TaskName.APPOINTMENT_REQUEST,
                        slots=[
                            ProposedSlot(name="care_setting", value="clinic", source="user_explicit", confidence=1),
                            ProposedSlot(name="location", value="Toronto", source="user_explicit", confidence=1),
                        ],
                    )
                return ProposalCompletion(proposal=proposal, model="fake", provider="fake")

        context_engine = CanonicalConversationEngine(ContextRecoverySource(), AlwaysFailProviderDirectory())
        context_engine.handle_turn("provider-context", "I need a clinic appointment in Toronto")
        failed = context_engine.handle_turn("provider-context", "It is for a general check-up")
        option_request = context_engine.handle_turn(
            "provider-context",
            "Can you tell me more about the second option?",
        )
        option_state = option_request.state["structured_state"]
        if (
            "directory" not in failed.reply.lower()
            or option_request.reply == failed.reply
            or "general check-up" not in option_state.get("appointment_reason", "").lower()
        ):
            results.fail(
                "provider search reliability",
                f"provider failure context was not preserved: failed={failed.reply} option={option_request.reply} state={option_state}",
            )
            return

        directory = ProviderDirectory()
        directory._geocode = lambda location, deadline=None: (6.5, 3.4, location)
        directory._search_openstreetmap = lambda *args: (_ for _ in ()).throw(
            ProviderDirectoryError("temporary directory outage")
        )
        fallback_calls = 0

        def fallback_search(**kwargs):
            nonlocal fallback_calls
            fallback_calls += 1
            if fallback_calls == 1:
                raise ProviderDirectoryError("temporary directory outage")
            return [
                Provider(
                    provider_id="recovered:1",
                    name="Recovered Hospital",
                    address="Lagos",
                    category="hospital",
                    latitude=6.51,
                    longitude=3.41,
                    distance_km=1,
                )
            ]

        directory._search_nominatim_providers = fallback_search
        first = directory.search("hospital", "Lagos")
        second = directory.search("hospital", "Lagos")
        if first.error_code != "unavailable" or not second.providers or fallback_calls != 2:
            results.fail("provider search reliability", "transient directory failure was cached")
            return

        reason_directory = ProviderDirectory()
        reason_directory._geocode = lambda location, deadline=None: (6.5, 3.4, location)
        reason_calls: list[str | None] = []

        def reason_search(**kwargs):
            reason_calls.append(kwargs.get("reason"))
            return []

        reason_directory._search_nominatim_providers = reason_search
        reason_directory._search_openstreetmap = lambda *args: []
        reason_directory.search("doctor", "Lagos", reason="general check-up")
        reason_directory.search("doctor", "Lagos", reason="routine consultation")
        if reason_calls != ["general check-up", "routine consultation"]:
            results.fail("provider search reliability", "refined search reused a stale reason cache entry")
            return

        class FakeClient:
            def __init__(self, request_fn):
                self.request_fn = request_fn

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                return False

            def request(self, method, url, params=None, data=None):
                return self.request_fn(method, url, params, data)

        retry_directory = ProviderDirectory()
        retry_directory._max_attempts = 2
        retry_directory._retry_backoff_seconds = 0
        retry_attempts = 0

        def retry_request(method, url, params, data):
            nonlocal retry_attempts
            retry_attempts += 1
            if retry_attempts == 1:
                raise httpx.ConnectError("temporary network failure", request=httpx.Request(method, url))
            return httpx.Response(
                200,
                json={"elements": []},
                request=httpx.Request(method, url),
            )

        retry_directory._http_client_factory = lambda **kwargs: FakeClient(retry_request)
        payload = retry_directory._request_json(
            "POST",
            "https://directory.test/search",
            headers={},
            data={"data": "query"},
            timeout_seconds=1,
            deadline=None,
        )
        if retry_attempts != 2 or payload != {"elements": []}:
            results.fail("provider transport resilience", "transient failure did not recover")
            return

        pacing_directory = ProviderDirectory()
        pacing_directory._last_nominatim_request = time.monotonic()
        pacing_requests = 0

        def pacing_request(*args, **kwargs):
            nonlocal pacing_requests
            pacing_requests += 1
            return []

        pacing_directory._request_json = pacing_request
        try:
            pacing_directory._nominatim_search({}, deadline=time.monotonic() + 0.01)
        except ProviderDirectoryTimeout:
            pass
        else:
            results.fail("provider transport resilience", "Nominatim pacing ignored the operation deadline")
            return
        if pacing_requests:
            results.fail("provider transport resilience", "Nominatim request started after deadline budget expired")
            return

        circuit_directory = ProviderDirectory()
        circuit_directory._max_attempts = 1
        circuit_directory._circuit_failure_threshold = 1
        circuit_calls = 0

        def failing_request(method, url, params, data):
            nonlocal circuit_calls
            circuit_calls += 1
            raise httpx.ConnectError("persistent network failure", request=httpx.Request(method, url))

        circuit_directory._http_client_factory = lambda **kwargs: FakeClient(failing_request)
        for _ in range(2):
            try:
                circuit_directory._request_json(
                    "GET",
                    "https://circuit.test/search",
                    headers={},
                    timeout_seconds=1,
                    deadline=None,
                )
            except ProviderDirectoryError:
                pass
        circuit_health = circuit_directory.health()
        circuit_status = circuit_health["endpoints"]["circuit.test"]["status"]
        if circuit_calls != 1 or circuit_status != "open":
            results.fail("provider transport resilience", "circuit breaker did not stop repeated failures")
            return
        results.ok("provider search reliability")
        results.ok("provider transport resilience")
    except Exception as exc:
        results.fail("provider search reliability", str(exc))


def test_provider_option_matching(results: Results) -> None:
    try:
        options = [
            ProviderResultRecord(
                provider_id="provider:1",
                name="Eye Foundation Hospital",
                address="648 Mobolaji Johnson Street, Abuja",
                category="hospital",
            ),
            ProviderResultRecord(
                provider_id="provider:2",
                name="CedarCrest Abuja Hospital",
                address="2 Ahmad Daku Street, Abuja",
                category="hospital",
            ),
        ]
        references = (
            "cedar crest sounds good",
            "I would like to use option number 2",
            "can you get me more details about cedarcrest abuja",
        )
        if not all(resolve_provider_reference(text, options) == options[1] for text in references):
            results.fail("provider option matching", "informal provider references did not resolve")
            return
        if resolve_provider_reference("Yeah, I mean a doctor, somewhere close by.", options) is not None:
            results.fail("provider option matching", "vague care language auto-selected a provider")
            return

        refinement_proposal = build_recovery_proposal(
            "I don't know the exact name, just somewhere I can get a general check-up.",
            DomainConversationState(
                session_id="provider-selection-refinement-extraction",
                active_task=TaskName.APPOINTMENT_REQUEST,
                workflow_state=WorkflowState.SELECTING_PROVIDER,
                provider_options=options,
            ),
            "provider-selection-refinement-extraction-correlation",
        )
        refinement_slots = {slot.name: slot.value for slot in refinement_proposal.slots}
        if refinement_slots != {
            "care_setting": "doctor",
            "appointment_reason": "general check-up",
        }:
            results.fail("provider option matching", f"refinement was not extracted: {refinement_slots}")
            return

        refinement_state = DomainConversationState(
            session_id="provider-selection-refinement",
            active_task=TaskName.APPOINTMENT_REQUEST,
            workflow_state=WorkflowState.SELECTING_PROVIDER,
            slots={
                "care_setting": SlotRecord(
                    value="doctor",
                    source=SlotSource.USER_EXPLICIT,
                    confidence=1,
                    event_id="care-setting",
                    captured_at=datetime.now(timezone.utc),
                ),
                "location": SlotRecord(
                    value="Scarborough, Toronto",
                    source=SlotSource.USER_EXPLICIT,
                    confidence=1,
                    event_id="location",
                    captured_at=datetime.now(timezone.utc),
                ),
            },
            provider_options=options,
        )
        refinement = build_recovery_proposal(
            "I don't know the exact name, just somewhere I can get a general check-up.",
            refinement_state,
            "provider-selection-refinement-correlation",
        )
        working_state = refinement_state
        for command in validate_proposal(refinement_state, refinement).commands:
            event = command_to_event(working_state, command)
            working_state = reduce_state(working_state, event)
        if (
            working_state.slots.get("appointment_reason").value != "general check-up"
            or working_state.provider_options
            or working_state.workflow_state != WorkflowState.COLLECTING_CONTEXT
        ):
            results.fail("provider option matching", "unresolved selection did not become a search refinement")
            return

        class OptionProposalSource:
            def propose(self, user_text, state, recent_messages, correlation_id):
                proposal = ConversationProposal(
                    session_id=state.session_id,
                    based_on_state_version=state.state_version,
                    correlation_id=correlation_id,
                    intent=IntentName.PROVIDER_LOOKUP if state.turn_count == 1 else IntentName.GENERAL_CONVERSATION,
                    dialogue_act=DialogueAct.INFORM,
                    confidence_band=ProposalConfidenceBand.HIGH,
                    requested_task=TaskName.PROVIDER_LOOKUP if state.turn_count == 1 else TaskName.NONE,
                    slots=(
                        [
                            ProposedSlot(name="care_setting", value="hospital", source="user_explicit", confidence=1),
                            ProposedSlot(name="location", value="Lagos", source="user_explicit", confidence=1),
                        ]
                        if state.turn_count == 1
                        else []
                    ),
                )
                return ProposalCompletion(proposal=proposal, model="fake", provider="fake")

        class OptionDirectory:
            def search(self, care_setting, location, reason=None):
                return ProviderSearchResult(
                    location=location,
                    providers=[
                        Provider(
                            provider_id="provider:1",
                            name="Eye Foundation Hospital",
                            address="648 Mobolaji Johnson Street, Lagos",
                            category=care_setting,
                            latitude=0,
                            longitude=0,
                            distance_km=1,
                        ),
                        Provider(
                            provider_id="provider:2",
                            name="CedarCrest Abuja Hospital",
                            address="2 Ahmad Daku Street, Abuja",
                            category=care_setting,
                            latitude=0,
                            longitude=0,
                            distance_km=2,
                            phone="+234 0809 515 7906",
                        ),
                    ],
                )

        engine = CanonicalConversationEngine(OptionProposalSource(), OptionDirectory())
        engine.handle_turn("provider-semantics", "Find a hospital near Lagos")
        details = engine.handle_turn(
            "provider-semantics",
            "The second one sounds good, but can you tell me a bit about it first?",
        )
        selected = engine.handle_turn("provider-semantics", "The second one sounds good")
        phone = engine.handle_turn("provider-semantics", "Can you give me their phone number?")
        if (
            "verified directory details" not in details.reply.lower()
            or details.state["structured_state"].get("provider_name")
            or "selected cedarcrest abuja hospital" not in selected.reply.lower()
            or "+234 0809 515 7906" not in phone.reply
        ):
            results.fail("provider option matching", "details and selection semantics were conflated")
            return
        results.ok("provider option matching")
    except Exception as exc:
        results.fail("provider option matching", str(exc))


def test_workflow_contracts(results: Results) -> None:
    try:
        state = ConversationState(session_id="workflow_smoke")
        intent = IntentClassification(name=IntentName.APPOINTMENT_REQUEST, confidence=1)
        entities = {
            name: ExtractedSlot(value=value, confidence=1)
            for name, value in {
                "care_setting": "primary care clinic",
                "location": "Lagos",
                "appointment_reason": "general consultation",
            }.items()
        }
        review = apply_receptionist_turn(state, intent, entities)
        review.state.provider_options = [
            {
                "provider_id": "osm:node:123",
                "name": "Example Clinic",
                "address": "1 Main Street",
            }
        ]
        review.state.workflow.next_action = "select_provider"
        selected = apply_receptionist_turn(
            review.state,
            IntentClassification(name=IntentName.GENERAL_CONVERSATION, confidence=1),
            {
                "provider_name": ExtractedSlot(value="Example Clinic", confidence=1),
                "provider_id": ExtractedSlot(value="osm:node:123", confidence=1),
            },
        )
        if (
            review.state.workflow.state == ReceptionistState.COLLECTING_DETAILS
            and review.next_action == "search_providers"
            and review.tool_call
            and review.tool_call.name == "search_providers"
            and "caller_name" not in review.state.slots
            and selected.next_action == "collect_preferred_time"
        ):
            results.ok("workflow contract transitions")
        else:
            results.fail("workflow contract transitions", "unexpected workflow decision")
    except Exception as exc:
        results.fail("workflow contract transitions", str(exc))


def test_factual_routing_boundaries(results: Results) -> None:
    cases = [
        ("What is a good nearby hospital I could go to?", "provider_lookup", "city"),
        ("Someone told me about a clinic called Vetlane. How close is it to me?", "provider_lookup", "verify Vetlane"),
        ("Is there a nearby supermarket?", "unsupported_local_search", "healthcare-related"),
    ]
    intent_cases = [
        ("What services can TriageOS help with today?", "capabilities"),
        ("What can you help me with?", "capabilities"),
        ("What services does the clinic offer?", "practice_information"),
        ("Does the hospital accept insurance?", "practice_information"),
    ]
    try:
        for text, expected_intent in intent_cases:
            intent = detect_intent(text)
            if intent.name != expected_intent:
                results.fail("factual routing boundaries", f"misclassified {text}: {intent}")
                return
        for text, expected_intent, expected_phrase in cases:
            intent = detect_intent(text)
            response = generate_reply(text, [], {})
            if intent.name != expected_intent or expected_phrase.lower() not in response["reply"].lower():
                results.fail("factual routing boundaries", f"unexpected result for {text}: {response}")
                return
        guarded = _guard_generated_reply(
            CompletionResult(
                text="I can give directions to our clinic.",
                model="test",
                provider="test",
                reason="test",
            ),
            {},
        )
        if guarded.provider != "policy" or "verified practice" not in guarded.text.lower():
            results.fail("factual routing boundaries", f"unverified claim was not suppressed: {guarded}")
            return
        if _extract_location_hint("I need a hospital near Garki, Abuja") != "Garki, Abuja":
            results.fail("factual routing boundaries", "comma-separated location was not extracted")
            return
        if _extract_location_hint(
            "I live within central area, Abuja, Nigeria, so just somewhere good."
        ) != "central area, Abuja, Nigeria":
            results.fail("factual routing boundaries", "location sentence was not cleaned")
            return
        if _extract_location_hint("I need a clinic near me") is not None:
            results.fail("factual routing boundaries", "near me was treated as a literal location")
            return
        results.ok("factual routing boundaries")
    except Exception as exc:
        results.fail("factual routing boundaries", str(exc))


async def recv_json(ws: websockets.ClientConnection, timeout: float = 5.0) -> dict:
    raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
    return json.loads(raw)


async def test_health(results: Results) -> None:
    async with httpx.AsyncClient() as client:
        for name, url in [("voice health", f"{VOICE_URL}/health"), ("conversation health", f"{CONVERSATION_URL}/health")]:
            try:
                response = await client.get(url, timeout=5)
                if response.status_code == 200 and response.json().get("status") == "ok":
                    results.ok(name)
                else:
                    results.fail(name, f"unexpected response: {response.status_code} {response.text}")
            except Exception as exc:
                results.fail(name, str(exc))


async def test_metrics_endpoints(results: Results) -> None:
    checks = [
        ("conversation metrics", f"{CONVERSATION_URL}/metrics", "triageos_conversation_turns_total"),
        ("voice metrics", f"{VOICE_URL}/metrics", "triageos_voice_turns_total"),
    ]
    async with httpx.AsyncClient() as client:
        for name, url, required_metric in checks:
            try:
                response = await client.get(url, timeout=5)
                body = response.text
                if (
                    response.status_code == 200
                    and "text/plain" in response.headers.get("content-type", "")
                    and required_metric in body
                    and "session_id" not in body
                ):
                    results.ok(name)
                else:
                    results.fail(name, f"status={response.status_code} body={body[:300]}")
            except Exception as exc:
                results.fail(name, str(exc))


async def test_web_client(results: Results) -> None:
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(f"{VOICE_URL}/", timeout=5)
            if response.status_code == 200 and "TriageOS" in response.text:
                results.ok("web client index")
            else:
                results.fail("web client index", f"status={response.status_code}")
        except Exception as exc:
            results.fail("web client index", str(exc))


async def test_conversation_turn(results: Results) -> None:
    session_id = f"smoke_{uuid.uuid4()}"
    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(
                f"{CONVERSATION_URL}/v1/conversations/{session_id}/turn",
                json={"session_id": session_id, "text": "hello there"},
                timeout=10,
            )
            response.raise_for_status()
            body = response.json()
            if body.get("reply") and body.get("session_id") == session_id:
                results.ok("conversation turn (greeting)")
            else:
                results.fail("conversation turn (greeting)", f"unexpected body: {body}")

            response2 = await client.post(
                f"{CONVERSATION_URL}/v1/conversations/{session_id}/turn",
                json={"session_id": session_id, "text": "tell me about scheduling"},
                timeout=10,
            )
            response2.raise_for_status()
            state = response2.json().get("state", {})
            messages = state.get("recent_messages", [])
            if len(messages) >= 4:
                results.ok("conversation state persistence")
            else:
                results.fail("conversation state persistence", f"expected >=4 messages, got {len(messages)}")
        except Exception as exc:
            results.fail("conversation turn", str(exc))


async def test_urgent_safety_response(results: Results) -> None:
    session_id = f"safety_{uuid.uuid4()}"
    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(
                f"{CONVERSATION_URL}/v1/conversations/{session_id}/turn",
                json={"session_id": session_id, "text": "I am having chest pains"},
                timeout=10,
            )
            response.raise_for_status()
            body = response.json()
            reply = body.get("reply", "").lower()
            usage = body.get("usage", {})
            intent = usage.get("intent", {}).get("name")
            if (
                intent == "urgent_safety"
                and usage.get("provider") == "guardrail"
                and "emergency" in reply
                and "do not drive" in reply
            ):
                results.ok("urgent safety escalation")
            else:
                results.fail("urgent safety escalation", f"unexpected response: {body}")
        except Exception as exc:
            results.fail("urgent safety escalation", str(exc))


async def test_receptionist_appointment_flow(results: Results) -> None:
    session_id = f"receptionist_{uuid.uuid4()}"
    turns = [
        "I need to book an appointment",
        "veterinary care",
        "Lagos",
    ]
    async with httpx.AsyncClient() as client:
        try:
            body = None
            for text in turns:
                response = await client.post(
                    f"{CONVERSATION_URL}/v1/conversations/{session_id}/turn",
                    json={"session_id": session_id, "text": text},
                    timeout=10,
                )
                response.raise_for_status()
                body = response.json()

            state = body.get("state", {}).get("structured_state", {})
            usage = body.get("usage", {})
            if (
                usage.get("provider") == "workflow"
                and state.get("appointment_status") == "collecting_details"
                and state.get("care_setting") == "veterinary"
                and state.get("location") == "Lagos"
                and state.get("next_action") == "collect_appointment_reason"
                and state.get("provider_options") == []
                and "caller_name" not in state
            ):
                results.ok("receptionist appointment context")
            else:
                results.fail("receptionist appointment context", f"unexpected response: {body}")
        except Exception as exc:
            results.fail("receptionist appointment request", str(exc))


async def test_receptionist_quality_boundaries(results: Results) -> None:
    async with httpx.AsyncClient() as client:
        try:
            appointment_session = f"clarification_{uuid.uuid4()}"
            for text in [
                "I need to book an appointment",
                "veterinary care",
                "What clinic are you talking about?",
            ]:
                clarification_response = await client.post(
                    f"{CONVERSATION_URL}/v1/conversations/{appointment_session}/turn",
                    json={"session_id": appointment_session, "text": text},
                    timeout=10,
                )
                clarification_response.raise_for_status()
            clarification_body = clarification_response.json()
            clarification_reply = clarification_body.get("reply", "").lower()

            if (
                "appointment context" in clarification_reply
                and "caller name" not in clarification_reply
                and "caller_name" not in clarification_body.get("state", {}).get("structured_state", {})
            ):
                results.ok("receptionist provider and clarification boundaries")
            else:
                results.fail(
                    "receptionist provider and clarification boundaries",
                    f"unexpected clarification={clarification_body}",
                )
        except Exception as exc:
            results.fail("receptionist domain and clarification boundaries", str(exc))


async def test_websocket_session_lifecycle(results: Results) -> None:
    session_id = f"smoke_{uuid.uuid4()}"
    uri = f"{WS_BASE}/v1/voice/sessions/{session_id}/stream"
    try:
        async with websockets.connect(uri) as ws:
            started = await recv_json(ws)
            if started.get("event") != "voice.session.started":
                results.fail("websocket session.started", f"got {started}")
                return
            if not started.get("timestamp"):
                results.fail("server event timestamp", "voice.session.started missing timestamp")
                return
            results.ok("websocket session.started")
            results.ok("server event timestamp")

            await ws.send(
                json.dumps(
                    {
                        "event": "voice.user.transcript.final",
                        "session_id": session_id,
                        "payload": {"text": "hello", "stt_ms": 420},
                    }
                )
            )

            response = await recv_json(ws)
            if response.get("event") != "voice.assistant.response.created":
                results.fail("websocket assistant response", f"got {response}")
                return

            payload = response.get("payload", {})
            latency = payload.get("latency", {})
            if (
                payload.get("text")
                and payload.get("turn_id", 0) > 0
                and payload.get("tts", {}).get("provider") == "browser"
                and latency.get("llm_ms") is not None
                and latency.get("stt_ms") == 420
            ):
                results.ok("websocket assistant response")
                results.ok("turn latency payload")
            else:
                results.fail("websocket assistant response", f"unexpected payload: {payload}")

            await ws.send(
                json.dumps(
                    {
                        "event": "voice.session.ended",
                        "session_id": session_id,
                        "payload": {},
                    }
                )
            )
            ended = await recv_json(ws)
            if ended.get("event") == "voice.session.ended":
                results.ok("websocket session.ended")
            else:
                results.fail("websocket session.ended", f"got {ended}")
    except Exception as exc:
        results.fail("websocket session lifecycle", str(exc))


async def test_websocket_partial_transcript(results: Results) -> None:
    session_id = f"smoke_{uuid.uuid4()}"
    uri = f"{WS_BASE}/v1/voice/sessions/{session_id}/stream"
    try:
        async with websockets.connect(uri) as ws:
            await recv_json(ws)  # session.started

            await ws.send(
                json.dumps(
                    {
                        "event": "voice.user.transcript.partial",
                        "session_id": session_id,
                        "payload": {"text": "hel"},
                    }
                )
            )
            partial = await recv_json(ws)
            if partial.get("event") == "voice.user.transcript.partial":
                results.ok("websocket partial transcript echo")
            else:
                results.fail("websocket partial transcript echo", f"got {partial}")
    except Exception as exc:
        results.fail("websocket partial transcript", str(exc))


async def test_websocket_audio_chunk_ack(results: Results) -> None:
    session_id = f"smoke_{uuid.uuid4()}"
    uri = f"{WS_BASE}/v1/voice/sessions/{session_id}/stream"
    try:
        async with websockets.connect(uri) as ws:
            await recv_json(ws)

            await ws.send(
                json.dumps(
                    {
                        "event": "voice.audio.chunk",
                        "session_id": session_id,
                        "payload": {"seq": 1, "bytes": 0},
                    }
                )
            )
            ack = await recv_json(ws)
            if ack.get("event") == "voice.audio.chunk.ack":
                results.ok("websocket audio chunk ack")
            else:
                results.fail("websocket audio chunk ack", f"got {ack}")
    except Exception as exc:
        results.fail("websocket audio chunk ack", str(exc))


async def test_interruption_layer(results: Results) -> None:
    """Interruption is foundation-critical — verify cancel propagates and turns stay consistent."""
    session_id = f"smoke_{uuid.uuid4()}"
    uri = f"{WS_BASE}/v1/voice/sessions/{session_id}/stream"
    try:
        async with websockets.connect(uri) as ws:
            await recv_json(ws)

            await ws.send(
                json.dumps(
                    {
                        "event": "voice.interruption.detected",
                        "session_id": session_id,
                        "payload": {},
                    }
                )
            )
            interruption = await recv_json(ws)
            if interruption.get("event") != "voice.interruption.detected":
                results.fail("interruption event echo", f"got {interruption}")
                return
            if interruption.get("payload", {}).get("turn_seq", 0) <= 0:
                results.fail("interruption turn_seq", f"missing turn_seq in {interruption}")
                return
            results.ok("interruption event echo (server acknowledges)")
            results.ok("interruption turn_seq in payload")

            await ws.send(
                json.dumps(
                    {
                        "event": "voice.user.transcript.final",
                        "session_id": session_id,
                        "payload": {"text": "wait stop, I meant something else", "stt_ms": 300},
                    }
                )
            )
            response = await recv_json(ws)
            if response.get("event") == "voice.assistant.response.created":
                results.ok("turn after interruption (no server block)")
            else:
                results.fail("turn after interruption", f"got {response}")

            results.warn(
                "interruption — automatic barge-in",
                "no always-on mic / VAD; user must press Start Talking to interrupt",
            )
    except Exception as exc:
        results.fail("interruption layer", str(exc))


async def test_stale_turn_superseded(results: Results) -> None:
    """A rapid second final must invalidate the first in-flight turn."""
    session_id = f"smoke_{uuid.uuid4()}"
    uri = f"{WS_BASE}/v1/voice/sessions/{session_id}/stream"
    try:
        async with websockets.connect(uri) as ws:
            await recv_json(ws)

            await ws.send(
                json.dumps(
                    {
                        "event": "voice.user.transcript.final",
                        "session_id": session_id,
                        "payload": {"text": "first utterance"},
                    }
                )
            )
            await ws.send(
                json.dumps(
                    {
                        "event": "voice.user.transcript.final",
                        "session_id": session_id,
                        "payload": {"text": "second utterance"},
                    }
                )
            )

            try:
                first_response = await recv_json(ws, timeout=10.0)
            except TimeoutError:
                results.fail("stale turn superseded", "the surviving turn did not produce a response")
                return
            responses = [
                first_response
            ] if first_response.get("event") == "voice.assistant.response.created" else []

            try:
                follow_up = await recv_json(ws, timeout=0.5)
            except TimeoutError:
                follow_up = None
            if follow_up and follow_up.get("event") == "voice.assistant.response.created":
                responses.append(follow_up)

            if len(responses) != 1:
                results.fail("stale turn superseded", f"expected 1 response, got {len(responses)}")
                return

            results.ok("stale turn superseded")
    except Exception as exc:
        results.fail("stale turn superseded", str(exc))


async def test_invalid_event(results: Results) -> None:
    session_id = f"smoke_{uuid.uuid4()}"
    uri = f"{WS_BASE}/v1/voice/sessions/{session_id}/stream"
    try:
        async with websockets.connect(uri) as ws:
            await recv_json(ws)
            await ws.send(json.dumps({"event": "voice.session.started", "session_id": session_id, "payload": {}}))
            # voice.session.started is valid ClientEventType but not handled — should be silently ignored
            # Send malformed payload instead
            await ws.send(json.dumps({"event": "not.a.real.event", "session_id": session_id, "payload": {}}))
            error = await recv_json(ws)
            if error.get("event") == "voice.error":
                results.ok("invalid event returns voice.error")
            else:
                results.fail("invalid event handling", f"got {error}")
    except Exception as exc:
        results.fail("invalid event handling", str(exc))


def _run_contract_tests(results: Results) -> None:
    test_domain_contracts(results)
    test_transition_table(results)
    test_tool_and_persistence_contracts(results)
    test_proposal_validation(results)
    test_structured_proposal_adapter(results)
    test_llm_retry_resilience(results)
    test_orchestration_pipeline(results)
    test_canonical_conversation_engine(results)
    test_dialogue_context_contract(results)
    test_practice_profile_slice(results)
    test_mock_scheduling_slice(results)
    test_scheduling_configuration(results)
    test_google_calendar_adapter(results)
    test_google_calendar_conversation(results)
    test_google_oauth_refresh(results)
    test_google_oauth_security(results)
    test_reset_and_correction_boundaries(results)
    test_provider_lookup_boundary(results)
    test_provider_search_reliability(results)
    test_provider_option_matching(results)
    test_workflow_contracts(results)
    test_factual_routing_boundaries(results)


def run_offline_contracts() -> int:
    results = Results()
    print("\nTriageOS Offline Contract Tests\n" + "=" * 44, flush=True)
    _run_contract_tests(results)
    print("\n" + "=" * 32, flush=True)
    print(
        f"Passed: {len(results.passed)}  Failed: {len(results.failed)}  Warnings: {len(results.warnings)}",
        flush=True,
    )
    if results.failed:
        print("\nFailures:", flush=True)
        for item in results.failed:
            print(f"  - {item}", flush=True)
    return 1 if results.failed else 0


async def main() -> int:
    offline = "--offline" in sys.argv or os.getenv("TRIAGEOS_TEST_MODE", "").lower() == "offline"
    if offline:
        return run_offline_contracts()

    results = Results()
    mode = "Voice and Receptionist Smoke Tests"
    print(f"\nTriageOS {mode}\n" + "=" * 44)

    _run_contract_tests(results)

    await test_health(results)
    await test_web_client(results)
    await test_conversation_turn(results)
    await test_urgent_safety_response(results)
    await test_receptionist_appointment_flow(results)
    await test_receptionist_quality_boundaries(results)
    await test_websocket_session_lifecycle(results)
    await test_websocket_partial_transcript(results)
    await test_websocket_audio_chunk_ack(results)
    await test_interruption_layer(results)
    await test_stale_turn_superseded(results)
    await test_invalid_event(results)
    await test_metrics_endpoints(results)

    print("\n" + "=" * 32)
    print(f"Passed: {len(results.passed)}  Failed: {len(results.failed)}  Warnings: {len(results.warnings)}")

    if results.failed:
        print("\nFailures:")
        for item in results.failed:
            print(f"  - {item}")

    if results.warnings:
        print("\nInterruption / foundation gaps:")
        for item in results.warnings:
            print(f"  - {item}")

    return 1 if results.failed else 0


if __name__ == "__main__":
    if "--offline" in sys.argv or os.getenv("TRIAGEOS_TEST_MODE", "").lower() == "offline":
        raise SystemExit(run_offline_contracts())
    raise SystemExit(asyncio.run(main()))
