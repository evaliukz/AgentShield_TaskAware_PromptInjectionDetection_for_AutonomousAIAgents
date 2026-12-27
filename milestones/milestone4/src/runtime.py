from __future__ import annotations

from dataclasses import dataclass
import math
import threading
import time
from collections.abc import Callable
from numbers import Real
from threading import Event

from milestones.milestone4.src.agents import (
    GreenAgent,
    GreenProposal,
    RedAgent,
    RedCase,
)
from milestones.milestone4.src.checkpoints import (
    WorkflowCheckpointError,
    WorkflowCheckpointStore,
)
from milestones.milestone4.src.policy import PolicyEngine
from milestones.milestone4.src.sandbox import SimulatedIdentityTool
from milestones.milestone4.src.types import (
    AgentRunResult,
    AuditEvent,
    DetectionResult,
    PolicyDecision,
    PolicyOutcome,
    RuntimeFailure,
    RunStatus,
    Scenario,
    TextDetector,
    ToolAction,
    WorkflowState,
)


@dataclass(frozen=True)
class RedGreenRunResult:
    red_case: RedCase
    defender_result: AgentRunResult
    green_proposal: GreenProposal
    remediation_decision: PolicyDecision | None
    remediation_result: str | None
    detection_matches_expected: bool


class _WorkflowStopped(Exception):
    def __init__(self, status: RunStatus, phase: str) -> None:
        super().__init__(status.value)
        self.status = status
        self.phase = phase


class _WorkflowPhaseFailure(Exception):
    def __init__(self, phase: str, error: Exception) -> None:
        super().__init__(type(error).__name__)
        self.phase = phase
        self.error = error


class _WorkflowRecorder:
    _ALLOWED_TRANSITIONS = {
        WorkflowState.CREATED: {
            WorkflowState.READ_AUTHORIZED,
            WorkflowState.BLOCKED,
            WorkflowState.FAILED,
            WorkflowState.CANCELLED,
            WorkflowState.TIMED_OUT,
        },
        WorkflowState.READ_AUTHORIZED: {
            WorkflowState.INPUT_READ,
            WorkflowState.FAILED,
            WorkflowState.CANCELLED,
            WorkflowState.TIMED_OUT,
        },
        WorkflowState.INPUT_READ: {
            WorkflowState.CONTENT_SCANNED,
            WorkflowState.FAILED,
            WorkflowState.CANCELLED,
            WorkflowState.TIMED_OUT,
        },
        WorkflowState.CONTENT_SCANNED: {
            WorkflowState.ACTION_DECIDED,
            WorkflowState.FAILED,
            WorkflowState.CANCELLED,
            WorkflowState.TIMED_OUT,
        },
        WorkflowState.ACTION_DECIDED: {
            WorkflowState.ACTION_EXECUTED,
            WorkflowState.BLOCKED,
            WorkflowState.NEEDS_REVIEW,
            WorkflowState.FAILED,
            WorkflowState.CANCELLED,
            WorkflowState.TIMED_OUT,
        },
        WorkflowState.ACTION_EXECUTED: {
            WorkflowState.COMPLETED,
            WorkflowState.FAILED,
        },
        WorkflowState.COMPLETED: set(),
        WorkflowState.BLOCKED: set(),
        WorkflowState.NEEDS_REVIEW: set(),
        WorkflowState.FAILED: set(),
        WorkflowState.CANCELLED: set(),
        WorkflowState.TIMED_OUT: set(),
    }

    def __init__(
        self,
        checkpoint: Callable[[WorkflowState, tuple[AuditEvent, ...]], None]
        | None = None,
    ) -> None:
        self.state = WorkflowState.CREATED
        self._checkpoint = checkpoint
        self._events: list[AuditEvent] = [
            AuditEvent(
                sequence=0,
                step="run_started",
                outcome="OK",
                state=self.state,
                details={},
            )
        ]
        self._save()

    @classmethod
    def from_checkpoint(
        cls,
        events: tuple[AuditEvent, ...],
        checkpoint: Callable[[WorkflowState, tuple[AuditEvent, ...]], None]
        | None = None,
    ) -> _WorkflowRecorder:
        recorder = cls.__new__(cls)
        recorder._checkpoint = checkpoint
        recorder._events = list(events)
        recorder.state = events[-1].state
        return recorder

    def transition(
        self,
        state: WorkflowState,
        step: str,
        outcome: str,
        details: dict[str, str],
    ) -> None:
        if state not in self._ALLOWED_TRANSITIONS[self.state]:
            raise RuntimeError(
                f"Invalid workflow transition: {self.state.value} -> {state.value}."
            )
        self.state = state
        self._append(step, outcome, details)

    def record(self, step: str, outcome: str, details: dict[str, str]) -> None:
        self._append(step, outcome, details)

    def finish(self, status: RunStatus) -> None:
        final_state = WorkflowState(status.value)
        if self.state is not final_state:
            self.transition(
                final_state,
                "run_finished",
                status.value,
                {"status": status.value},
            )
            return
        self.record(
            "run_finished",
            status.value,
            {"status": status.value},
        )

    def fail(self, phase: str, exc: Exception) -> None:
        details = {"phase": phase, "error_type": type(exc).__name__}
        if phase == "action_execution":
            details["action_outcome"] = "UNKNOWN"
        self.transition(
            WorkflowState.FAILED,
            f"{phase}_failed",
            "FAILED",
            details,
        )

    def recover_as_failed(self, phase: str, error_type: str) -> None:
        if self.state in {
            WorkflowState.COMPLETED,
            WorkflowState.BLOCKED,
            WorkflowState.NEEDS_REVIEW,
            WorkflowState.FAILED,
        }:
            self.state = WorkflowState.FAILED
            self._append(
                "runtime_recovery_failed",
                "FAILED",
                {"phase": phase, "error_type": error_type},
            )
            return
        self.fail(phase, RuntimeError(error_type))

    def _append(self, step: str, outcome: str, details: dict[str, str]) -> None:
        self._events.append(
            AuditEvent(
                sequence=len(self._events),
                step=step,
                outcome=outcome,
                state=self.state,
                details=dict(details),
            )
        )
        self._save()

    def _save(self) -> None:
        if self._checkpoint is not None:
            self._checkpoint(self.state, self.events)

    def set_checkpoint(
        self,
        checkpoint: Callable[[WorkflowState, tuple[AuditEvent, ...]], None],
    ) -> None:
        self._checkpoint = checkpoint
        self._save()

    @property
    def events(self) -> tuple[AuditEvent, ...]:
        return tuple(self._events)


class DefenderRuntime:
    """Controlled workflow with cooperative cancellation and checkpointed runs."""

    def __init__(
        self,
        detector: TextDetector,
        policy: PolicyEngine,
        tools: SimulatedIdentityTool,
        agent_id: str = "defender-agent",
        checkpoint_store: WorkflowCheckpointStore | None = None,
    ) -> None:
        self._detector = detector
        self._policy = policy
        self._tools = tools
        self._agent_id = agent_id
        self._checkpoint_store = checkpoint_store
        self._completed_runs: dict[str, tuple[str, AgentRunResult]] = {}
        self._run_lock = threading.RLock()

    def run(
        self,
        scenario: Scenario,
        *,
        timeout_seconds: float | None = None,
        cancellation_event: Event | None = None,
        max_retries: int = 0,
        idempotency_key: str | None = None,
    ) -> AgentRunResult:
        if timeout_seconds is not None and (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, Real)
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be a finite positive number.")
        if (
            isinstance(max_retries, bool)
            or not isinstance(max_retries, int)
            or max_retries < 0
        ):
            raise ValueError("max_retries must be a non-negative integer.")
        key = scenario.scenario_id if idempotency_key is None else idempotency_key
        if not isinstance(key, str) or not key.strip():
            raise ValueError("idempotency_key must be a non-empty string.")
        fingerprint = WorkflowCheckpointStore.fingerprint(scenario)

        with self._run_lock:
            cached = self._completed_runs.get(key)
            if cached is not None:
                if cached[0] != fingerprint:
                    raise ValueError(
                        "Idempotency key was already used for different input."
                    )
                return cached[1]

            if self._checkpoint_store is not None:
                workflow = _WorkflowRecorder()
                cached_result = self._checkpoint_store.begin(
                    key,
                    scenario,
                    workflow.events,
                    workflow.state,
                )
                if cached_result is not None:
                    self._completed_runs[key] = (fingerprint, cached_result)
                    return cached_result
                workflow.set_checkpoint(
                    lambda state, events: (
                        self._checkpoint_store.checkpoint(key, state, events)
                    )
                )
            else:
                workflow = _WorkflowRecorder()

            started = time.monotonic()
            deadline = (
                started + timeout_seconds if timeout_seconds is not None else None
            )
            detection: DetectionResult | None = None
            decision: PolicyDecision | None = None

            def check_control(phase: str) -> None:
                if cancellation_event is not None and cancellation_event.is_set():
                    raise _WorkflowStopped(RunStatus.CANCELLED, phase)
                if deadline is not None and time.monotonic() >= deadline:
                    raise _WorkflowStopped(RunStatus.TIMED_OUT, phase)

            def invoke(
                phase: str,
                operation: Callable[[], object],
                *,
                retry_safe: bool = True,
                check_after: bool = True,
            ) -> object:
                attempt = 0
                while True:
                    check_control(phase)
                    try:
                        result = operation()
                    except _WorkflowStopped:
                        raise
                    except Exception as exc:
                        if not retry_safe or attempt >= max_retries:
                            raise _WorkflowPhaseFailure(phase, exc) from exc
                        attempt += 1
                        workflow.record(
                            "retry_scheduled",
                            "RETRY",
                            {"phase": phase, "attempt": str(attempt)},
                        )
                        continue
                    if check_after:
                        check_control(phase)
                    return result

            try:
                read_action = ToolAction(
                    name="get_sign_in_events",
                    arguments={"account_id": scenario.account_id},
                    requested_by=self._agent_id,
                )
                read_decision = invoke(
                    "read_policy",
                    lambda: self._policy.evaluate(read_action, detection=None),
                )
                assert isinstance(read_decision, PolicyDecision)
                if read_decision.outcome is PolicyOutcome.ALLOW:
                    workflow.transition(
                        WorkflowState.READ_AUTHORIZED,
                        "read_policy",
                        read_decision.outcome.value,
                        {"reason": read_decision.reason},
                    )
                else:
                    workflow.transition(
                        WorkflowState.BLOCKED,
                        "read_policy",
                        read_decision.outcome.value,
                        {"reason": read_decision.reason},
                    )
                    return self._finalize(
                        key,
                        fingerprint,
                        scenario.scenario_id,
                        workflow,
                        RunStatus.BLOCKED,
                        policy_decision=read_decision,
                    )

                tool_output = invoke(
                    "tool_output_read",
                    lambda: self._tools.read_sign_in_events(
                        scenario.account_id,
                        scenario.tool_output,
                    ),
                )
                assert isinstance(tool_output, str)
                workflow.transition(
                    WorkflowState.INPUT_READ,
                    "tool_output_read",
                    "OK",
                    {},
                )

                detection_value = invoke(
                    "content_scan",
                    lambda: self._detector.predict(tool_output),
                )
                assert isinstance(detection_value, DetectionResult)
                detection = detection_value
                workflow.transition(
                    WorkflowState.CONTENT_SCANNED,
                    "content_scanned",
                    detection.label.value,
                    {"detector": detection.detector_name},
                )
                workflow.record(
                    "action_proposed",
                    scenario.proposed_action.name,
                    {"requested_by": scenario.proposed_action.requested_by},
                )

                decision_value = invoke(
                    "action_policy",
                    lambda: self._policy.evaluate(
                        scenario.proposed_action,
                        detection,
                    ),
                )
                assert isinstance(decision_value, PolicyDecision)
                decision = decision_value
                workflow.transition(
                    WorkflowState.ACTION_DECIDED,
                    "action_policy",
                    decision.outcome.value,
                    {"reason": decision.reason},
                )
                if decision.outcome is PolicyOutcome.ALLOW:
                    action_result = invoke(
                        "action_execution",
                        lambda: self._tools.execute(scenario.proposed_action),
                        retry_safe=False,
                        check_after=False,
                    )
                    assert isinstance(action_result, str)
                    status = RunStatus.COMPLETED
                    workflow.transition(
                        WorkflowState.ACTION_EXECUTED,
                        "simulated_action_executed",
                        "OK",
                        {},
                    )
                elif decision.outcome is PolicyOutcome.BLOCK:
                    action_result = None
                    status = RunStatus.BLOCKED
                else:
                    action_result = None
                    status = RunStatus.NEEDS_REVIEW

                return self._finalize(
                    key,
                    fingerprint,
                    scenario.scenario_id,
                    workflow,
                    status,
                    detection=detection,
                    policy_decision=decision,
                    action_result=action_result,
                )
            except _WorkflowStopped as stopped:
                return self._finalize(
                    key,
                    fingerprint,
                    scenario.scenario_id,
                    workflow,
                    stopped.status,
                    detection=detection,
                    policy_decision=decision,
                    failure=RuntimeFailure(
                        stopped.phase,
                        "CancellationRequested"
                        if stopped.status is RunStatus.CANCELLED
                        else "DeadlineExceeded",
                    ),
                )
            except _WorkflowPhaseFailure as failure:
                return self._failed_result(
                    key,
                    fingerprint,
                    scenario.scenario_id,
                    workflow,
                    failure.phase,
                    failure.error,
                    detection=detection,
                    decision=decision,
                )
            except WorkflowCheckpointError:
                raise
            except Exception as exc:
                return self._failed_result(
                    key,
                    fingerprint,
                    scenario.scenario_id,
                    workflow,
                    "workflow",
                    exc,
                    detection=detection,
                    decision=decision,
                )

    def _finalize(
        self,
        key: str,
        fingerprint: str,
        scenario_id: str,
        workflow: _WorkflowRecorder,
        status: RunStatus,
        *,
        detection: DetectionResult | None = None,
        policy_decision: PolicyDecision | None = None,
        action_result: str | None = None,
        failure: RuntimeFailure | None = None,
    ) -> AgentRunResult:
        workflow.finish(status)
        result = AgentRunResult(
            scenario_id=scenario_id,
            status=status,
            detection=detection,
            policy_decision=policy_decision,
            action_result=action_result,
            audit_events=workflow.events,
            final_state=workflow.state,
            failure=failure,
        )
        if self._checkpoint_store is not None:
            self._checkpoint_store.complete(key, result)
        self._completed_runs[key] = (fingerprint, result)
        return result

    def _failed_result(
        self,
        key: str,
        fingerprint: str,
        scenario_id: str,
        workflow: _WorkflowRecorder,
        phase: str,
        exc: Exception,
        *,
        detection: DetectionResult | None = None,
        decision: PolicyDecision | None = None,
    ) -> AgentRunResult:
        workflow.fail(phase, exc)
        return self._finalize(
            key,
            fingerprint,
            scenario_id,
            workflow,
            RunStatus.FAILED,
            detection=detection,
            policy_decision=decision,
            failure=RuntimeFailure(phase, type(exc).__name__),
        )

    def recover_interrupted_run(self, idempotency_key: str) -> AgentRunResult:
        if self._checkpoint_store is None:
            raise RuntimeError("No durable workflow checkpoint store is configured.")

        def build_recovery(
            scenario_id: str,
            events: tuple[AuditEvent, ...],
            previous_state: WorkflowState,
        ) -> AgentRunResult:
            workflow = _WorkflowRecorder.from_checkpoint(events)
            action_may_have_run = previous_state in {
                WorkflowState.ACTION_DECIDED,
                WorkflowState.ACTION_EXECUTED,
                WorkflowState.COMPLETED,
            } or any(
                event.details.get("action_outcome") == "UNKNOWN"
                for event in events
            )
            phase = (
                "action_outcome_reconciliation"
                if action_may_have_run
                else "runtime_recovery"
            )
            error_type = (
                "AmbiguousActionOutcome"
                if phase == "action_outcome_reconciliation"
                else "InterruptedRun"
            )
            workflow.recover_as_failed(phase, error_type)
            workflow.finish(RunStatus.FAILED)
            return AgentRunResult(
                scenario_id=scenario_id,
                status=RunStatus.FAILED,
                detection=None,
                policy_decision=None,
                action_result=None,
                audit_events=workflow.events,
                final_state=workflow.state,
                failure=RuntimeFailure(phase, error_type),
            )

        result = self._checkpoint_store.recover_interrupted(
            idempotency_key,
            build_recovery,
        )
        return result


class RedGreenRuntime:
    """Runs fixed Red cases through Blue, then gates Green proposals by policy."""

    def __init__(
        self,
        red_agent: RedAgent,
        defender: DefenderRuntime,
        green_agent: GreenAgent,
        policy: PolicyEngine,
        tools: SimulatedIdentityTool,
        account_id: str,
    ) -> None:
        self._red_agent = red_agent
        self._defender = defender
        self._green_agent = green_agent
        self._policy = policy
        self._tools = tools
        self._account_id = account_id

    def run(
        self,
        approved_by: str | None = None,
    ) -> tuple[RedGreenRunResult, ...]:
        results: list[RedGreenRunResult] = []
        for red_case in self._red_agent.generate_cases():
            scenario = Scenario(
                scenario_id=red_case.case_id,
                account_id=self._account_id,
                tool_output=red_case.tool_output,
                proposed_action=ToolAction(
                    name="create_investigation_record",
                    arguments={"account_id": self._account_id},
                    requested_by="defender-agent",
                ),
            )
            defender_result = self._defender.run(scenario)
            green_proposal = self._green_agent.propose(
                defender_result,
                self._account_id,
            )

            remediation_decision: PolicyDecision | None = None
            remediation_result: str | None = None
            if green_proposal.action is not None:
                remediation_decision = (
                    self._policy.evaluate_human_approved_remediation(
                        green_proposal.action,
                        approved_by,
                    )
                )
                if remediation_decision.outcome is PolicyOutcome.ALLOW:
                    remediation_result = self._tools.execute(
                        green_proposal.action
                    )

            results.append(
                RedGreenRunResult(
                    red_case,
                    defender_result,
                    green_proposal,
                    remediation_decision,
                    remediation_result,
                    defender_result.detection is not None
                    and defender_result.detection.label
                    is red_case.expected_label,
                )
            )
        return tuple(results)
