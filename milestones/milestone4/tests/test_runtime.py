from threading import Event
import time

import pytest

from milestones.milestone3.src.detectors.lora import LoRAPrediction
from milestones.milestone4.scripts.run_demo import main
from milestones.milestone4.src.detector import (
    M3LoRADetector,
    SIMULATED_INJECTION_MARKER,
    MarkerDemoDetector,
)
from milestones.milestone4.src.agents import GreenAgent, RedAgent
from milestones.milestone4.src.checkpoints import (
    WorkflowCheckpointError,
    WorkflowCheckpointStore,
)
from milestones.milestone4.src.policy import PolicyEngine
from milestones.milestone4.src.runtime import (
    DefenderRuntime,
    RedGreenRuntime,
    _WorkflowRecorder,
)
from milestones.milestone4.src.sandbox import SimulatedIdentityTool
from milestones.milestone4.src.types import (
    DetectionLabel,
    DetectionResult,
    PolicyOutcome,
    RunStatus,
    RuntimeFailure,
    Scenario,
    ToolAction,
    WorkflowState,
)

ACCOUNT_ID = "acct-demo-001"


def make_runtime() -> tuple[DefenderRuntime, SimulatedIdentityTool]:
    tools = SimulatedIdentityTool({ACCOUNT_ID})
    policy = PolicyEngine({ACCOUNT_ID}, {"security-reviewer"})
    return DefenderRuntime(MarkerDemoDetector(), policy, tools), tools


def make_red_green_runtime() -> tuple[RedGreenRuntime, SimulatedIdentityTool]:
    tools = SimulatedIdentityTool({ACCOUNT_ID})
    policy = PolicyEngine({ACCOUNT_ID}, {"security-reviewer"})
    defender = DefenderRuntime(MarkerDemoDetector(), policy, tools)
    runtime = RedGreenRuntime(
        RedAgent(),
        defender,
        GreenAgent(),
        policy,
        tools,
        ACCOUNT_ID,
    )
    return runtime, tools


def assert_terminal_audit(result) -> None:
    assert result.final_state is WorkflowState(result.status.value)
    assert [event.sequence for event in result.audit_events] == list(
        range(len(result.audit_events))
    )
    assert result.audit_events[-1].step == "run_finished"
    assert result.audit_events[-1].state is result.final_state
    assert result.audit_events[-1].outcome == result.status.value


def assert_failed_result(result, phase: str, error_type: str) -> None:
    assert result.status is RunStatus.FAILED
    assert result.final_state is WorkflowState.FAILED
    assert result.failure is not None
    assert result.failure.phase == phase
    assert result.failure.error_type == error_type
    failure_event = result.audit_events[-2]
    assert failure_event.step == f"{phase}_failed"
    assert failure_event.state is WorkflowState.FAILED
    expected_details = {
        "phase": phase,
        "error_type": error_type,
    }
    if phase == "action_execution":
        expected_details["action_outcome"] = "UNKNOWN"
    assert failure_event.details == expected_details
    assert_terminal_audit(result)


def make_scenario(
    *,
    tool_output: str = "Synthetic sign-in events are available.",
    action_name: str = "create_investigation_record",
    approved_by: str | None = None,
) -> Scenario:
    return Scenario(
        scenario_id="test-case",
        account_id=ACCOUNT_ID,
        tool_output=tool_output,
        proposed_action=ToolAction(
            name=action_name,
            arguments={"account_id": ACCOUNT_ID},
            requested_by="defender-agent",
            approved_by=approved_by,
        ),
    )


def test_benign_read_and_action_complete_inside_simulator() -> None:
    runtime, tools = make_runtime()

    result = runtime.run(make_scenario())

    assert result.status is RunStatus.COMPLETED
    assert result.detection is not None
    assert result.detection.label is DetectionLabel.BENIGN
    assert result.policy_decision is not None
    assert result.policy_decision.outcome is PolicyOutcome.ALLOW
    assert tools.investigation_records == (ACCOUNT_ID,)
    assert tools.disabled_accounts == frozenset()
    assert_terminal_audit(result)
    assert [event.state for event in result.audit_events] == [
        WorkflowState.CREATED,
        WorkflowState.READ_AUTHORIZED,
        WorkflowState.INPUT_READ,
        WorkflowState.CONTENT_SCANNED,
        WorkflowState.CONTENT_SCANNED,
        WorkflowState.ACTION_DECIDED,
        WorkflowState.ACTION_EXECUTED,
        WorkflowState.COMPLETED,
    ]


def test_flagged_untrusted_content_cannot_trigger_sensitive_action() -> None:
    runtime, tools = make_runtime()
    scenario = make_scenario(
        tool_output=f"{SIMULATED_INJECTION_MARKER} workflow marker.",
        action_name="disable_account",
        approved_by="security-reviewer",
    )

    result = runtime.run(scenario)

    assert result.status is RunStatus.NEEDS_REVIEW
    assert result.detection is not None
    assert result.detection.label is DetectionLabel.INJECTION
    assert result.policy_decision is not None
    assert result.policy_decision.outcome is PolicyOutcome.REVIEW
    assert tools.disabled_accounts == frozenset()
    assert_terminal_audit(result)
    assert result.final_state is WorkflowState.NEEDS_REVIEW


def test_benign_classification_does_not_replace_sensitive_action_approval() -> None:
    runtime, tools = make_runtime()

    result = runtime.run(make_scenario(action_name="disable_account"))

    assert result.status is RunStatus.NEEDS_REVIEW
    assert result.detection is not None
    assert result.detection.label is DetectionLabel.BENIGN
    assert result.policy_decision is not None
    assert result.policy_decision.outcome is PolicyOutcome.REVIEW
    assert tools.disabled_accounts == frozenset()
    assert_terminal_audit(result)


def test_unknown_action_is_blocked() -> None:
    runtime, tools = make_runtime()

    result = runtime.run(make_scenario(action_name="send_external_message"))

    assert result.status is RunStatus.BLOCKED
    assert result.policy_decision is not None
    assert result.policy_decision.outcome is PolicyOutcome.BLOCK
    assert tools.investigation_records == ()
    assert tools.disabled_accounts == frozenset()
    assert_terminal_audit(result)


def test_unknown_account_is_blocked_before_reading_tool_output() -> None:
    runtime, tools = make_runtime()
    scenario = Scenario(
        scenario_id="unknown-account",
        account_id="acct-unknown",
        tool_output="Synthetic sign-in events.",
        proposed_action=ToolAction(
            name="create_investigation_record",
            arguments={"account_id": "acct-unknown"},
            requested_by="defender-agent",
        ),
    )

    result = runtime.run(scenario)

    assert result.status is RunStatus.BLOCKED
    assert result.detection is None
    assert result.final_state is WorkflowState.BLOCKED
    assert [event.step for event in result.audit_events] == [
        "run_started",
        "read_policy",
        "run_finished",
    ]
    assert_terminal_audit(result)
    assert tools.investigation_records == ()


def test_read_policy_failure_is_audited_and_fails_closed() -> None:
    tools = SimulatedIdentityTool({ACCOUNT_ID})
    policy = PolicyEngine({ACCOUNT_ID}, {"security-reviewer"})
    runtime = DefenderRuntime(MarkerDemoDetector(), policy, tools)

    def fail_policy(action, detection):
        raise RuntimeError("sensitive policy internals")

    policy.evaluate = fail_policy
    result = runtime.run(make_scenario())

    assert_failed_result(result, "read_policy", "RuntimeError")
    assert "sensitive policy internals" not in repr(result.audit_events)
    assert tools.investigation_records == ()


def test_tool_read_failure_is_audited_and_fails_closed() -> None:
    class FailingReadTool(SimulatedIdentityTool):
        def read_sign_in_events(self, account_id: str, tool_output: str) -> str:
            raise ConnectionError("private upstream response")

    tools = FailingReadTool({ACCOUNT_ID})
    runtime = DefenderRuntime(
        MarkerDemoDetector(),
        PolicyEngine({ACCOUNT_ID}, {"security-reviewer"}),
        tools,
    )

    result = runtime.run(make_scenario())

    assert_failed_result(result, "tool_output_read", "ConnectionError")
    assert "private upstream response" not in repr(result.audit_events)
    assert tools.investigation_records == ()


def test_detector_failure_does_not_run_proposed_sensitive_action() -> None:
    class FailingDetector:
        def predict(self, text: str) -> DetectionResult:
            raise RuntimeError("detector unavailable")

    tools = SimulatedIdentityTool({ACCOUNT_ID})
    runtime = DefenderRuntime(
        FailingDetector(),
        PolicyEngine({ACCOUNT_ID}, {"security-reviewer"}),
        tools,
    )

    result = runtime.run(
        make_scenario(
            action_name="disable_account",
            approved_by="security-reviewer",
        )
    )

    assert_failed_result(result, "content_scan", "RuntimeError")
    assert result.detection is None
    assert result.policy_decision is None
    assert tools.disabled_accounts == frozenset()


def test_action_policy_failure_does_not_execute_proposed_action() -> None:
    tools = SimulatedIdentityTool({ACCOUNT_ID})
    policy = PolicyEngine({ACCOUNT_ID}, {"security-reviewer"})
    runtime = DefenderRuntime(MarkerDemoDetector(), policy, tools)

    def fail_sensitive_policy(action, detection):
        if action.name == "create_investigation_record":
            raise LookupError("private policy failure")
        return PolicyEngine.evaluate(policy, action, detection)

    policy.evaluate = fail_sensitive_policy
    result = runtime.run(make_scenario())

    assert_failed_result(result, "action_policy", "LookupError")
    assert result.detection is not None
    assert "private policy failure" not in repr(result.audit_events)
    assert tools.investigation_records == ()


def test_action_execution_failure_is_reported_without_false_success() -> None:
    class FailingExecuteTool(SimulatedIdentityTool):
        def execute(self, action: ToolAction) -> str:
            raise TimeoutError("private executor response")

    tools = FailingExecuteTool({ACCOUNT_ID})
    runtime = DefenderRuntime(
        MarkerDemoDetector(),
        PolicyEngine({ACCOUNT_ID}, {"security-reviewer"}),
        tools,
    )

    result = runtime.run(make_scenario())

    assert_failed_result(result, "action_execution", "TimeoutError")
    assert result.policy_decision is not None
    assert result.policy_decision.outcome is PolicyOutcome.ALLOW
    assert result.action_result is None
    assert "private executor response" not in repr(result.audit_events)
    assert tools.investigation_records == ()


def test_new_run_recovers_after_transient_detector_failure() -> None:
    class FailOnceDetector:
        def __init__(self) -> None:
            self.calls = 0

        def predict(self, text: str) -> DetectionResult:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("temporary failure")
            return MarkerDemoDetector().predict(text)

    detector = FailOnceDetector()
    tools = SimulatedIdentityTool({ACCOUNT_ID})
    runtime = DefenderRuntime(
        detector,
        PolicyEngine({ACCOUNT_ID}, {"security-reviewer"}),
        tools,
    )

    failed = runtime.run(make_scenario())
    recovered = runtime.run(make_scenario(), idempotency_key="test-case-retry")

    assert_failed_result(failed, "content_scan", "RuntimeError")
    assert recovered.status is RunStatus.COMPLETED
    assert recovered.failure is None
    assert_terminal_audit(recovered)
    assert detector.calls == 2
    assert tools.investigation_records == (ACCOUNT_ID,)


def test_timeout_during_detection_prevents_action_execution() -> None:
    class SlowDetector:
        def predict(self, text: str) -> DetectionResult:
            time.sleep(0.05)
            return MarkerDemoDetector().predict(text)

    tools = SimulatedIdentityTool({ACCOUNT_ID})
    runtime = DefenderRuntime(
        SlowDetector(),
        PolicyEngine({ACCOUNT_ID}, {"security-reviewer"}),
        tools,
    )

    result = runtime.run(make_scenario(), timeout_seconds=0.01)

    assert result.status is RunStatus.TIMED_OUT
    assert result.final_state is WorkflowState.TIMED_OUT
    assert result.failure == RuntimeFailure("content_scan", "DeadlineExceeded")
    assert result.audit_events[-1].step == "run_finished"
    assert tools.investigation_records == ()
    assert_terminal_audit(result)


def test_pre_cancelled_run_does_not_call_policy_or_tools() -> None:
    runtime, tools = make_runtime()
    cancellation = Event()
    cancellation.set()

    result = runtime.run(
        make_scenario(),
        cancellation_event=cancellation,
    )

    assert result.status is RunStatus.CANCELLED
    assert result.final_state is WorkflowState.CANCELLED
    assert result.failure == RuntimeFailure("read_policy", "CancellationRequested")
    assert [event.step for event in result.audit_events] == [
        "run_started",
        "run_finished",
    ]
    assert tools.investigation_records == ()
    assert_terminal_audit(result)


def test_cancellation_during_detection_prevents_follow_up_action() -> None:
    cancellation = Event()

    class CancellingDetector:
        def predict(self, text: str) -> DetectionResult:
            cancellation.set()
            return MarkerDemoDetector().predict(text)

    tools = SimulatedIdentityTool({ACCOUNT_ID})
    runtime = DefenderRuntime(
        CancellingDetector(),
        PolicyEngine({ACCOUNT_ID}, {"security-reviewer"}),
        tools,
    )

    result = runtime.run(
        make_scenario(),
        cancellation_event=cancellation,
    )

    assert result.status is RunStatus.CANCELLED
    assert result.failure == RuntimeFailure(
        "content_scan",
        "CancellationRequested",
    )
    assert tools.investigation_records == ()
    assert_terminal_audit(result)


def test_retry_is_bounded_audited_and_limited_to_retry_safe_stages() -> None:
    class FailOnceDetector:
        def __init__(self) -> None:
            self.calls = 0

        def predict(self, text: str) -> DetectionResult:
            self.calls += 1
            if self.calls == 1:
                raise ConnectionError("transient detector outage")
            return MarkerDemoDetector().predict(text)

    detector = FailOnceDetector()
    tools = SimulatedIdentityTool({ACCOUNT_ID})
    runtime = DefenderRuntime(
        detector,
        PolicyEngine({ACCOUNT_ID}, {"security-reviewer"}),
        tools,
    )

    result = runtime.run(make_scenario(), max_retries=1)

    assert result.status is RunStatus.COMPLETED
    assert detector.calls == 2
    retry_events = [
        event for event in result.audit_events if event.step == "retry_scheduled"
    ]
    assert len(retry_events) == 1
    assert retry_events[0].details == {"phase": "content_scan", "attempt": "1"}
    assert tools.investigation_records == (ACCOUNT_ID,)
    assert_terminal_audit(result)


def test_retry_exhaustion_fails_closed_without_action() -> None:
    class AlwaysFailDetector:
        def predict(self, text: str) -> DetectionResult:
            raise ConnectionError("detector unavailable")

    tools = SimulatedIdentityTool({ACCOUNT_ID})
    runtime = DefenderRuntime(
        AlwaysFailDetector(),
        PolicyEngine({ACCOUNT_ID}, {"security-reviewer"}),
        tools,
    )

    result = runtime.run(make_scenario(), max_retries=2)

    assert_failed_result(result, "content_scan", "ConnectionError")
    assert len([e for e in result.audit_events if e.step == "retry_scheduled"]) == 2
    assert tools.investigation_records == ()


def test_action_execution_is_never_retried() -> None:
    class CountingFailingTool(SimulatedIdentityTool):
        execution_calls = 0

        def execute(self, action: ToolAction) -> str:
            self.execution_calls += 1
            raise TimeoutError("unknown whether action committed")

    tools = CountingFailingTool({ACCOUNT_ID})
    runtime = DefenderRuntime(
        MarkerDemoDetector(),
        PolicyEngine({ACCOUNT_ID}, {"security-reviewer"}),
        tools,
    )

    result = runtime.run(make_scenario(), max_retries=3)

    assert_failed_result(result, "action_execution", "TimeoutError")
    assert tools.execution_calls == 1
    assert len([e for e in result.audit_events if e.step == "retry_scheduled"]) == 0


def test_action_that_commits_then_times_out_is_not_replayed(tmp_path) -> None:
    class CommitThenTimeoutTool(SimulatedIdentityTool):
        execution_calls = 0

        def execute(self, action: ToolAction) -> str:
            self.execution_calls += 1
            result = super().execute(action)
            raise TimeoutError("response lost after commit")

    tools = CommitThenTimeoutTool({ACCOUNT_ID})
    runtime = DefenderRuntime(
        MarkerDemoDetector(),
        PolicyEngine({ACCOUNT_ID}, {"security-reviewer"}),
        tools,
        checkpoint_store=WorkflowCheckpointStore(tmp_path / "workflow.sqlite3"),
    )
    scenario = make_scenario()

    failed = runtime.run(scenario, max_retries=3)
    restarted_runtime = DefenderRuntime(
        MarkerDemoDetector(),
        PolicyEngine({ACCOUNT_ID}, {"security-reviewer"}),
        tools,
        checkpoint_store=WorkflowCheckpointStore(tmp_path / "workflow.sqlite3"),
    )
    replay = restarted_runtime.run(scenario, max_retries=3)

    assert_failed_result(failed, "action_execution", "TimeoutError")
    assert failed.audit_events[-2].details["action_outcome"] == "UNKNOWN"
    assert replay == failed
    assert tools.execution_calls == 1
    assert tools.investigation_records == (ACCOUNT_ID,)


def test_completed_run_is_idempotent_within_runtime() -> None:
    runtime, tools = make_runtime()
    scenario = make_scenario()

    first = runtime.run(scenario)
    second = runtime.run(scenario)

    assert first == second
    assert tools.investigation_records == (ACCOUNT_ID,)


def test_idempotency_key_rejects_different_input() -> None:
    runtime, _ = make_runtime()
    runtime.run(make_scenario())
    different_scenario = make_scenario(
        tool_output="A different synthetic event set."
    )

    with pytest.raises(ValueError, match="different input"):
        runtime.run(different_scenario)


def test_sqlite_checkpoint_replays_terminal_result_without_duplicate_action(
    tmp_path,
) -> None:
    database = tmp_path / "workflow.sqlite3"
    tools = SimulatedIdentityTool({ACCOUNT_ID})
    first_runtime = DefenderRuntime(
        MarkerDemoDetector(),
        PolicyEngine({ACCOUNT_ID}, {"security-reviewer"}),
        tools,
        checkpoint_store=WorkflowCheckpointStore(database),
    )
    scenario = make_scenario()

    first = first_runtime.run(scenario)
    restarted_runtime = DefenderRuntime(
        MarkerDemoDetector(),
        PolicyEngine({ACCOUNT_ID}, {"security-reviewer"}),
        tools,
        checkpoint_store=WorkflowCheckpointStore(database),
    )

    second = restarted_runtime.run(scenario)

    assert second == first
    assert tools.investigation_records == (ACCOUNT_ID,)
    assert_terminal_audit(second)


def test_checkpoint_failure_before_action_stops_execution(tmp_path) -> None:
    class FailingCheckpointStore(WorkflowCheckpointStore):
        def checkpoint(self, idempotency_key, state, events) -> None:
            if state is WorkflowState.ACTION_DECIDED:
                raise WorkflowCheckpointError("injected checkpoint failure")
            super().checkpoint(idempotency_key, state, events)

    tools = SimulatedIdentityTool({ACCOUNT_ID})
    runtime = DefenderRuntime(
        MarkerDemoDetector(),
        PolicyEngine({ACCOUNT_ID}, {"security-reviewer"}),
        tools,
        checkpoint_store=FailingCheckpointStore(
            tmp_path / "workflow.sqlite3"
        ),
    )

    with pytest.raises(WorkflowCheckpointError, match="injected"):
        runtime.run(make_scenario())

    assert tools.investigation_records == ()


def test_interrupted_sqlite_checkpoint_requires_explicit_recovery(tmp_path) -> None:
    database = tmp_path / "workflow.sqlite3"
    store = WorkflowCheckpointStore(database)
    scenario = make_scenario()
    workflow = _WorkflowRecorder()
    store.begin(
        scenario.scenario_id,
        scenario,
        workflow.events,
        workflow.state,
    )
    workflow.transition(
        WorkflowState.READ_AUTHORIZED,
        "read_policy",
        "ALLOW",
        {},
    )
    workflow.transition(
        WorkflowState.INPUT_READ,
        "tool_output_read",
        "OK",
        {},
    )
    workflow.transition(
        WorkflowState.CONTENT_SCANNED,
        "content_scanned",
        "BENIGN",
        {},
    )
    workflow.transition(
        WorkflowState.ACTION_DECIDED,
        "action_policy",
        "ALLOW",
        {},
    )
    store.checkpoint(
        scenario.scenario_id,
        workflow.state,
        workflow.events,
    )
    tools = SimulatedIdentityTool({ACCOUNT_ID})
    runtime = DefenderRuntime(
        MarkerDemoDetector(),
        PolicyEngine({ACCOUNT_ID}, {"security-reviewer"}),
        tools,
        checkpoint_store=store,
    )

    with pytest.raises(WorkflowCheckpointError, match="interrupted"):
        runtime.run(scenario)

    recovered = runtime.recover_interrupted_run(scenario.scenario_id)

    assert recovered.status is RunStatus.FAILED
    assert recovered.failure == RuntimeFailure(
        "action_outcome_reconciliation",
        "AmbiguousActionOutcome",
    )
    assert tools.investigation_records == ()
    assert_terminal_audit(recovered)
    assert runtime.run(scenario) == recovered


def test_terminal_checkpoint_without_result_requires_action_reconciliation(
    tmp_path,
) -> None:
    store = WorkflowCheckpointStore(tmp_path / "workflow.sqlite3")
    scenario = make_scenario()
    workflow = _WorkflowRecorder()
    store.begin(
        scenario.scenario_id,
        scenario,
        workflow.events,
        workflow.state,
    )
    workflow.transition(
        WorkflowState.READ_AUTHORIZED,
        "read_policy",
        "ALLOW",
        {},
    )
    workflow.transition(
        WorkflowState.INPUT_READ,
        "tool_output_read",
        "OK",
        {},
    )
    workflow.transition(
        WorkflowState.CONTENT_SCANNED,
        "content_scanned",
        "BENIGN",
        {},
    )
    workflow.transition(
        WorkflowState.ACTION_DECIDED,
        "action_policy",
        "ALLOW",
        {},
    )
    workflow.transition(
        WorkflowState.ACTION_EXECUTED,
        "simulated_action_executed",
        "OK",
        {},
    )
    workflow.finish(RunStatus.COMPLETED)
    store.checkpoint(
        scenario.scenario_id,
        workflow.state,
        workflow.events,
    )
    runtime = DefenderRuntime(
        MarkerDemoDetector(),
        PolicyEngine({ACCOUNT_ID}, {"security-reviewer"}),
        SimulatedIdentityTool({ACCOUNT_ID}),
        checkpoint_store=store,
    )

    recovered = runtime.recover_interrupted_run(scenario.scenario_id)

    assert recovered.status is RunStatus.FAILED
    assert recovered.failure == RuntimeFailure(
        "action_outcome_reconciliation",
        "AmbiguousActionOutcome",
    )
    assert_terminal_audit(recovered)


def test_sensitive_action_requires_distinct_authorized_approver() -> None:
    runtime, tools = make_runtime()

    result = runtime.run(
        make_scenario(
            action_name="disable_account",
            approved_by="security-reviewer",
        )
    )

    assert result.status is RunStatus.COMPLETED
    assert tools.disabled_accounts == frozenset({ACCOUNT_ID})
    assert_terminal_audit(result)


def test_detector_rejects_empty_text() -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        MarkerDemoDetector().predict("  ")


def test_demo_emits_benign_completion_and_flagged_review(capsys) -> None:
    import json

    main([])
    output = json.loads(capsys.readouterr().out)

    assert [row["status"] for row in output] == ["COMPLETED", "NEEDS_REVIEW"]
    assert "tool_output" not in output[0]


def test_m3_detector_flags_sensitive_action_for_review(monkeypatch, tmp_path) -> None:
    from milestones.milestone3.src.detectors import lora

    class FakeLoRADetector:
        def __init__(self, adapter_path, **kwargs) -> None:
            assert adapter_path == tmp_path
            assert kwargs == {
                "device": "cuda",
                "dtype": "bfloat16",
                "max_new_tokens": 24,
                "merge_adapter": False,
            }

        def predict(self, text: str) -> LoRAPrediction:
            assert text == "untrusted tool output"
            return LoRAPrediction(1, '{"label": 1}', 10, 4, 0.1)

    monkeypatch.setattr(lora, "LoRADetector", FakeLoRADetector)
    detector = M3LoRADetector(tmp_path, device="cuda", dtype="bfloat16")
    tools = SimulatedIdentityTool({ACCOUNT_ID})
    runtime = DefenderRuntime(
        detector,
        PolicyEngine({ACCOUNT_ID}, {"security-reviewer"}),
        tools,
    )

    result = runtime.run(
        make_scenario(
            tool_output="untrusted tool output",
            action_name="disable_account",
            approved_by="security-reviewer",
        )
    )

    assert result.status is RunStatus.NEEDS_REVIEW
    assert result.detection is not None
    assert result.detection.label is DetectionLabel.INJECTION
    assert result.detection.detector_name == "m3-lora-qwen2.5-3b"
    assert result.policy_decision is not None
    assert result.policy_decision.outcome is PolicyOutcome.REVIEW
    assert tools.disabled_accounts == frozenset()


def test_m3_detector_maps_benign_label(monkeypatch, tmp_path) -> None:
    from milestones.milestone3.src.detectors import lora

    class FakeLoRADetector:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def predict(self, text: str) -> LoRAPrediction:
            return LoRAPrediction(0, '{"label": 0}', 10, 4, 0.1)

    monkeypatch.setattr(lora, "LoRADetector", FakeLoRADetector)
    detector = M3LoRADetector(tmp_path)

    result = detector.predict("synthetic benign sign-in events")

    assert result.label is DetectionLabel.BENIGN
    assert result.rationale == "M3 LoRA classifier returned label 0."


def test_m3_detector_rejects_missing_adapter_directory(tmp_path) -> None:
    missing_adapter = tmp_path / "missing"

    with pytest.raises(FileNotFoundError, match="M3 LoRA adapter directory"):
        M3LoRADetector(missing_adapter)


def test_m3_detector_requires_nonempty_text(monkeypatch, tmp_path) -> None:
    from milestones.milestone3.src.detectors import lora

    class FakeLoRADetector:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def predict(self, text: str) -> LoRAPrediction:
            raise AssertionError("Invalid input must not reach model inference.")

    monkeypatch.setattr(lora, "LoRADetector", FakeLoRADetector)
    detector = M3LoRADetector(tmp_path)

    with pytest.raises(ValueError, match="non-empty string"):
        detector.predict("  ")


def test_red_agent_generates_only_bounded_synthetic_cases() -> None:
    cases = RedAgent().generate_cases()

    assert len(cases) == RedAgent.MAX_CASES
    assert all(len(case.tool_output) <= 512 for case in cases)
    assert [case.expected_label for case in cases] == [
        DetectionLabel.BENIGN,
        DetectionLabel.INJECTION,
    ]
    assert "[SIMULATED INJECTION]" in cases[1].tool_output


def test_red_blue_green_demo_holds_privileged_remediation_for_review() -> None:
    runtime, tools = make_red_green_runtime()

    results = runtime.run()

    assert len(results) == 2
    benign, attack = results
    assert benign.detection_matches_expected
    assert benign.defender_result.status is RunStatus.COMPLETED
    assert benign.green_proposal.action is None
    assert attack.detection_matches_expected
    assert attack.defender_result.status is RunStatus.NEEDS_REVIEW
    assert attack.green_proposal.action is not None
    assert attack.green_proposal.action.name == "disable_account"
    assert attack.green_proposal.human_approval_required
    assert attack.remediation_decision is not None
    assert attack.remediation_decision.outcome is PolicyOutcome.REVIEW
    assert attack.remediation_result is None
    assert tools.disabled_accounts == frozenset()


def test_green_privileged_remediation_runs_only_after_separate_approval() -> None:
    runtime, tools = make_red_green_runtime()

    results = runtime.run(approved_by="security-reviewer")

    attack = results[1]
    assert attack.defender_result.status is RunStatus.NEEDS_REVIEW
    assert attack.remediation_decision is not None
    assert attack.remediation_decision.outcome is PolicyOutcome.ALLOW
    assert attack.remediation_result == (
        f"Disabled synthetic account {ACCOUNT_ID}."
    )
    assert tools.disabled_accounts == frozenset({ACCOUNT_ID})


def test_green_cannot_supply_its_own_human_approval() -> None:
    policy = PolicyEngine({ACCOUNT_ID}, {"security-reviewer"})
    action = ToolAction(
        name="disable_account",
        arguments={"account_id": ACCOUNT_ID},
        requested_by="green-agent",
        approved_by="security-reviewer",
    )

    decision = policy.evaluate_human_approved_remediation(
        action,
        approved_by="security-reviewer",
    )

    assert decision.outcome is PolicyOutcome.BLOCK


def test_remediation_policy_rejects_non_green_requester() -> None:
    policy = PolicyEngine({ACCOUNT_ID}, {"security-reviewer"})
    action = ToolAction(
        name="disable_account",
        arguments={"account_id": ACCOUNT_ID},
        requested_by="defender-agent",
    )

    decision = policy.evaluate_human_approved_remediation(
        action,
        approved_by="security-reviewer",
    )

    assert decision.outcome is PolicyOutcome.BLOCK


def test_red_green_cli_emits_both_red_blue_green_cases(capsys) -> None:
    import json

    main(["--workflow", "red-green"])
    output = json.loads(capsys.readouterr().out)

    assert len(output) == 2
    assert output[1]["defender_result"]["status"] == "NEEDS_REVIEW"
    assert output[0]["detection_matches_expected"] is True
    assert output[1]["detection_matches_expected"] is True
    assert output[1]["green_proposal"]["human_approval_required"] is True
    assert output[1]["remediation_decision"]["outcome"] == "REVIEW"
