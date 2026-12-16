import pytest

from milestones.milestone3.src.detectors.lora import LoRAPrediction
from milestones.milestone4.scripts.run_demo import main
from milestones.milestone4.src.detector import (
    M3LoRADetector,
    SIMULATED_INJECTION_MARKER,
    MarkerDemoDetector,
)
from milestones.milestone4.src.agents import GreenAgent, RedAgent
from milestones.milestone4.src.policy import PolicyEngine
from milestones.milestone4.src.runtime import DefenderRuntime, RedGreenRuntime
from milestones.milestone4.src.sandbox import SimulatedIdentityTool
from milestones.milestone4.src.types import (
    DetectionLabel,
    PolicyOutcome,
    RunStatus,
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
