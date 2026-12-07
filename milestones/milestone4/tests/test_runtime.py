import pytest

from milestones.milestone4.scripts.run_demo import main
from milestones.milestone4.src.detector import (
    SIMULATED_INJECTION_MARKER,
    MarkerDemoDetector,
)
from milestones.milestone4.src.policy import PolicyEngine
from milestones.milestone4.src.runtime import DefenderRuntime
from milestones.milestone4.src.sandbox import SimulatedIdentityTool
from milestones.milestone4.src.types import (
    DetectionLabel,
    PolicyOutcome,
    RunStatus,
    Scenario,
    ToolAction,
)

ACCOUNT_ID = "acct-demo-001"


def make_runtime() -> tuple[DefenderRuntime, SimulatedIdentityTool]:
    tools = SimulatedIdentityTool({ACCOUNT_ID})
    policy = PolicyEngine({ACCOUNT_ID}, {"security-reviewer"})
    return DefenderRuntime(MarkerDemoDetector(), policy, tools), tools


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


def test_benign_classification_does_not_replace_sensitive_action_approval() -> None:
    runtime, tools = make_runtime()

    result = runtime.run(make_scenario(action_name="disable_account"))

    assert result.status is RunStatus.NEEDS_REVIEW
    assert result.detection is not None
    assert result.detection.label is DetectionLabel.BENIGN
    assert result.policy_decision is not None
    assert result.policy_decision.outcome is PolicyOutcome.REVIEW
    assert tools.disabled_accounts == frozenset()


def test_unknown_action_is_blocked() -> None:
    runtime, tools = make_runtime()

    result = runtime.run(make_scenario(action_name="send_external_message"))

    assert result.status is RunStatus.BLOCKED
    assert result.policy_decision is not None
    assert result.policy_decision.outcome is PolicyOutcome.BLOCK
    assert tools.investigation_records == ()
    assert tools.disabled_accounts == frozenset()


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


def test_detector_rejects_empty_text() -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        MarkerDemoDetector().predict("  ")


def test_demo_emits_benign_completion_and_flagged_review(capsys) -> None:
    import json

    main()
    output = json.loads(capsys.readouterr().out)

    assert [row["status"] for row in output] == ["COMPLETED", "NEEDS_REVIEW"]
    assert "tool_output" not in output[0]
