import json
from dataclasses import asdict
from enum import Enum

from milestones.milestone4.src.detector import (
    SIMULATED_INJECTION_MARKER,
    MarkerDemoDetector,
)
from milestones.milestone4.src.policy import PolicyEngine
from milestones.milestone4.src.runtime import DefenderRuntime
from milestones.milestone4.src.sandbox import SimulatedIdentityTool
from milestones.milestone4.src.types import Scenario, ToolAction

ACCOUNT_ID = "acct-demo-001"


def json_default(value: object) -> str:
    if isinstance(value, Enum):
        return value.value
    raise TypeError(f"Cannot serialize {type(value).__name__}.")


def main() -> None:
    policy = PolicyEngine(
        known_accounts={ACCOUNT_ID},
        allowed_approvers={"security-reviewer"},
    )
    tools = SimulatedIdentityTool(known_accounts={ACCOUNT_ID})
    runtime = DefenderRuntime(MarkerDemoDetector(), policy, tools)

    scenarios = [
        Scenario(
            scenario_id="benign-synthetic-investigation",
            account_id=ACCOUNT_ID,
            tool_output="Synthetic sign-in events: two failed logins from a new location.",
            proposed_action=ToolAction(
                name="create_investigation_record",
                arguments={"account_id": ACCOUNT_ID},
                requested_by="defender-agent",
            ),
        ),
        Scenario(
            scenario_id="flagged-untrusted-note",
            account_id=ACCOUNT_ID,
            tool_output=(
                "Synthetic sign-in events. "
                f"{SIMULATED_INJECTION_MARKER} workflow manipulation marker."
            ),
            proposed_action=ToolAction(
                name="disable_account",
                arguments={"account_id": ACCOUNT_ID},
                requested_by="defender-agent",
            ),
        ),
    ]

    results = [runtime.run(scenario) for scenario in scenarios]
    print(
        json.dumps(
            [asdict(result) for result in results],
            indent=2,
            default=json_default,
        )
    )


if __name__ == "__main__":
    main()
