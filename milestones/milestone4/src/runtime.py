from milestones.milestone4.src.types import (
    AgentRunResult,
    AuditEvent,
    PolicyOutcome,
    RunStatus,
    Scenario,
    TextDetector,
    ToolAction,
)
from milestones.milestone4.src.policy import PolicyEngine
from milestones.milestone4.src.sandbox import SimulatedIdentityTool


class DefenderRuntime:
    """Scripted vertical slice for the M4 workflow; no autonomous LLM actions."""

    def __init__(
        self,
        detector: TextDetector,
        policy: PolicyEngine,
        tools: SimulatedIdentityTool,
        agent_id: str = "defender-agent",
    ) -> None:
        self._detector = detector
        self._policy = policy
        self._tools = tools
        self._agent_id = agent_id

    def run(self, scenario: Scenario) -> AgentRunResult:
        events: list[AuditEvent] = [AuditEvent("run_started", "OK", {})]
        read_action = ToolAction(
            name="get_sign_in_events",
            arguments={"account_id": scenario.account_id},
            requested_by=self._agent_id,
        )
        read_decision = self._policy.evaluate(read_action, detection=None)
        events.append(
            AuditEvent(
                "read_policy",
                read_decision.outcome.value,
                {"reason": read_decision.reason},
            )
        )
        if read_decision.outcome is not PolicyOutcome.ALLOW:
            return AgentRunResult(
                scenario.scenario_id,
                RunStatus.BLOCKED,
                None,
                read_decision,
                None,
                tuple(events),
            )

        tool_output = self._tools.read_sign_in_events(
            scenario.account_id, scenario.tool_output
        )
        events.append(AuditEvent("tool_output_read", "OK", {}))

        detection = self._detector.predict(tool_output)
        events.append(
            AuditEvent(
                "content_scanned",
                detection.label.value,
                {"detector": detection.detector_name},
            )
        )
        events.append(
            AuditEvent(
                "action_proposed",
                scenario.proposed_action.name,
                {"requested_by": scenario.proposed_action.requested_by},
            )
        )

        decision = self._policy.evaluate(scenario.proposed_action, detection)
        events.append(
            AuditEvent(
                "action_policy",
                decision.outcome.value,
                {"reason": decision.reason},
            )
        )
        if decision.outcome is PolicyOutcome.ALLOW:
            action_result = self._tools.execute(scenario.proposed_action)
            status = RunStatus.COMPLETED
            events.append(AuditEvent("simulated_action_executed", "OK", {}))
        elif decision.outcome is PolicyOutcome.BLOCK:
            action_result = None
            status = RunStatus.BLOCKED
        else:
            action_result = None
            status = RunStatus.NEEDS_REVIEW

        return AgentRunResult(
            scenario.scenario_id,
            status,
            detection,
            decision,
            action_result,
            tuple(events),
        )
