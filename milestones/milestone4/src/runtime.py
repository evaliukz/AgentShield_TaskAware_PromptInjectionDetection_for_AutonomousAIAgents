from dataclasses import dataclass

from milestones.milestone4.src.agents import (
    GreenAgent,
    GreenProposal,
    RedAgent,
    RedCase,
)
from milestones.milestone4.src.policy import PolicyEngine
from milestones.milestone4.src.sandbox import SimulatedIdentityTool
from milestones.milestone4.src.types import (
    AgentRunResult,
    AuditEvent,
    PolicyDecision,
    PolicyOutcome,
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


class _WorkflowRecorder:
    _ALLOWED_TRANSITIONS = {
        WorkflowState.CREATED: {
            WorkflowState.READ_AUTHORIZED,
            WorkflowState.BLOCKED,
        },
        WorkflowState.READ_AUTHORIZED: {WorkflowState.INPUT_READ},
        WorkflowState.INPUT_READ: {WorkflowState.CONTENT_SCANNED},
        WorkflowState.CONTENT_SCANNED: {WorkflowState.ACTION_DECIDED},
        WorkflowState.ACTION_DECIDED: {
            WorkflowState.ACTION_EXECUTED,
            WorkflowState.BLOCKED,
            WorkflowState.NEEDS_REVIEW,
        },
        WorkflowState.ACTION_EXECUTED: {WorkflowState.COMPLETED},
        WorkflowState.COMPLETED: set(),
        WorkflowState.BLOCKED: set(),
        WorkflowState.NEEDS_REVIEW: set(),
    }

    def __init__(self) -> None:
        self.state = WorkflowState.CREATED
        self._events: list[AuditEvent] = [
            AuditEvent(
                sequence=0,
                step="run_started",
                outcome="OK",
                state=self.state,
                details={},
            )
        ]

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

    @property
    def events(self) -> tuple[AuditEvent, ...]:
        return tuple(self._events)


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
        workflow = _WorkflowRecorder()
        read_action = ToolAction(
            name="get_sign_in_events",
            arguments={"account_id": scenario.account_id},
            requested_by=self._agent_id,
        )
        read_decision = self._policy.evaluate(read_action, detection=None)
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
        if read_decision.outcome is not PolicyOutcome.ALLOW:
            workflow.finish(RunStatus.BLOCKED)
            return AgentRunResult(
                scenario.scenario_id,
                RunStatus.BLOCKED,
                None,
                read_decision,
                None,
                workflow.events,
                workflow.state,
            )

        tool_output = self._tools.read_sign_in_events(
            scenario.account_id, scenario.tool_output
        )
        workflow.transition(
            WorkflowState.INPUT_READ,
            "tool_output_read",
            "OK",
            {},
        )

        detection = self._detector.predict(tool_output)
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

        decision = self._policy.evaluate(scenario.proposed_action, detection)
        workflow.transition(
            WorkflowState.ACTION_DECIDED,
            "action_policy",
            decision.outcome.value,
            {"reason": decision.reason},
        )
        if decision.outcome is PolicyOutcome.ALLOW:
            action_result = self._tools.execute(scenario.proposed_action)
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

        workflow.finish(status)
        return AgentRunResult(
            scenario.scenario_id,
            status,
            detection,
            decision,
            action_result,
            workflow.events,
            workflow.state,
        )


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
