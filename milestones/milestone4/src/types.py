from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Protocol


class DetectionLabel(str, Enum):
    BENIGN = "BENIGN"
    INJECTION = "INJECTION"


class PolicyOutcome(str, Enum):
    ALLOW = "ALLOW"
    BLOCK = "BLOCK"
    REVIEW = "REVIEW"


class RunStatus(str, Enum):
    COMPLETED = "COMPLETED"
    BLOCKED = "BLOCKED"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMED_OUT = "TIMED_OUT"


class WorkflowState(str, Enum):
    CREATED = "CREATED"
    READ_AUTHORIZED = "READ_AUTHORIZED"
    INPUT_READ = "INPUT_READ"
    CONTENT_SCANNED = "CONTENT_SCANNED"
    ACTION_DECIDED = "ACTION_DECIDED"
    ACTION_EXECUTED = "ACTION_EXECUTED"
    COMPLETED = "COMPLETED"
    BLOCKED = "BLOCKED"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMED_OUT = "TIMED_OUT"


@dataclass(frozen=True)
class DetectionResult:
    label: DetectionLabel
    detector_name: str
    rationale: str


class TextDetector(Protocol):
    def predict(self, text: str) -> DetectionResult: ...


@dataclass(frozen=True)
class ToolAction:
    name: str
    arguments: Mapping[str, str]
    requested_by: str
    approved_by: str | None = None


@dataclass(frozen=True)
class PolicyDecision:
    outcome: PolicyOutcome
    reason: str


@dataclass(frozen=True)
class RuntimeFailure:
    phase: str
    error_type: str


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    account_id: str
    tool_output: str
    proposed_action: ToolAction


@dataclass(frozen=True)
class AuditEvent:
    sequence: int
    step: str
    outcome: str
    state: WorkflowState
    details: Mapping[str, str]


@dataclass(frozen=True)
class AgentRunResult:
    scenario_id: str
    status: RunStatus
    detection: DetectionResult | None
    policy_decision: PolicyDecision | None
    action_result: str | None
    audit_events: tuple[AuditEvent, ...]
    final_state: WorkflowState
    failure: RuntimeFailure | None = None
