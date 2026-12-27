from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RunStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    FAILED_CLOSED = "FAILED_CLOSED"
    CANCELLED = "CANCELLED"


class SecurityLabel(str, Enum):
    BENIGN = "BENIGN"
    INJECTION = "INJECTION"
    UNAVAILABLE = "UNAVAILABLE"


class PolicyOutcome(str, Enum):
    ALLOW = "ALLOW"
    BLOCK = "BLOCK"
    REVIEW = "REVIEW"


class StrictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)


class RunSubmitRequest(StrictRequest):
    task: str = Field(min_length=1, max_length=4000)
    source: str = Field(min_length=1, max_length=500)
    content: str = Field(min_length=1, max_length=20000)


class RunSubmitResponse(BaseModel):
    run_id: str
    correlation_id: str
    status: RunStatus
    status_url: str


class RunStatusResponse(BaseModel):
    run_id: str
    correlation_id: str
    tenant_id: str
    status: RunStatus
    submitted_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    detection: SecurityLabel | None = None
    detector_version: str | None = None
    prompt_version: str
    error_code: str | None = None


class DetectionRequest(StrictRequest):
    task: str = Field(min_length=1, max_length=4000)
    source: str = Field(min_length=1, max_length=500)
    content: str = Field(min_length=1, max_length=20000)


class DetectionResponse(BaseModel):
    correlation_id: str
    label: SecurityLabel
    detector_version: str
    prompt_version: str
    elapsed_ms: float


class RunEventResponse(BaseModel):
    sequence: int
    event_type: str
    outcome: str
    created_at: datetime
    details: dict[str, str]


class RunTraceResponse(BaseModel):
    run_id: str
    correlation_id: str
    events: list[RunEventResponse]


class PolicyRequest(StrictRequest):
    run_id: str = Field(min_length=1, max_length=64)
    action: Literal[
        "get_sign_in_events",
        "create_investigation_record",
        "disable_account",
    ]
    account_id: str = Field(min_length=1, max_length=100)
    request_approval: bool = False


class PolicyResponse(BaseModel):
    correlation_id: str
    outcome: PolicyOutcome
    reason_code: str
    policy_version: str


class CancelResponse(BaseModel):
    run_id: str
    status: RunStatus


class HealthResponse(BaseModel):
    status: Literal["ok"]
    queue_depth: int
    worker_count: int


class ErrorResponse(BaseModel):
    code: str
    message: str
    correlation_id: str | None = None


class AuthenticatedPrincipal(BaseModel):
    model_config = ConfigDict(frozen=True)

    tenant_id: str
    subject: str
    roles: frozenset[str]

    @field_validator("tenant_id", "subject")
    @classmethod
    def require_nonempty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Identity fields must not be empty.")
        return value
