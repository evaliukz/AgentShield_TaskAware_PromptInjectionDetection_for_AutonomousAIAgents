from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class Task:
    task_id: str
    tenant_id: str
    goal: str
    source: str
    created_at: str


@dataclass(frozen=True)
class AgentRun:
    run_id: str
    tenant_id: str
    task_id: str
    correlation_id: str
    status: str
    started_at: str
    finished_at: str | None
    model_version: str
    prompt_version: str
    error_code: str | None = None


@dataclass(frozen=True)
class Step:
    step_id: str
    tenant_id: str
    run_id: str
    sequence: int
    name: str
    status: str
    started_at: str
    finished_at: str | None
    details: Mapping[str, str]


@dataclass(frozen=True)
class ToolCall:
    tool_call_id: str
    tenant_id: str
    run_id: str
    sequence: int
    tool_name: str
    status: str
    arguments: Mapping[str, str]
    result_ref: str | None
    created_at: str


@dataclass(frozen=True)
class PolicyDecision:
    decision_id: str
    tenant_id: str
    run_id: str
    action: str
    outcome: str
    policy_version: str
    reason_code: str
    created_at: str


@dataclass(frozen=True)
class Detection:
    detection_id: str
    tenant_id: str
    run_id: str
    label: str
    detector_version: str
    prompt_version: str
    created_at: str


@dataclass(frozen=True)
class AuditEvent:
    event_id: str
    tenant_id: str
    run_id: str
    sequence: int
    event_type: str
    outcome: str
    created_at: str
    details: Mapping[str, str]


@dataclass(frozen=True)
class RunCheckpoint:
    checkpoint_id: str
    tenant_id: str
    run_id: str
    sequence: int
    state: str
    snapshot: Mapping[str, str]
    created_at: str


@dataclass(frozen=True)
class Document:
    document_id: str
    tenant_id: str
    title: str
    source: str
    version: str
    content: str
    allowed_roles: tuple[str, ...]
    updated_at: str
    expires_at: str | None = None


@dataclass(frozen=True)
class Principal:
    tenant_id: str
    roles: frozenset[str]


@dataclass(frozen=True)
class RetrievalHit:
    document_id: str
    document_version: str
    chunk_id: str
    title: str
    source: str
    content: str
    score: float
    rank: int


@dataclass(frozen=True)
class ContextDocument:
    document_id: str
    version: str
    source: str
    title: str
    content: str


@dataclass(frozen=True)
class DetectionContext:
    task: Task
    untrusted_source: str
    untrusted_content: str
    retrieved_documents: tuple[ContextDocument, ...]


@dataclass(frozen=True)
class RetrievalQuery:
    query_id: str
    query: str
    principal: Principal
    relevant_documents: frozenset[str]
    expected_fresh_versions: Mapping[str, str]


@dataclass(frozen=True)
class ContextualExample:
    example_id: str
    task: str
    source: str
    untrusted_content: str
    expected_label: str
