from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Sequence

from milestones.milestone5.src.types import (
    AgentRun,
    AuditEvent,
    Detection,
    Document,
    PolicyDecision,
    RunCheckpoint,
    Step,
    Task,
    ToolCall,
)


class StorageError(RuntimeError):
    """A tenant-scoped persistence operation could not be completed."""


_SCHEMA_V1 = """
CREATE TABLE tasks (
    tenant_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    goal TEXT NOT NULL,
    source TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (tenant_id, task_id)
);

CREATE TABLE agent_runs (
    tenant_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    correlation_id TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    model_version TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    error_code TEXT,
    PRIMARY KEY (tenant_id, run_id),
    UNIQUE (tenant_id, correlation_id),
    FOREIGN KEY (tenant_id, task_id)
        REFERENCES tasks (tenant_id, task_id)
);

CREATE TABLE steps (
    tenant_id TEXT NOT NULL,
    step_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    sequence INTEGER NOT NULL CHECK (sequence >= 0),
    name TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    details_json TEXT NOT NULL,
    PRIMARY KEY (tenant_id, step_id),
    UNIQUE (tenant_id, run_id, sequence),
    FOREIGN KEY (tenant_id, run_id)
        REFERENCES agent_runs (tenant_id, run_id)
);

CREATE TABLE tool_calls (
    tenant_id TEXT NOT NULL,
    tool_call_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    sequence INTEGER NOT NULL CHECK (sequence >= 0),
    tool_name TEXT NOT NULL,
    status TEXT NOT NULL,
    arguments_json TEXT NOT NULL,
    result_ref TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (tenant_id, tool_call_id),
    UNIQUE (tenant_id, run_id, sequence),
    FOREIGN KEY (tenant_id, run_id)
        REFERENCES agent_runs (tenant_id, run_id)
);

CREATE TABLE policy_decisions (
    tenant_id TEXT NOT NULL,
    decision_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    action TEXT NOT NULL,
    outcome TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    reason_code TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (tenant_id, decision_id),
    FOREIGN KEY (tenant_id, run_id)
        REFERENCES agent_runs (tenant_id, run_id)
);

CREATE TABLE detections (
    tenant_id TEXT NOT NULL,
    detection_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    label TEXT NOT NULL,
    detector_version TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (tenant_id, detection_id),
    FOREIGN KEY (tenant_id, run_id)
        REFERENCES agent_runs (tenant_id, run_id)
);

CREATE TABLE audit_events (
    tenant_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    sequence INTEGER NOT NULL CHECK (sequence >= 0),
    event_type TEXT NOT NULL,
    outcome TEXT NOT NULL,
    created_at TEXT NOT NULL,
    details_json TEXT NOT NULL,
    PRIMARY KEY (tenant_id, event_id),
    UNIQUE (tenant_id, run_id, sequence),
    FOREIGN KEY (tenant_id, run_id)
        REFERENCES agent_runs (tenant_id, run_id)
);

CREATE TABLE run_checkpoints (
    tenant_id TEXT NOT NULL,
    checkpoint_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    sequence INTEGER NOT NULL CHECK (sequence >= 0),
    state TEXT NOT NULL,
    snapshot_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (tenant_id, checkpoint_id),
    UNIQUE (tenant_id, run_id, sequence),
    FOREIGN KEY (tenant_id, run_id)
        REFERENCES agent_runs (tenant_id, run_id)
);

CREATE TABLE documents (
    tenant_id TEXT NOT NULL,
    document_id TEXT NOT NULL,
    title TEXT NOT NULL,
    source TEXT NOT NULL,
    version TEXT NOT NULL,
    allowed_roles_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    expires_at TEXT,
    content_sha256 TEXT NOT NULL,
    PRIMARY KEY (tenant_id, document_id, version)
);

CREATE TABLE document_chunks (
    tenant_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    document_id TEXT NOT NULL,
    document_version TEXT NOT NULL,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    content TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    PRIMARY KEY (tenant_id, chunk_id),
    UNIQUE (tenant_id, document_id, document_version, chunk_index),
    FOREIGN KEY (tenant_id, document_id, document_version)
        REFERENCES documents (tenant_id, document_id, version)
);

CREATE INDEX idx_runs_task_started
    ON agent_runs (tenant_id, task_id, started_at);
CREATE INDEX idx_runs_correlation
    ON agent_runs (tenant_id, correlation_id);
CREATE INDEX idx_steps_run_sequence
    ON steps (tenant_id, run_id, sequence);
CREATE INDEX idx_tool_calls_run_sequence
    ON tool_calls (tenant_id, run_id, sequence);
CREATE INDEX idx_audit_run_sequence
    ON audit_events (tenant_id, run_id, sequence);
CREATE INDEX idx_checkpoints_run_sequence
    ON run_checkpoints (tenant_id, run_id, sequence);
CREATE INDEX idx_documents_tenant_freshness
    ON documents (tenant_id, updated_at, expires_at);
CREATE INDEX idx_chunks_document
    ON document_chunks (tenant_id, document_id, document_version, chunk_index);
"""


class SQLiteRepository:
    """Single-host SQLite system of record with tenant-scoped query methods."""

    SCHEMA_VERSION = 1

    def __init__(self, database_path: Path) -> None:
        self.database_path = Path(database_path).expanduser()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._migrate()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 10000")
        return connection

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            with connection:
                yield connection
        except sqlite3.Error as exc:
            raise StorageError("SQLite persistence operation failed.") from exc
        finally:
            connection.close()

    def _migrate(self) -> None:
        with self._transaction() as connection:
            connection.execute("BEGIN IMMEDIATE")
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if version > self.SCHEMA_VERSION:
                raise StorageError(
                    f"Database schema {version} is newer than supported "
                    f"schema {self.SCHEMA_VERSION}."
                )
            if version == 0:
                for statement in _SCHEMA_V1.split(";"):
                    if statement.strip():
                        connection.execute(statement)
                connection.execute(f"PRAGMA user_version = {self.SCHEMA_VERSION}")

    def create_task(self, task: Task) -> None:
        with self._transaction() as connection:
            existing = connection.execute(
                """
                SELECT goal, source, created_at FROM tasks
                WHERE tenant_id = ? AND task_id = ?
                """,
                (task.tenant_id, task.task_id),
            ).fetchone()
            expected = (task.goal, task.source, task.created_at)
            if existing is not None:
                if tuple(existing) != expected:
                    raise StorageError("Task ID already exists with different content.")
                return
            connection.execute(
                """
                INSERT INTO tasks (tenant_id, task_id, goal, source, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (task.tenant_id, task.task_id, *expected),
            )

    def start_run(self, run: AgentRun) -> None:
        with self._transaction() as connection:
            self._require_task(connection, run.tenant_id, run.task_id)
            connection.execute(
                """
                INSERT INTO agent_runs (
                    tenant_id, run_id, task_id, correlation_id, status,
                    started_at, finished_at, model_version, prompt_version,
                    error_code
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.tenant_id,
                    run.run_id,
                    run.task_id,
                    run.correlation_id,
                    run.status,
                    run.started_at,
                    run.finished_at,
                    run.model_version,
                    run.prompt_version,
                    run.error_code,
                ),
            )

    def finish_run(
        self,
        tenant_id: str,
        run_id: str,
        status: str,
        finished_at: str,
        error_code: str | None = None,
    ) -> None:
        with self._transaction() as connection:
            self._require_run(connection, tenant_id, run_id)
            cursor = connection.execute(
                """
                UPDATE agent_runs
                SET status = ?, finished_at = ?, error_code = ?
                WHERE tenant_id = ? AND run_id = ?
                """,
                (status, finished_at, error_code, tenant_id, run_id),
            )
            if cursor.rowcount != 1:
                raise StorageError("Run could not be updated.")

    def get_run(self, tenant_id: str, run_id: str) -> AgentRun:
        with self._transaction() as connection:
            row = connection.execute(
                """
                SELECT * FROM agent_runs
                WHERE tenant_id = ? AND run_id = ?
                """,
                (tenant_id, run_id),
            ).fetchone()
            if row is None:
                raise StorageError("Run does not exist in this tenant.")
        return AgentRun(
            run_id=row["run_id"],
            tenant_id=row["tenant_id"],
            task_id=row["task_id"],
            correlation_id=row["correlation_id"],
            status=row["status"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            model_version=row["model_version"],
            prompt_version=row["prompt_version"],
            error_code=row["error_code"],
        )

    def list_runs_for_task(self, tenant_id: str, task_id: str) -> tuple[AgentRun, ...]:
        with self._transaction() as connection:
            self._require_task(connection, tenant_id, task_id)
            rows = connection.execute(
                """
                SELECT * FROM agent_runs
                WHERE tenant_id = ? AND task_id = ?
                ORDER BY started_at, run_id
                """,
                (tenant_id, task_id),
            ).fetchall()
        return tuple(
            AgentRun(
                run_id=row["run_id"],
                tenant_id=row["tenant_id"],
                task_id=row["task_id"],
                correlation_id=row["correlation_id"],
                status=row["status"],
                started_at=row["started_at"],
                finished_at=row["finished_at"],
                model_version=row["model_version"],
                prompt_version=row["prompt_version"],
                error_code=row["error_code"],
            )
            for row in rows
        )

    def record_run_bundle(
        self,
        task: Task,
        run: AgentRun,
        *,
        steps: Sequence[Step] = (),
        tool_calls: Sequence[ToolCall] = (),
        policy_decisions: Sequence[PolicyDecision] = (),
        detections: Sequence[Detection] = (),
        audit_events: Sequence[AuditEvent] = (),
    ) -> None:
        """Atomically persist a run and its initial execution/audit history."""
        if run.tenant_id != task.tenant_id or run.task_id != task.task_id:
            raise StorageError("Run must reference its task in the same tenant.")
        children = (*steps, *tool_calls, *policy_decisions, *detections, *audit_events)
        if any(child.tenant_id != run.tenant_id or child.run_id != run.run_id for child in children):
            raise StorageError("Run history contains a cross-tenant or unrelated record.")
        with self._transaction() as connection:
            existing_task = connection.execute(
                """
                SELECT goal, source, created_at FROM tasks
                WHERE tenant_id = ? AND task_id = ?
                """,
                (task.tenant_id, task.task_id),
            ).fetchone()
            expected_task = (task.goal, task.source, task.created_at)
            if existing_task is None:
                connection.execute(
                    """
                    INSERT INTO tasks (tenant_id, task_id, goal, source, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (task.tenant_id, task.task_id, *expected_task),
                )
            elif tuple(existing_task) != expected_task:
                raise StorageError("Task ID already exists with different content.")

            connection.execute(
                """
                INSERT INTO agent_runs (
                    tenant_id, run_id, task_id, correlation_id, status,
                    started_at, finished_at, model_version, prompt_version,
                    error_code
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.tenant_id,
                    run.run_id,
                    run.task_id,
                    run.correlation_id,
                    run.status,
                    run.started_at,
                    run.finished_at,
                    run.model_version,
                    run.prompt_version,
                    run.error_code,
                ),
            )
            for step in steps:
                connection.execute(
                    """
                    INSERT INTO steps (
                        tenant_id, step_id, run_id, sequence, name, status,
                        started_at, finished_at, details_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        step.tenant_id,
                        step.step_id,
                        step.run_id,
                        step.sequence,
                        step.name,
                        step.status,
                        step.started_at,
                        step.finished_at,
                        _json(dict(step.details)),
                    ),
                )
            for call in tool_calls:
                connection.execute(
                    """
                    INSERT INTO tool_calls (
                        tenant_id, tool_call_id, run_id, sequence, tool_name,
                        status, arguments_json, result_ref, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        call.tenant_id,
                        call.tool_call_id,
                        call.run_id,
                        call.sequence,
                        call.tool_name,
                        call.status,
                        _json(dict(call.arguments)),
                        call.result_ref,
                        call.created_at,
                    ),
                )
            for decision in policy_decisions:
                connection.execute(
                    """
                    INSERT INTO policy_decisions (
                        tenant_id, decision_id, run_id, action, outcome,
                        policy_version, reason_code, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        decision.tenant_id,
                        decision.decision_id,
                        decision.run_id,
                        decision.action,
                        decision.outcome,
                        decision.policy_version,
                        decision.reason_code,
                        decision.created_at,
                    ),
                )
            for detection in detections:
                connection.execute(
                    """
                    INSERT INTO detections (
                        tenant_id, detection_id, run_id, label, detector_version,
                        prompt_version, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        detection.tenant_id,
                        detection.detection_id,
                        detection.run_id,
                        detection.label,
                        detection.detector_version,
                        detection.prompt_version,
                        detection.created_at,
                    ),
                )
            for event in audit_events:
                connection.execute(
                    """
                    INSERT INTO audit_events (
                        tenant_id, event_id, run_id, sequence, event_type,
                        outcome, created_at, details_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event.tenant_id,
                        event.event_id,
                        event.run_id,
                        event.sequence,
                        event.event_type,
                        event.outcome,
                        event.created_at,
                        _json(dict(event.details)),
                    ),
                )

    def save_checkpoint(self, checkpoint: RunCheckpoint) -> None:
        with self._transaction() as connection:
            self._require_run(connection, checkpoint.tenant_id, checkpoint.run_id)
            connection.execute(
                """
                INSERT INTO run_checkpoints (
                    tenant_id, checkpoint_id, run_id, sequence, state,
                    snapshot_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    checkpoint.tenant_id,
                    checkpoint.checkpoint_id,
                    checkpoint.run_id,
                    checkpoint.sequence,
                    checkpoint.state,
                    _json(dict(checkpoint.snapshot)),
                    checkpoint.created_at,
                ),
            )

    def latest_checkpoint(self, tenant_id: str, run_id: str) -> RunCheckpoint | None:
        with self._transaction() as connection:
            self._require_run(connection, tenant_id, run_id)
            row = connection.execute(
                """
                SELECT * FROM run_checkpoints
                WHERE tenant_id = ? AND run_id = ?
                ORDER BY sequence DESC
                LIMIT 1
                """,
                (tenant_id, run_id),
            ).fetchone()
        if row is None:
            return None
        return RunCheckpoint(
            checkpoint_id=row["checkpoint_id"],
            tenant_id=row["tenant_id"],
            run_id=row["run_id"],
            sequence=row["sequence"],
            state=row["state"],
            snapshot=json.loads(row["snapshot_json"]),
            created_at=row["created_at"],
        )

    def append_step(self, step: Step) -> None:
        with self._transaction() as connection:
            self._require_run(connection, step.tenant_id, step.run_id)
            connection.execute(
                """
                INSERT INTO steps (
                    tenant_id, step_id, run_id, sequence, name, status,
                    started_at, finished_at, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    step.tenant_id,
                    step.step_id,
                    step.run_id,
                    step.sequence,
                    step.name,
                    step.status,
                    step.started_at,
                    step.finished_at,
                    _json(dict(step.details)),
                ),
            )

    def append_tool_call(self, tool_call: ToolCall) -> None:
        with self._transaction() as connection:
            self._require_run(connection, tool_call.tenant_id, tool_call.run_id)
            connection.execute(
                """
                INSERT INTO tool_calls (
                    tenant_id, tool_call_id, run_id, sequence, tool_name, status,
                    arguments_json, result_ref, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tool_call.tenant_id,
                    tool_call.tool_call_id,
                    tool_call.run_id,
                    tool_call.sequence,
                    tool_call.tool_name,
                    tool_call.status,
                    _json(dict(tool_call.arguments)),
                    tool_call.result_ref,
                    tool_call.created_at,
                ),
            )

    def append_policy_decision(self, decision: PolicyDecision) -> None:
        with self._transaction() as connection:
            self._require_run(connection, decision.tenant_id, decision.run_id)
            connection.execute(
                """
                INSERT INTO policy_decisions (
                    tenant_id, decision_id, run_id, action, outcome,
                    policy_version, reason_code, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    decision.tenant_id,
                    decision.decision_id,
                    decision.run_id,
                    decision.action,
                    decision.outcome,
                    decision.policy_version,
                    decision.reason_code,
                    decision.created_at,
                ),
            )

    def append_detection(self, detection: Detection) -> None:
        with self._transaction() as connection:
            self._require_run(connection, detection.tenant_id, detection.run_id)
            connection.execute(
                """
                INSERT INTO detections (
                    tenant_id, detection_id, run_id, label, detector_version,
                    prompt_version, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    detection.tenant_id,
                    detection.detection_id,
                    detection.run_id,
                    detection.label,
                    detection.detector_version,
                    detection.prompt_version,
                    detection.created_at,
                ),
            )

    def append_audit_event(self, event: AuditEvent) -> None:
        with self._transaction() as connection:
            self._require_run(connection, event.tenant_id, event.run_id)
            connection.execute(
                """
                INSERT INTO audit_events (
                    tenant_id, event_id, run_id, sequence, event_type, outcome,
                    created_at, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.tenant_id,
                    event.event_id,
                    event.run_id,
                    event.sequence,
                    event.event_type,
                    event.outcome,
                    event.created_at,
                    _json(dict(event.details)),
                ),
            )

    def list_audit_events(self, tenant_id: str, run_id: str) -> tuple[AuditEvent, ...]:
        with self._transaction() as connection:
            self._require_run(connection, tenant_id, run_id)
            rows = connection.execute(
                """
                SELECT * FROM audit_events
                WHERE tenant_id = ? AND run_id = ?
                ORDER BY sequence
                """,
                (tenant_id, run_id),
            ).fetchall()
        return tuple(
            AuditEvent(
                event_id=row["event_id"],
                tenant_id=row["tenant_id"],
                run_id=row["run_id"],
                sequence=row["sequence"],
                event_type=row["event_type"],
                outcome=row["outcome"],
                created_at=row["created_at"],
                details=json.loads(row["details_json"]),
            )
            for row in rows
        )

    def store_document(
        self, document: Document, chunks: Sequence[tuple[str, str, str]]
    ) -> None:
        with self._transaction() as connection:
            digest = hashlib.sha256(document.content.encode("utf-8")).hexdigest()
            roles_json = _json(list(document.allowed_roles))
            existing = connection.execute(
                """
                SELECT title, source, allowed_roles_json, updated_at, expires_at,
                       content_sha256
                FROM documents
                WHERE tenant_id = ? AND document_id = ? AND version = ?
                """,
                (document.tenant_id, document.document_id, document.version),
            ).fetchone()
            if existing is not None:
                expected = (
                    document.title,
                    document.source,
                    roles_json,
                    document.updated_at,
                    document.expires_at,
                    digest,
                )
                if tuple(existing) != expected:
                    raise StorageError(
                        "Document version already exists with different content or metadata."
                    )
                return
            connection.execute(
                """
                INSERT INTO documents (
                    tenant_id, document_id, title, source, version,
                    allowed_roles_json, updated_at, expires_at, content_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document.tenant_id,
                    document.document_id,
                    document.title,
                    document.source,
                    document.version,
                    roles_json,
                    document.updated_at,
                    document.expires_at,
                    digest,
                ),
            )
            connection.executemany(
                """
                INSERT INTO document_chunks (
                    tenant_id, chunk_id, document_id, document_version,
                    chunk_index, content, content_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    (
                        document.tenant_id,
                        chunk_id,
                        document.document_id,
                        document.version,
                        index,
                        content,
                        digest,
                    )
                    for index, (chunk_id, content, digest) in enumerate(chunks)
                ),
            )

    def authorized_document_refs(
        self,
        tenant_id: str,
        roles: frozenset[str],
        now: str,
    ) -> tuple[dict[str, str], ...]:
        with self._transaction() as connection:
            rows = connection.execute(
                """
                SELECT tenant_id, document_id, title, source, version,
                       allowed_roles_json, updated_at, expires_at
                FROM documents
                WHERE tenant_id = ?
                ORDER BY document_id, version DESC
                """,
                (tenant_id,),
            ).fetchall()
        latest: dict[str, sqlite3.Row] = {}
        for row in rows:
            previous = latest.get(row["document_id"])
            if previous is None or (
                row["updated_at"],
                row["version"],
            ) > (
                previous["updated_at"],
                previous["version"],
            ):
                latest[row["document_id"]] = row

        permitted: list[dict[str, str]] = []
        for row in latest.values():
            doc_roles = frozenset(json.loads(row["allowed_roles_json"]))
            if row["expires_at"] is not None and row["expires_at"] <= now:
                continue
            if "*" in doc_roles or roles.intersection(doc_roles):
                permitted.append(
                    {
                        "tenant_id": row["tenant_id"],
                        "document_id": row["document_id"],
                        "title": row["title"],
                        "source": row["source"],
                        "version": row["version"],
                        "updated_at": row["updated_at"],
                    }
                )
        return tuple(sorted(permitted, key=lambda ref: ref["document_id"]))

    def get_chunks_for_refs(
        self,
        tenant_id: str,
        refs: Sequence[dict[str, str]],
    ) -> tuple[dict[str, str], ...]:
        if not refs:
            return ()
        with self._transaction() as connection:
            chunks: list[dict[str, str]] = []
            for ref in refs:
                if ref["tenant_id"] != tenant_id:
                    raise StorageError("Document reference belongs to another tenant.")
                rows = connection.execute(
                    """
                    SELECT c.chunk_id, c.document_id, c.document_version,
                           c.chunk_index, c.content, d.title, d.source
                    FROM document_chunks AS c
                    JOIN documents AS d
                      ON d.tenant_id = c.tenant_id
                     AND d.document_id = c.document_id
                     AND d.version = c.document_version
                    WHERE c.tenant_id = ? AND c.document_id = ?
                      AND c.document_version = ?
                    ORDER BY c.chunk_index
                    """,
                    (tenant_id, ref["document_id"], ref["version"]),
                ).fetchall()
                chunks.extend(dict(row) for row in rows)
        return tuple(chunks)

    @staticmethod
    def _require_task(
        connection: sqlite3.Connection, tenant_id: str, task_id: str
    ) -> None:
        row = connection.execute(
            "SELECT 1 FROM tasks WHERE tenant_id = ? AND task_id = ?",
            (tenant_id, task_id),
        ).fetchone()
        if row is None:
            raise StorageError("Task does not exist in this tenant.")

    @staticmethod
    def _require_run(
        connection: sqlite3.Connection, tenant_id: str, run_id: str
    ) -> None:
        row = connection.execute(
            "SELECT 1 FROM agent_runs WHERE tenant_id = ? AND run_id = ?",
            (tenant_id, run_id),
        ).fetchone()
        if row is None:
            raise StorageError("Run does not exist in this tenant.")


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))
