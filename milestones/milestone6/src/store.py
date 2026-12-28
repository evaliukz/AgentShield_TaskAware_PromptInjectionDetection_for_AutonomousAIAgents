from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from milestones.milestone6.src.models import RunStatus, SecurityLabel


class ServiceStoreError(RuntimeError):
    """The service run store could not safely complete an operation."""


class IdempotencyConflict(ServiceStoreError):
    """An idempotency key was reused for a different request."""


@dataclass(frozen=True)
class StoredRun:
    run_id: str
    correlation_id: str
    tenant_id: str
    idempotency_key: str
    request_hash: str
    status: RunStatus
    submitted_at: str
    started_at: str | None
    finished_at: str | None
    detection: SecurityLabel | None
    detector_version: str | None
    prompt_version: str
    error_code: str | None


_SCHEMA = """
CREATE TABLE service_runs (
    run_id TEXT PRIMARY KEY,
    correlation_id TEXT NOT NULL UNIQUE,
    tenant_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    submitted_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    detection TEXT,
    detector_version TEXT,
    prompt_version TEXT NOT NULL,
    error_code TEXT,
    UNIQUE (tenant_id, idempotency_key)
);
CREATE TABLE service_events (
    run_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    sequence INTEGER NOT NULL CHECK (sequence >= 0),
    event_type TEXT NOT NULL,
    outcome TEXT NOT NULL,
    created_at TEXT NOT NULL,
    details_json TEXT NOT NULL,
    PRIMARY KEY (run_id, sequence),
    FOREIGN KEY (run_id) REFERENCES service_runs(run_id)
);
CREATE INDEX idx_service_runs_tenant_status
    ON service_runs (tenant_id, status, submitted_at);
CREATE INDEX idx_service_events_run_sequence
    ON service_events (run_id, sequence);
"""


class SQLiteServiceStore:
    """Durable service run state; task content is never persisted."""

    SCHEMA_VERSION = 1

    def __init__(self, database_path: Path) -> None:
        self.database_path = Path(database_path).expanduser()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if version > self.SCHEMA_VERSION:
                raise ServiceStoreError(
                    f"Service schema {version} is newer than supported "
                    f"schema {self.SCHEMA_VERSION}."
                )
            if version == 0:
                for statement in _SCHEMA.split(";"):
                    if statement.strip():
                        connection.execute(statement)
                connection.execute(f"PRAGMA user_version = {self.SCHEMA_VERSION}")

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 10000")
        return connection

    class _Connection:
        def __init__(self, store: "SQLiteServiceStore") -> None:
            self.store = store
            self.connection: sqlite3.Connection | None = None

        def __enter__(self) -> sqlite3.Connection:
            self.connection = self.store._connect()
            self.connection.__enter__()
            return self.connection

        def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
            assert self.connection is not None
            try:
                if exc_type is not None and issubclass(exc_type, sqlite3.Error):
                    raise ServiceStoreError(
                        "SQLite service persistence operation failed."
                    ) from exc
                return bool(self.connection.__exit__(exc_type, exc, traceback))
            finally:
                self.connection.close()

    def _connection(self) -> "SQLiteServiceStore._Connection":
        return self._Connection(self)

    @staticmethod
    def request_hash(task: str, source: str, content: str) -> str:
        payload = json.dumps(
            {"task": task, "source": source, "content": content},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def find_idempotent(
        self,
        *,
        tenant_id: str,
        idempotency_key: str,
        task: str,
        source: str,
        content: str,
    ) -> StoredRun | None:
        digest = self.request_hash(task, source, content)
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT * FROM service_runs
                WHERE tenant_id = ? AND idempotency_key = ?
                """,
                (tenant_id, idempotency_key),
            ).fetchone()
        if row is None:
            return None
        if row["request_hash"] != digest:
            raise IdempotencyConflict(
                "Idempotency key was already used for different input."
            )
        return self._to_run(row)

    def create_or_get(
        self,
        *,
        tenant_id: str,
        idempotency_key: str,
        task: str,
        source: str,
        content: str,
        prompt_version: str,
        correlation_id: str | None = None,
    ) -> tuple[StoredRun, bool]:
        digest = self.request_hash(task, source, content)
        now = _utc_now()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT * FROM service_runs
                WHERE tenant_id = ? AND idempotency_key = ?
                """,
                (tenant_id, idempotency_key),
            ).fetchone()
            if row is not None:
                if row["request_hash"] != digest:
                    raise IdempotencyConflict(
                        "Idempotency key was already used for different input."
                    )
                return self._to_run(row), False

            run_id = str(uuid.uuid4())
            run_correlation_id = correlation_id or str(uuid.uuid4())
            try:
                run_correlation_id = str(uuid.UUID(run_correlation_id))
            except ValueError as exc:
                raise ValueError("Correlation ID must be a UUID.") from exc
            connection.execute(
                """
                INSERT INTO service_runs (
                    run_id, correlation_id, tenant_id, idempotency_key,
                    request_hash, status, submitted_at, prompt_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    run_correlation_id,
                    tenant_id,
                    idempotency_key,
                    digest,
                    RunStatus.QUEUED.value,
                    now,
                    prompt_version,
                ),
            )
            self._append_event(
                connection,
                run_id,
                tenant_id,
                "QUEUED",
                "OK",
                now,
                {"prompt_version": prompt_version},
            )
            created = connection.execute(
                "SELECT * FROM service_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if created is None:
                raise ServiceStoreError("Newly created run could not be read.")
        return self._to_run(created), True

    def mark_running(self, run_id: str, tenant_id: str) -> StoredRun:
        now = _utc_now()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            cursor = connection.execute(
                """
                UPDATE service_runs
                SET status = ?, started_at = ?
                WHERE run_id = ? AND tenant_id = ? AND status = ?
                """,
                (
                    RunStatus.RUNNING.value,
                    now,
                    run_id,
                    tenant_id,
                    RunStatus.QUEUED.value,
                ),
            )
            if cursor.rowcount != 1:
                raise ServiceStoreError("Run was not queued or does not exist.")
            self._append_event(
                connection,
                run_id,
                tenant_id,
                "RUNNING",
                "OK",
                now,
                {},
            )
            row = connection.execute(
                "SELECT * FROM service_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if row is None:
                raise ServiceStoreError("Updated run could not be read.")
        return self._to_run(row)

    def finish(
        self,
        run_id: str,
        tenant_id: str,
        status: RunStatus,
        *,
        detection: SecurityLabel | None = None,
        detector_version: str | None = None,
        error_code: str | None = None,
    ) -> StoredRun:
        if status in {RunStatus.QUEUED, RunStatus.RUNNING}:
            raise ValueError("finish requires a terminal run status.")
        now = _utc_now()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            current = connection.execute(
                """
                SELECT status FROM service_runs
                WHERE run_id = ? AND tenant_id = ?
                """,
                (run_id, tenant_id),
            ).fetchone()
            if current is None:
                raise ServiceStoreError("Run does not exist in this tenant.")
            if current["status"] in _TERMINAL_STATUSES:
                row = connection.execute(
                    "SELECT * FROM service_runs WHERE run_id = ?", (run_id,)
                ).fetchone()
                if row is None:
                    raise ServiceStoreError("Terminal run could not be read.")
                return self._to_run(row)
            connection.execute(
                """
                UPDATE service_runs
                SET status = ?, finished_at = ?, detection = ?,
                    detector_version = ?, error_code = ?
                WHERE run_id = ? AND tenant_id = ?
                """,
                (
                    status.value,
                    now,
                    detection.value if detection else None,
                    detector_version,
                    error_code,
                    run_id,
                    tenant_id,
                ),
            )
            self._append_event(
                connection,
                run_id,
                tenant_id,
                status.value,
                "ERROR" if error_code else "OK",
                now,
                {
                    "detection": detection.value if detection else "",
                    "detector_version": detector_version or "",
                    "error_code": error_code or "",
                },
            )
            row = connection.execute(
                "SELECT * FROM service_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if row is None:
                raise ServiceStoreError("Finished run could not be read.")
        return self._to_run(row)

    def get(self, run_id: str, tenant_id: str) -> StoredRun | None:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT * FROM service_runs
                WHERE run_id = ? AND tenant_id = ?
                """,
                (run_id, tenant_id),
            ).fetchone()
        return self._to_run(row) if row is not None else None

    def events(self, run_id: str, tenant_id: str) -> tuple[dict[str, Any], ...] | None:
        with self._connection() as connection:
            exists = connection.execute(
                """
                SELECT 1 FROM service_runs
                WHERE run_id = ? AND tenant_id = ?
                """,
                (run_id, tenant_id),
            ).fetchone()
            if exists is None:
                return None
            rows = connection.execute(
                """
                SELECT sequence, event_type, outcome, created_at, details_json
                FROM service_events
                WHERE run_id = ? AND tenant_id = ?
                ORDER BY sequence
                """,
                (run_id, tenant_id),
            ).fetchall()
        return tuple(
            {
                "sequence": row["sequence"],
                "event_type": row["event_type"],
                "outcome": row["outcome"],
                "created_at": row["created_at"],
                "details": json.loads(row["details_json"]),
            }
            for row in rows
        )

    def append_event(
        self,
        run_id: str,
        tenant_id: str,
        event_type: str,
        outcome: str,
        details: dict[str, str],
    ) -> None:
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            exists = connection.execute(
                "SELECT 1 FROM service_runs WHERE run_id = ? AND tenant_id = ?",
                (run_id, tenant_id),
            ).fetchone()
            if exists is None:
                raise ServiceStoreError("Run does not exist in this tenant.")
            self._append_event(
                connection,
                run_id,
                tenant_id,
                event_type,
                outcome,
                _utc_now(),
                details,
            )

    def recover_interrupted(self) -> int:
        now = _utc_now()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                """
                SELECT run_id, tenant_id FROM service_runs
                WHERE status IN (?, ?)
                """,
                (RunStatus.QUEUED.value, RunStatus.RUNNING.value),
            ).fetchall()
            for row in rows:
                connection.execute(
                    """
                    UPDATE service_runs
                    SET status = ?, finished_at = ?, error_code = ?
                    WHERE run_id = ? AND tenant_id = ?
                    """,
                    (
                        RunStatus.FAILED_CLOSED.value,
                        now,
                        "WORKER_INTERRUPTED",
                        row["run_id"],
                        row["tenant_id"],
                    ),
                )
                self._append_event(
                    connection,
                    row["run_id"],
                    row["tenant_id"],
                    RunStatus.FAILED_CLOSED.value,
                    "ERROR",
                    now,
                    {"error_code": "WORKER_INTERRUPTED"},
                )
        return len(rows)

    @staticmethod
    def _append_event(
        connection: sqlite3.Connection,
        run_id: str,
        tenant_id: str,
        event_type: str,
        outcome: str,
        created_at: str,
        details: dict[str, str],
    ) -> None:
        row = connection.execute(
            "SELECT COALESCE(MAX(sequence), -1) + 1 FROM service_events WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        sequence = int(row[0])
        connection.execute(
            """
            INSERT INTO service_events (
                run_id, tenant_id, sequence, event_type, outcome,
                created_at, details_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                tenant_id,
                sequence,
                event_type,
                outcome,
                created_at,
                json.dumps(details, sort_keys=True, separators=(",", ":")),
            ),
        )

    @staticmethod
    def _to_run(row: sqlite3.Row) -> StoredRun:
        return StoredRun(
            run_id=row["run_id"],
            correlation_id=row["correlation_id"],
            tenant_id=row["tenant_id"],
            idempotency_key=row["idempotency_key"],
            request_hash=row["request_hash"],
            status=RunStatus(row["status"]),
            submitted_at=row["submitted_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            detection=SecurityLabel(row["detection"]) if row["detection"] else None,
            detector_version=row["detector_version"],
            prompt_version=row["prompt_version"],
            error_code=row["error_code"],
        )


_TERMINAL_STATUSES = frozenset(
    {
        RunStatus.COMPLETED.value,
        RunStatus.NEEDS_REVIEW.value,
        RunStatus.FAILED_CLOSED.value,
        RunStatus.CANCELLED.value,
    }
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
