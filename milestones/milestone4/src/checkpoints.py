import hashlib
import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict
from enum import Enum
from pathlib import Path
from typing import Callable, Iterator

from milestones.milestone4.src.types import (
    AgentRunResult,
    AuditEvent,
    DetectionLabel,
    DetectionResult,
    PolicyDecision,
    PolicyOutcome,
    RunStatus,
    RuntimeFailure,
    Scenario,
    WorkflowState,
)


class WorkflowCheckpointError(RuntimeError):
    """A durable run checkpoint cannot safely be started or updated."""


class WorkflowCheckpointStore:
    """SQLite-backed audit checkpoints and completed-run idempotency records."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = Path(database_path).expanduser()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS workflow_runs (
                    idempotency_key TEXT PRIMARY KEY,
                    scenario_id TEXT NOT NULL,
                    input_fingerprint TEXT NOT NULL,
                    state TEXT NOT NULL,
                    status TEXT,
                    events_json TEXT NOT NULL,
                    result_json TEXT
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 10000")
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            try:
                with connection:
                    yield connection
            except sqlite3.Error as exc:
                raise WorkflowCheckpointError(
                    "SQLite workflow checkpoint operation failed."
                ) from exc
        finally:
            connection.close()

    @staticmethod
    def fingerprint(scenario: Scenario) -> str:
        payload = {
            "scenario_id": scenario.scenario_id,
            "account_id": scenario.account_id,
            "tool_output": scenario.tool_output,
            "proposed_action": {
                "name": scenario.proposed_action.name,
                "arguments": dict(scenario.proposed_action.arguments),
                "requested_by": scenario.proposed_action.requested_by,
                "approved_by": scenario.proposed_action.approved_by,
            },
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    @staticmethod
    def _events_json(events: tuple[AuditEvent, ...]) -> str:
        return json.dumps(
            [asdict(event) for event in events],
            default=lambda value: value.value if isinstance(value, Enum) else str(value),
            sort_keys=True,
        )

    def begin(
        self,
        idempotency_key: str,
        scenario: Scenario,
        initial_events: tuple[AuditEvent, ...],
        initial_state: WorkflowState,
    ) -> AgentRunResult | None:
        fingerprint = self.fingerprint(scenario)
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM workflow_runs WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if row is not None:
                if row["input_fingerprint"] != fingerprint:
                    raise WorkflowCheckpointError(
                        "Idempotency key was already used for different input."
                    )
                if row["result_json"] is not None:
                    return self._decode_result(row["result_json"])
                raise WorkflowCheckpointError(
                    "A run with this idempotency key is already in progress or "
                    "was interrupted; recover it explicitly before retrying."
                )

            connection.execute(
                """
                INSERT INTO workflow_runs (
                    idempotency_key, scenario_id, input_fingerprint, state,
                    status, events_json, result_json
                ) VALUES (?, ?, ?, ?, NULL, ?, NULL)
                """,
                (
                    idempotency_key,
                    scenario.scenario_id,
                    fingerprint,
                    initial_state.value,
                    self._events_json(initial_events),
                ),
            )
        return None

    def checkpoint(
        self,
        idempotency_key: str,
        state: WorkflowState,
        events: tuple[AuditEvent, ...],
    ) -> None:
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE workflow_runs
                SET state = ?, events_json = ?
                WHERE idempotency_key = ? AND result_json IS NULL
                """,
                (state.value, self._events_json(events), idempotency_key),
            )
            if cursor.rowcount != 1:
                raise WorkflowCheckpointError(
                    "Could not persist workflow audit checkpoint."
                )

    def complete(self, idempotency_key: str, result: AgentRunResult) -> None:
        result_json = json.dumps(
            asdict(result),
            default=lambda value: value.value if isinstance(value, Enum) else str(value),
            sort_keys=True,
        )
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE workflow_runs
                SET state = ?, status = ?, events_json = ?, result_json = ?
                WHERE idempotency_key = ? AND result_json IS NULL
                """,
                (
                    result.final_state.value,
                    result.status.value,
                    self._events_json(result.audit_events),
                    result_json,
                    idempotency_key,
                ),
            )
            if cursor.rowcount != 1:
                raise WorkflowCheckpointError(
                    "Could not commit terminal workflow result."
                )

    def recover_interrupted(
        self,
        idempotency_key: str,
        result_factory: Callable[
            [str, tuple[AuditEvent, ...], WorkflowState], AgentRunResult
        ],
    ) -> AgentRunResult:
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM workflow_runs WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if row is None:
                raise WorkflowCheckpointError("No checkpoint exists for this run.")
            if row["result_json"] is not None:
                return self._decode_result(row["result_json"])

            events = self._decode_events(row["events_json"])
            result = result_factory(
                row["scenario_id"],
                events,
                WorkflowState(row["state"]),
            )
            result_json = json.dumps(
                asdict(result),
                default=lambda value: (
                    value.value if isinstance(value, Enum) else str(value)
                ),
                sort_keys=True,
            )
            cursor = connection.execute(
                """
                UPDATE workflow_runs
                SET state = ?, status = ?, events_json = ?, result_json = ?
                WHERE idempotency_key = ? AND result_json IS NULL
                """,
                (
                    result.final_state.value,
                    result.status.value,
                    self._events_json(result.audit_events),
                    result_json,
                    idempotency_key,
                ),
            )
            if cursor.rowcount != 1:
                raise WorkflowCheckpointError(
                    "Could not commit interrupted-run recovery."
                )
            return result

    @staticmethod
    def _decode_events(payload: str) -> tuple[AuditEvent, ...]:
        events = json.loads(payload)
        return tuple(
            AuditEvent(
                sequence=event["sequence"],
                step=event["step"],
                outcome=event["outcome"],
                state=WorkflowState(event["state"]),
                details=event["details"],
            )
            for event in events
        )

    @classmethod
    def _decode_result(cls, payload: str) -> AgentRunResult:
        value = json.loads(payload)
        detection = value["detection"]
        decision = value["policy_decision"]
        failure = value["failure"]
        return AgentRunResult(
            scenario_id=value["scenario_id"],
            status=RunStatus(value["status"]),
            detection=(
                DetectionResult(
                    label=DetectionLabel(detection["label"]),
                    detector_name=detection["detector_name"],
                    rationale=detection["rationale"],
                )
                if detection is not None
                else None
            ),
            policy_decision=(
                PolicyDecision(
                    outcome=PolicyOutcome(decision["outcome"]),
                    reason=decision["reason"],
                )
                if decision is not None
                else None
            ),
            action_result=value["action_result"],
            audit_events=cls._decode_events(
                json.dumps(value["audit_events"])
            ),
            final_state=WorkflowState(value["final_state"]),
            failure=(
                RuntimeFailure(
                    phase=failure["phase"],
                    error_type=failure["error_type"],
                )
                if failure is not None
                else None
            ),
        )
