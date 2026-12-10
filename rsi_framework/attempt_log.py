"""Host-side SQLite history for individual improvement attempts."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from uuid import uuid4

from .core import ExpectedEffect, JsonValue, StrategyProposal, TaskRequest
from .effect_evidence import (
    EffectAssessment, EffectVerdict, EvaluationRun, EvaluationStatus, RecordedEffect, TaskAssessment,
    TaskFailureKind, TaskObservation,
)
from .replay import WorkerCall, ordered_json
from .tool_evidence import validate_tool_event

# Worker deadlines are positive. A negative value preserves the NOT NULL columns in existing ledgers.
_NO_WORKER_DEADLINE = -1.0

_EFFECT_ROWS = """
    SELECT e.attempt_id, e.execution_id, a.parent_version_id, e.child_version_id,
           COALESCE(e.evaluation_finished_at, e.recorded_at) AS recorded_at,
           r.effect_id, r.expected_effect_json, r.verdict,
           r.observation, r.evidence_json, e.source_execution_id
    FROM effect_assessments AS r
    JOIN effect_executions AS e USING (attempt_id, execution_id)
    JOIN attempts AS a ON a.attempt_id = e.attempt_id
"""
_EVALUATION_COLUMNS = {
    "evaluation_status": (
        "TEXT NOT NULL DEFAULT 'completed' "
        "CHECK (evaluation_status IN ('observed', 'assessor_failed', 'completed'))"
    ),
    "evaluation_finished_at": "TEXT",
    "evaluation_error_type": "TEXT",
    "evaluation_error_message": "TEXT",
    "source_execution_id": "TEXT",
    "assessor_id": "TEXT",
}
_EXPERIMENT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_TASK_VERDICT = """CASE
    WHEN EXISTS (SELECT 1 FROM task_reassessments WHERE run_id = t.run_id)
    THEN (SELECT json_extract(assessment_json, '$.verdict') FROM task_reassessments
          WHERE run_id = t.run_id ORDER BY rowid DESC LIMIT 1)
    ELSE t.assessment_verdict END"""


class AttemptStatus(str, Enum):
    RUNNING = "running"
    NO_PROPOSAL = "no_proposal"
    EXECUTION_FAILED = "execution_failed"
    PATCH_REJECTED = "patch_rejected"
    ARCHIVE_FAILED = "archive_failed"
    ARCHIVED = "archived"


@dataclass(frozen=True, slots=True)
class AttemptRecord:
    attempt_id: str
    parent_version_id: str
    status: AttemptStatus
    started_at: str
    finished_at: str | None
    duration_ms: int | None
    proposal: dict[str, JsonValue] | None
    candidate_version_id: str | None
    child_commit: str | None
    error_type: str | None
    error_message: str | None
    experiment_id: str | None = None
    task_run_id: str | None = None

    @property
    def child_version_id(self) -> str | None:
        return self.candidate_version_id if self.status == AttemptStatus.ARCHIVED else None

    @property
    def expected_effects(self) -> tuple[ExpectedEffect, ...]:
        effects = (self.proposal or {}).get("expected_effects", ())
        return tuple(ExpectedEffect(**effect) for effect in effects)


@dataclass(frozen=True, slots=True)
class HistoryExchange:
    sequence: int
    request: dict[str, JsonValue]
    response: dict[str, JsonValue]


@dataclass(frozen=True, slots=True)
class TaskRunRecord:
    run_id: str
    task: TaskRequest
    experiment_id: str | None
    version_id: str
    commit: str
    image_id: str
    profile: str
    timeout_seconds: float | None
    max_output_bytes: int
    request_json: str
    started_at: str
    finished_at: str | None
    observation: TaskObservation | None
    assessment: TaskAssessment | None
    assessor_id: str | None
    assessor_error: str | None
    candidate_attempt_id: str | None
    baseline_run_id: str | None

    @property
    def regression(self) -> bool:
        return self.baseline_run_id is not None and (
            (self.observation is not None and self.observation.failure_kind == TaskFailureKind.WORKER_DEADLINE_EXCEEDED)
            or (self.assessment is not None and self.assessment.verdict == EffectVerdict.NOT_MET)
        )


class AttemptLog:
    """Persist attempts independently of Git's code and lineage records."""

    def __init__(self, path: str | Path, *, _read_only: bool = False) -> None:
        self.path = Path(path).resolve()
        self._read_only = _read_only
        if _read_only:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS attempts (
                    attempt_id TEXT NOT NULL PRIMARY KEY,
                    parent_version_id TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN (
                        'running', 'no_proposal', 'execution_failed',
                        'patch_rejected', 'archive_failed', 'archived'
                    )),
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    duration_ms INTEGER CHECK (duration_ms >= 0),
                    proposal_json TEXT,
                    candidate_version_id TEXT,
                    child_commit TEXT,
                    error_type TEXT,
                    error_message TEXT,
                    experiment_id TEXT,
                    CHECK ((status = 'running') = (finished_at IS NULL)),
                    CHECK ((status = 'archived') = (child_commit IS NOT NULL)),
                    CHECK (child_commit IS NULL OR candidate_version_id IS NOT NULL)
                );
                CREATE INDEX IF NOT EXISTS attempts_parent_time
                    ON attempts (parent_version_id, started_at DESC);
                CREATE TABLE IF NOT EXISTS history_queries (
                    attempt_id TEXT NOT NULL REFERENCES attempts (attempt_id),
                    sequence INTEGER NOT NULL CHECK (sequence > 0),
                    request_json TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    PRIMARY KEY (attempt_id, sequence)
                );
                CREATE TABLE IF NOT EXISTS effect_executions (
                    attempt_id TEXT NOT NULL REFERENCES attempts (attempt_id),
                    execution_id TEXT NOT NULL,
                    child_version_id TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    observations_json TEXT NOT NULL,
                    report_digest TEXT NOT NULL,
                    PRIMARY KEY (attempt_id, execution_id)
                );
                CREATE TABLE IF NOT EXISTS effect_assessments (
                    attempt_id TEXT NOT NULL,
                    execution_id TEXT NOT NULL,
                    effect_id TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    expected_effect_json TEXT NOT NULL,
                    verdict TEXT NOT NULL CHECK (verdict IN ('met', 'not_met', 'inconclusive')),
                    observation TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    PRIMARY KEY (attempt_id, execution_id, effect_id),
                    FOREIGN KEY (attempt_id, execution_id)
                        REFERENCES effect_executions (attempt_id, execution_id)
                );
                CREATE TABLE IF NOT EXISTS worker_calls (
                    call_id TEXT NOT NULL PRIMARY KEY,
                    attempt_id TEXT NOT NULL REFERENCES attempts (attempt_id),
                    execution_id TEXT,
                    phase TEXT NOT NULL CHECK (phase IN ('proposal', 'parent', 'child')),
                    version_id TEXT NOT NULL,
                    "commit" TEXT NOT NULL,
                    image_id TEXT NOT NULL,
                    profile TEXT NOT NULL,
                    timeout_seconds REAL NOT NULL,
                    max_output_bytes INTEGER NOT NULL,
                    request_json TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('running', 'succeeded', 'failed')),
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    response_json TEXT,
                    error_type TEXT,
                    error_message TEXT
                );
                CREATE INDEX IF NOT EXISTS worker_calls_attempt
                    ON worker_calls (attempt_id, execution_id, started_at);
                CREATE TABLE IF NOT EXISTS worker_history_queries (
                    call_id TEXT NOT NULL REFERENCES worker_calls (call_id),
                    sequence INTEGER NOT NULL CHECK (sequence > 0),
                    request_json TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    PRIMARY KEY (call_id, sequence)
                );
                CREATE TABLE IF NOT EXISTS worker_trace (
                    event_id INTEGER PRIMARY KEY,
                    call_id TEXT NOT NULL REFERENCES worker_calls (call_id),
                    source TEXT NOT NULL CHECK (source IN ('host', 'strategy')),
                    frame_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS worker_trace_call
                    ON worker_trace (call_id, event_id);
                CREATE TABLE IF NOT EXISTS task_runs (
                    run_id TEXT NOT NULL PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    contract_key TEXT NOT NULL,
                    case_key TEXT NOT NULL,
                    task_json TEXT NOT NULL,
                    experiment_id TEXT,
                    version_id TEXT NOT NULL,
                    "commit" TEXT NOT NULL,
                    image_id TEXT NOT NULL,
                    profile TEXT NOT NULL,
                    timeout_seconds REAL NOT NULL,
                    max_output_bytes INTEGER NOT NULL,
                    request_json TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    observation_json TEXT,
                    assessment_json TEXT,
                    assessment_verdict TEXT,
                    assessor_id TEXT,
                    assessor_error TEXT,
                    candidate_attempt_id TEXT REFERENCES attempts (attempt_id),
                    baseline_run_id TEXT REFERENCES task_runs (run_id)
                );
                CREATE INDEX IF NOT EXISTS task_runs_history
                    ON task_runs (experiment_id, task_id, finished_at DESC);
                CREATE TABLE IF NOT EXISTS task_history_queries (
                    run_id TEXT NOT NULL REFERENCES task_runs (run_id),
                    sequence INTEGER NOT NULL CHECK (sequence > 0),
                    request_json TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    PRIMARY KEY (run_id, sequence)
                );
                CREATE TABLE IF NOT EXISTS task_trajectory_events (
                    event_id INTEGER PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES task_runs (run_id),
                    kind TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    payload_json TEXT,
                    exchange_sequence INTEGER,
                    CHECK ((payload_json IS NULL) <> (exchange_sequence IS NULL)),
                    FOREIGN KEY (run_id, exchange_sequence) REFERENCES task_history_queries (run_id, sequence)
                );
                CREATE INDEX IF NOT EXISTS task_trajectory_run ON task_trajectory_events (run_id, event_id);
                CREATE TABLE IF NOT EXISTS task_reassessments (
                    assessment_id TEXT NOT NULL PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES task_runs (run_id),
                    assessor_id TEXT,
                    assessment_json TEXT,
                    assessor_error TEXT,
                    CHECK ((assessment_json IS NULL) <> (assessor_error IS NULL))
                );
                CREATE INDEX IF NOT EXISTS task_reassessments_run ON task_reassessments (run_id);
                CREATE TABLE IF NOT EXISTS tool_events (
                    event_id INTEGER PRIMARY KEY,
                    worker_call_id TEXT REFERENCES worker_calls (call_id),
                    task_run_id TEXT REFERENCES task_runs (run_id),
                    frame_json TEXT NOT NULL,
                    CHECK ((worker_call_id IS NULL) <> (task_run_id IS NULL))
                );
                CREATE INDEX IF NOT EXISTS tool_events_worker ON tool_events (worker_call_id, event_id);
                CREATE INDEX IF NOT EXISTS tool_events_task ON tool_events (task_run_id, event_id);
            """)
            _ensure_columns(conn, "attempts", {
                "experiment_id": "TEXT", "task_run_id": "TEXT REFERENCES task_runs (run_id)",
            })
            _ensure_columns(conn, "effect_executions", _EVALUATION_COLUMNS)
            _ensure_columns(conn, "task_runs", {"baseline_run_id": "TEXT REFERENCES task_runs (run_id)"})
            _ensure_columns(conn, "worker_calls", {"duration_ms": "INTEGER"})
            conn.execute("CREATE INDEX IF NOT EXISTS attempts_experiment_time ON attempts (experiment_id, started_at DESC)")

    @contextmanager
    def _connection(self, timeout: float = 15) -> Iterator[sqlite3.Connection]:
        database = self.path.as_uri() + "?mode=ro&immutable=1" if self._read_only else str(self.path)
        with closing(sqlite3.connect(database, timeout=timeout, uri=self._read_only)) as conn, conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            yield conn

    def snapshot(self, destination: str | Path) -> AttemptLog:
        """Copy the current ledger and open the copy in read-only mode."""
        path = Path(destination).resolve()
        with path.open("xb"):
            pass
        try:
            with self._connection() as source, closing(sqlite3.connect(path)) as target:
                source.backup(target)
        except (OSError, sqlite3.Error):
            path.unlink(missing_ok=True)
            raise
        return AttemptLog(path, _read_only=True)

    # Improvement attempts and candidate registration.

    def begin(
        self, parent_version_id: str, *, experiment_id: str | None = None, task_run_id: str | None = None,
        attempt_id: str | None = None, task_experiment_id: str | None = None,
    ) -> str:
        _validate_experiment_id(experiment_id)
        if task_experiment_id is not None:
            _validate_experiment_id(task_experiment_id)
            if task_run_id is None:
                raise ValueError("A task experiment requires a task run.")
        task_scope = experiment_id if task_experiment_id is None else task_experiment_id
        attempt_id = uuid4().hex if attempt_id is None else attempt_id
        with self._connection() as conn:
            if task_run_id is not None:
                row = conn.execute(
                    "SELECT 1 FROM task_runs WHERE run_id = ? AND version_id = ? AND experiment_id IS ?"
                    " AND finished_at IS NOT NULL", (task_run_id, parent_version_id, task_scope),
                ).fetchone()
                if row is None:
                    raise ValueError("The task run must be completed on this parent in this experiment.")
            conn.execute(
                "INSERT INTO attempts (attempt_id, parent_version_id, status, started_at, experiment_id, task_run_id)"
                " VALUES (?, ?, 'running', ?, ?, ?)",
                (attempt_id, parent_version_id, _utc_now(), experiment_id, task_run_id),
            )
        return attempt_id

    def record_proposal(self, attempt_id: str, proposal: StrategyProposal) -> None:
        data = asdict(proposal)
        if proposal.decision is None:
            data.pop("decision")
        with self._connection() as conn:
            updated = conn.execute(
                "UPDATE attempts SET proposal_json = ?"
                " WHERE attempt_id = ? AND status = 'running' AND proposal_json IS NULL"
                " AND parent_version_id = ?",
                (json.dumps(data, ensure_ascii=False), attempt_id, proposal.parent_id),
            )
            if updated.rowcount != 1:
                raise ValueError(f"Cannot record this proposal for attempt {attempt_id}.")

    def record_candidate(self, attempt_id: str, version_id: str) -> None:
        with self._connection() as conn:
            updated = conn.execute(
                "UPDATE attempts SET candidate_version_id = ?"
                " WHERE attempt_id = ? AND status = 'running' AND proposal_json IS NOT NULL"
                " AND (candidate_version_id IS NULL OR candidate_version_id = ?)",
                (version_id, attempt_id, version_id),
            )
            if updated.rowcount != 1:
                raise ValueError(f"Cannot record this candidate for attempt {attempt_id}.")

    def finish(
        self,
        attempt_id: str,
        status: AttemptStatus,
        *,
        duration_ms: int | None,
        child_commit: str | None = None,
        error: Exception | None = None,
    ) -> AttemptRecord:
        if status == AttemptStatus.RUNNING:
            raise ValueError("Finishing an attempt requires a terminal status.")
        error_type = type(error).__name__ if error is not None else None
        error_message = str(error) if error is not None else None
        with self._connection() as conn:
            updated = conn.execute(
                "UPDATE attempts SET status = ?, finished_at = ?, duration_ms = ?,"
                " child_commit = ?, error_type = ?, error_message = ?"
                " WHERE attempt_id = ? AND status = 'running'",
                (status.value, _utc_now(), duration_ms, child_commit, error_type, error_message, attempt_id),
            )
            record = self._get(conn, attempt_id)
            if updated.rowcount == 0 and (
                record.status,
                record.child_commit,
                record.error_type,
                record.error_message,
            ) != (status, child_commit, error_type, error_message):
                raise ValueError(f"Attempt {attempt_id} already has a different outcome.")
            return record

    def get(self, attempt_id: str, *, _timeout: float = 15) -> AttemptRecord:
        with self._connection(_timeout) as conn:
            return self._get(conn, attempt_id)

    # Task runs and assessment history.

    def begin_task_run(
        self, task: TaskRequest, *, experiment_id: str | None, version_id: str, commit: str,
        image_id: str, profile: str, timeout_seconds: float | None, max_output_bytes: int,
        request_json: str, assessor_id: str | None, candidate_attempt_id: str | None, baseline_run_id: str | None,
        run_id: str | None = None,
    ) -> str:
        _validate_experiment_id(experiment_id)
        run_id = uuid4().hex if run_id is None else run_id
        with self._connection() as conn:
            if candidate_attempt_id is not None:
                candidate = self._get(conn, candidate_attempt_id)
                if candidate.experiment_id != experiment_id or candidate.child_version_id != version_id:
                    raise ValueError("The verification run must match the archived candidate and experiment.")
            if baseline_run_id is not None:
                baseline = conn.execute(
                    "SELECT 1 FROM task_runs AS t WHERE run_id = ? AND case_key = ? AND experiment_id IS ?"
                    f" AND ({_TASK_VERDICT}) = 'met'", (baseline_run_id, task.case_key, experiment_id),
                ).fetchone()
                if baseline is None:
                    raise ValueError("A regression baseline must be a verified run of the same case and experiment.")
            conn.execute(
                'INSERT INTO task_runs (run_id, task_id, contract_key, case_key, task_json, experiment_id,'
                ' version_id, "commit", image_id, profile, timeout_seconds, max_output_bytes,'
                ' request_json, started_at, assessor_id, candidate_attempt_id, baseline_run_id)'
                ' VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                (run_id, task.task_id, task.contract_key, task.case_key, ordered_json(asdict(task)), experiment_id,
                 version_id, commit, image_id, profile,
                 _NO_WORKER_DEADLINE if timeout_seconds is None else timeout_seconds, max_output_bytes,
                 request_json, _utc_now(), assessor_id, candidate_attempt_id, baseline_run_id),
            )
        return run_id

    def record_task_observation(self, run_id: str, observation: TaskObservation) -> None:
        with self._connection() as conn:
            updated = conn.execute(
                "UPDATE task_runs SET observation_json = ?, finished_at = ?"
                " WHERE run_id = ? AND version_id = ? AND finished_at IS NULL",
                (ordered_json(observation.to_dict()), _utc_now(), run_id, observation.version_id),
            )
            if updated.rowcount != 1:
                raise ValueError("The task run is unknown or already observed.")

    def record_task_assessment(
        self, run_id: str, *, assessment: TaskAssessment | None = None, error: str | None = None,
    ) -> None:
        if (assessment is None) == (error is None):
            raise ValueError("Provide a task assessment or an assessor error.")
        if assessment is not None and not isinstance(assessment, TaskAssessment):
            raise ValueError("Expected a TaskAssessment.")
        with self._connection() as conn:
            updated = conn.execute(
                "UPDATE task_runs SET assessment_json = ?, assessment_verdict = ?, assessor_error = ?"
                " WHERE run_id = ? AND observation_json IS NOT NULL"
                " AND assessment_json IS NULL AND assessor_error IS NULL",
                (ordered_json(asdict(assessment)) if assessment is not None else None,
                 assessment.verdict.value if assessment is not None else None, error, run_id),
            )
            if updated.rowcount != 1:
                raise ValueError("The task run is unobserved or already assessed.")

    def task_run(self, run_id: str, *, _timeout: float = 15) -> TaskRunRecord:
        with self._connection(_timeout) as conn:
            row = conn.execute("SELECT * FROM task_runs WHERE run_id = ?", (run_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown task run: {run_id}")
            return _task_run(row)

    def record_task_reassessment(
        self, run_id: str, *, assessment_id: str, assessor_id: str | None = None,
        assessment: TaskAssessment | None = None, error: str | None = None,
    ) -> None:
        if (assessment is None) == (error is None):
            raise ValueError("Provide a task assessment or an assessor error.")
        if assessment is not None and not isinstance(assessment, TaskAssessment):
            raise ValueError("Expected a TaskAssessment.")
        values = (run_id, assessor_id, ordered_json(asdict(assessment)) if assessment is not None else None, error)
        with self._connection() as conn:
            prior = conn.execute(
                "SELECT run_id, assessor_id, assessment_json, assessor_error"
                " FROM task_reassessments WHERE assessment_id = ?", (assessment_id,),
            ).fetchone()
            if prior is not None:
                if tuple(prior) != values:
                    raise ValueError("The reassessment ID already has a different result.")
                return
            inserted = conn.execute(
                "INSERT INTO task_reassessments (assessment_id, run_id, assessor_id, assessment_json, assessor_error)"
                " SELECT ?, run_id, ?, ?, ? FROM task_runs WHERE run_id = ? AND observation_json IS NOT NULL"
                " ON CONFLICT (assessment_id) DO NOTHING", (assessment_id, *values[1:], run_id),
            )
            if inserted.rowcount != 1:
                raise ValueError("The task reassessment has already been recorded.")

    def task_run_with_assessment(self, run_id: str) -> TaskRunRecord:
        original = self.task_run(run_id)
        with self._connection() as conn:
            return _effective_task_run(conn, original)

    def list_task_runs(
        self, task_id: str, *, experiment_id: str | None, case_key: str | None = None,
        passed_only: bool = False, limit: int = 5,
    ) -> tuple[TaskRunRecord, ...]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT t.* FROM task_runs AS t WHERE task_id = ? AND experiment_id IS ? AND finished_at IS NOT NULL"
                f" AND (? IS NULL OR case_key = ?) AND (NOT ? OR ({_TASK_VERDICT}) = 'met')"
                " ORDER BY finished_at DESC, rowid DESC LIMIT ?",
                (task_id, experiment_id, case_key, case_key, passed_only, limit),
            )
            return tuple(_effective_task_run(conn, _task_run(row)) for row in rows)

    def task_regression_baselines(
        self, task: TaskRequest, *, experiment_id: str | None,
    ) -> tuple[TaskRunRecord, ...]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM task_runs WHERE rowid IN ("
                " SELECT rowid FROM (SELECT rowid, ROW_NUMBER() OVER ("
                " PARTITION BY case_key ORDER BY finished_at DESC, rowid DESC) AS position"
                " FROM task_runs AS t WHERE task_id = ? AND experiment_id IS ? AND contract_key = ?"
                f" AND ({_TASK_VERDICT}) = 'met') WHERE position = 1) ORDER BY case_key",
                (task.task_id, experiment_id, task.contract_key),
            )
            return tuple(_effective_task_run(conn, _task_run(row)) for row in rows)

    def list_task_improvements(
        self, task_id: str, *, experiment_id: str | None, limit: int = 5,
    ) -> tuple[AttemptRecord, ...]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT a.* FROM attempts AS a JOIN task_runs AS t ON a.task_run_id = t.run_id"
                " WHERE a.experiment_id IS ? AND t.task_id = ? AND a.finished_at IS NOT NULL"
                " ORDER BY a.finished_at DESC, a.rowid DESC LIMIT ?",
                (experiment_id, task_id, limit),
            )
            return tuple(_record(row) for row in rows)

    # Task trajectories, history exchanges and tool events.

    def record_task_trajectory_event(
        self, run_id: str, kind: str, payload: dict[str, JsonValue],
    ) -> None:
        """Archive an exact solver event while its task run is active."""
        summary = {
            name: value for name in ("path", "check_id", "command", "field", "offset", "exit_code",
                                    "timed_out", "reason", "finish_reason")
            if type(value := payload.get(name)) in (str, int, bool)
        }
        summary = {name: value[:160] if isinstance(value, str) else value for name, value in summary.items()}
        with self._connection(timeout=1) as conn:
            added = conn.execute(
                "INSERT INTO task_trajectory_events (run_id, kind, recorded_at, summary_json, payload_json)"
                " SELECT run_id, ?, ?, ?, ? FROM task_runs WHERE run_id = ? AND finished_at IS NULL",
                (kind, _utc_now(), ordered_json(summary), ordered_json(payload), run_id),
            )
            if added.rowcount != 1:
                raise ValueError("Cannot record a trajectory event for an inactive task run.")

    def task_trajectory_index(
        self, run_id: str, *, recent_limit: int | None = None,
    ) -> tuple[int, list[dict[str, JsonValue]]]:
        """Return the event count and references, or recent action references, oldest first."""
        with self._connection() as conn:
            if not self._has_task_trajectory(conn):
                return 0, []
            columns = "SELECT event_id, kind, recorded_at, summary_json FROM task_trajectory_events WHERE run_id = ?"
            if recent_limit is None:
                rows = list(conn.execute(columns + " ORDER BY event_id", (run_id,)))
                count = len(rows)
            else:
                count = conn.execute(
                    "SELECT count(*) FROM task_trajectory_events WHERE run_id = ?", (run_id,),
                ).fetchone()[0]
                rows = list(conn.execute(
                    columns + " AND kind NOT IN ('model', 'check_output') ORDER BY event_id DESC LIMIT ?",
                    (run_id, recent_limit),
                ))
                rows.reverse()
        return count, [
            {"event_id": row["event_id"], "kind": row["kind"], "recorded_at": row["recorded_at"],
             **json.loads(row["summary_json"])}
            for row in rows
        ]

    def task_trajectory_event(self, run_id: str, event_id: int) -> dict[str, JsonValue] | None:
        """Read one complete recorded event, including model transcripts by reference."""
        with self._connection() as conn:
            if not self._has_task_trajectory(conn):
                return None
            row = conn.execute(
                "SELECT e.*, q.request_json, q.response_json FROM task_trajectory_events AS e"
                " LEFT JOIN task_history_queries AS q ON q.run_id = e.run_id AND q.sequence = e.exchange_sequence"
                " WHERE e.run_id = ? AND e.event_id = ?", (run_id, event_id),
            ).fetchone()
        if row is None:
            return None
        if row["exchange_sequence"] is None:
            payload = json.loads(row["payload_json"])
        else:
            payload = {"sequence": row["exchange_sequence"], "request": json.loads(row["request_json"]),
                       "response": json.loads(row["response_json"])}
        return {"event_id": row["event_id"], "kind": row["kind"], "recorded_at": row["recorded_at"],
                "payload": payload}

    def task_trajectory_actions(self, run_id: str) -> tuple[dict[str, JsonValue], ...]:
        """Read solver actions, excluding traffic checked by replay through other records."""
        with self._connection() as conn:
            if not self._has_task_trajectory(conn):
                return ()
            rows = conn.execute(
                "SELECT kind, payload_json FROM task_trajectory_events"
                " WHERE run_id = ? AND exchange_sequence IS NULL"
                " AND kind NOT IN ('check_output', 'registered_tool') ORDER BY event_id",
                (run_id,),
            )
            return tuple({"kind": row["kind"], "payload": json.loads(row["payload_json"])} for row in rows)

    def _has_task_trajectory(self, conn: sqlite3.Connection) -> bool:
        # Frozen snapshots from before trajectory recording may lack this table.
        return not self._read_only or conn.execute(
            "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'task_trajectory_events'",
        ).fetchone() is not None

    def record_task_history_exchange(self, run_id: str, exchange: HistoryExchange) -> None:
        with self._connection() as conn:
            conn.execute(
                "INSERT INTO task_history_queries (run_id, sequence, request_json, response_json)"
                " VALUES (?, ?, ?, ?)",
                (run_id, exchange.sequence, ordered_json(exchange.request), ordered_json(exchange.response)),
            )
            if exchange.response.get("type") == "model_pending":
                conn.execute(
                    "INSERT INTO task_trajectory_events (run_id, kind, recorded_at, summary_json, exchange_sequence)"
                    " VALUES (?, 'model', ?, ?, ?)",
                    (run_id, _utc_now(), ordered_json({"sequence": exchange.sequence}), exchange.sequence),
                )

    def task_history_exchanges(self, run_id: str) -> tuple[HistoryExchange, ...]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT sequence, request_json, response_json FROM task_history_queries"
                " WHERE run_id = ? ORDER BY sequence", (run_id,),
            )
            return _read_history_exchanges(rows)

    def record_tool_event(
        self, owner_id: str, frame: dict[str, JsonValue], *, task_run: bool = False,
    ) -> None:
        """Append one event while the worker call or task's execution is active."""
        validate_tool_event(frame)
        encoded = ordered_json(frame)
        with self._connection(timeout=1) as conn:
            if task_run:
                added = conn.execute(
                    "INSERT INTO tool_events (task_run_id, frame_json)"
                    " SELECT run_id, ? FROM task_runs WHERE run_id = ? AND finished_at IS NULL",
                    (encoded, owner_id),
                )
            else:
                added = conn.execute(
                    "INSERT INTO tool_events (worker_call_id, frame_json)"
                    " SELECT call_id, ? FROM worker_calls WHERE call_id = ? AND status = 'running'",
                    (encoded, owner_id),
                )
            if added.rowcount != 1:
                raise ValueError(f"Cannot record a tool event for inactive execution {owner_id}.")

    def tool_events(self, owner_id: str, *, task_run: bool = False) -> tuple[dict[str, JsonValue], ...]:
        """Read the container-reported events in arrival order."""
        owner_column = "task_run_id" if task_run else "worker_call_id"
        with self._connection() as conn:
            rows = conn.execute(
                f"SELECT frame_json FROM tool_events WHERE {owner_column} = ? ORDER BY event_id",
                (owner_id,),
            )
            return tuple(json.loads(row["frame_json"]) for row in rows)

    def list_attempts(
        self,
        *,
        parent_version_id: str | None = None,
        status: AttemptStatus | None = None,
        limit: int = 100,
        finished_only: bool = False,
        experiment_id: str | None = None,
        match_experiment: bool = False,
        _timeout: float = 15,
    ) -> tuple[AttemptRecord, ...]:
        if limit < 1:
            raise ValueError("The attempt limit must be positive.")
        conditions = []
        args = []
        if match_experiment or experiment_id is not None:
            _validate_experiment_id(experiment_id)
            conditions.append("experiment_id IS ?")
            args.append(experiment_id)
        if parent_version_id is not None:
            conditions.append("parent_version_id = ?")
            args.append(parent_version_id)
        if status is not None:
            conditions.append("status = ?")
            args.append(status.value)
        if finished_only:
            conditions.append("finished_at IS NOT NULL")
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        with self._connection(_timeout) as conn:
            rows = conn.execute(
                "SELECT * FROM attempts" + where + " ORDER BY started_at DESC, rowid DESC LIMIT ?",
                (*args, limit),
            )
            return tuple(_record(row) for row in rows)

    # Frozen proposal and worker interactions for replay.

    def record_history_exchange(self, attempt_id: str, exchange: HistoryExchange) -> None:
        with self._connection(timeout=1) as conn:
            added = conn.execute(
                "INSERT INTO history_queries (attempt_id, sequence, request_json, response_json)"
                " SELECT attempt_id, ?, ?, ? FROM attempts"
                " WHERE attempt_id = ? AND status = 'running'",
                (
                    exchange.sequence,
                    json.dumps(exchange.request, ensure_ascii=False, allow_nan=False),
                    json.dumps(exchange.response, ensure_ascii=False, allow_nan=False),
                    attempt_id,
                ),
            )
            if added.rowcount != 1:
                raise ValueError(f"Cannot record a history exchange for attempt {attempt_id}.")

    def history_exchanges(self, attempt_id: str) -> tuple[HistoryExchange, ...]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT sequence, request_json, response_json FROM history_queries"
                " WHERE attempt_id = ? ORDER BY sequence",
                (attempt_id,),
            )
            history = _read_history_exchanges(rows)
            if history:
                return history
            latest = conn.execute(
                "SELECT call_id FROM worker_calls WHERE attempt_id = ? AND phase = 'proposal'"
                " ORDER BY (finished_at IS NOT NULL) DESC, rowid DESC LIMIT 1", (attempt_id,),
            ).fetchone()
        return self.worker_history_exchanges(latest["call_id"]) if latest is not None else ()

    def record_worker_history_exchange(self, call_id: str, exchange: HistoryExchange) -> None:
        with self._connection(timeout=1) as conn:
            added = conn.execute(
                "INSERT INTO worker_history_queries (call_id, sequence, request_json, response_json)"
                " SELECT call_id, ?, ?, ? FROM worker_calls"
                " WHERE call_id = ? AND status = 'running'",
                (exchange.sequence, ordered_json(exchange.request), ordered_json(exchange.response), call_id),
            )
            if added.rowcount != 1:
                raise ValueError(f"Cannot record a history exchange for worker call {call_id}.")

    def worker_history_exchanges(self, call_id: str) -> tuple[HistoryExchange, ...]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT sequence, request_json, response_json FROM worker_history_queries"
                " WHERE call_id = ? ORDER BY sequence",
                (call_id,),
            )
            return _read_history_exchanges(rows)

    def finish_model_exchange(
        self, exchange: HistoryExchange, *, task_run_id: str | None = None,
        worker_call_id: str | None = None, attempt_id: str | None = None,
    ) -> None:
        """Finalize a model reply whose request was saved before inference began."""
        owners = [item for item in (
            ("task_history_queries", "run_id", task_run_id),
            ("worker_history_queries", "call_id", worker_call_id),
            ("history_queries", "attempt_id", attempt_id),
        ) if item[2] is not None]
        if len(owners) != 1:
            raise ValueError("A model request requires exactly one transcript owner.")
        table, column, owner = owners[0]
        with self._connection(timeout=1) as conn:
            updated = conn.execute(
                f"UPDATE {table} SET response_json = ? WHERE {column} = ? AND sequence = ? "
                "AND json_extract(response_json, '$.type') = 'model_pending' "
                "AND json_extract(request_json, '$.method') = 'model_chat'",
                (ordered_json(exchange.response), owner, exchange.sequence),
            )
            if updated.rowcount != 1:
                raise ValueError("A pending model request was not found for this reply.")

    def record_worker_trace(self, call_id: str, source: str, frame: dict[str, JsonValue]) -> None:
        """Append an event with its provenance assigned by the host."""
        if "source" in frame:
            raise ValueError("The trace frame cannot provide its own source.")
        with self._connection(timeout=1) as conn:
            added = conn.execute(
                "INSERT INTO worker_trace (call_id, source, frame_json)"
                " SELECT call_id, ?, ? FROM worker_calls"
                " WHERE call_id = ? AND (status = 'running' OR ? = 'host')",
                (source, ordered_json(frame), call_id, source),
            )
            if added.rowcount != 1:
                raise ValueError(f"Cannot record a {source} trace for worker call {call_id}.")

    def worker_trace(self, call_id: str) -> tuple[dict[str, JsonValue], ...]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT source, frame_json FROM worker_trace WHERE call_id = ? ORDER BY event_id",
                (call_id,),
            )
            return tuple({"source": row["source"], **json.loads(row["frame_json"])} for row in rows)

    def begin_worker_call(
        self,
        *,
        attempt_id: str,
        execution_id: str | None,
        phase: str,
        version_id: str,
        commit: str,
        image_id: str,
        profile: str,
        timeout_seconds: float | None,
        max_output_bytes: int,
        request_json: str,
        call_id: str | None = None,
    ) -> str:
        call_id = uuid4().hex if call_id is None else call_id
        with self._connection() as conn:
            conn.execute(
                'INSERT INTO worker_calls (call_id, attempt_id, execution_id, phase, version_id,'
                ' "commit", image_id, profile, timeout_seconds, max_output_bytes, request_json,'
                " status, started_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', ?)",
                (
                    call_id, attempt_id, execution_id, phase, version_id, commit, image_id,
                    profile, _NO_WORKER_DEADLINE if timeout_seconds is None else timeout_seconds,
                    max_output_bytes, request_json, _utc_now(),
                ),
            )
        return call_id

    def finish_worker_call(
        self, call_id: str, *, response: JsonValue = None, error: Exception | None = None,
        duration_ms: int | None = None,
    ) -> None:
        status = "succeeded" if error is None else "failed"
        with self._connection() as conn:
            updated = conn.execute(
                "UPDATE worker_calls SET status = ?, finished_at = ?, response_json = ?,"
                " error_type = ?, error_message = ?, duration_ms = ? WHERE call_id = ? AND status = 'running'",
                (
                    status, _utc_now(), ordered_json(response) if error is None else None,
                    type(error).__name__ if error is not None else None,
                    str(error) if error is not None else None,
                    duration_ms,
                    call_id,
                ),
            )
            if updated.rowcount != 1:
                raise ValueError(f"Cannot finalize worker call {call_id}.")

    def worker_call(self, call_id: str) -> WorkerCall:
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM worker_calls WHERE call_id = ?", (call_id,)).fetchone()
            if row is None:
                raise KeyError(f"No recorded worker call: {call_id}")
            return _worker_call(row)

    def worker_calls(
        self, attempt_id: str, *, execution_id: str | None = None, _timeout: float = 15,
    ) -> tuple[WorkerCall, ...]:
        query = "SELECT * FROM worker_calls WHERE attempt_id = ?"
        args = (attempt_id,)
        if execution_id is not None:
            query += " AND execution_id = ?"
            args += (execution_id,)
        with self._connection(_timeout) as conn:
            rows = conn.execute(query + " ORDER BY started_at, rowid", args)
            return tuple(_worker_call(row) for row in rows)

    # Effect evaluations and the experiences derived from them.

    def record_effect_observations(
        self,
        attempt_id: str,
        execution_id: str,
        child_version_id: str,
        observations: dict[str, JsonValue],
        *,
        source_execution_id: str | None = None,
        assessor_id: str | None = None,
    ) -> None:
        """Commit the raw observation snapshot before an assessor runs."""
        _require_execution_id(execution_id)
        if assessor_id is not None and (not isinstance(assessor_id, str) or not assessor_id.strip()):
            raise ValueError("An assessor ID must be a non-empty string.")
        raw = ordered_json(observations)
        with self._connection() as conn:
            self._archived_attempt(conn, attempt_id, child_version_id)
            if source_execution_id is not None:
                source = _get_execution(conn, attempt_id, source_execution_id)
                if source["source_execution_id"] is not None:
                    raise ValueError("A reassessment must reference the original observation.")
                if ordered_json(json.loads(source["observations_json"])) != raw:
                    raise ValueError("A reassessment must reuse the original observations.")
            inserted = conn.execute(
                "INSERT INTO effect_executions"
                " (attempt_id, execution_id, child_version_id, recorded_at, observations_json,"
                " report_digest, evaluation_status, source_execution_id, assessor_id)"
                " VALUES (?, ?, ?, ?, ?, '', 'observed', ?, ?)"
                " ON CONFLICT (attempt_id, execution_id) DO NOTHING",
                (attempt_id, execution_id, child_version_id, _utc_now(), raw, source_execution_id, assessor_id),
            )
            if inserted.rowcount == 0:
                existing = _get_execution(conn, attempt_id, execution_id)
                if existing["observations_json"] != raw:
                    raise ValueError("The execution ID already has different raw observations.")
                if (existing["source_execution_id"], existing["assessor_id"]) != (source_execution_id, assessor_id):
                    raise ValueError("The execution ID already has different assessment provenance.")

    def record_assessor_failure(self, attempt_id: str, execution_id: str, error: Exception) -> None:
        """Record an assessor error without changing observations or creating a verdict."""
        with self._connection() as conn:
            updated = conn.execute(
                "UPDATE effect_executions SET evaluation_status = 'assessor_failed',"
                " evaluation_finished_at = ?, evaluation_error_type = ?, evaluation_error_message = ?"
                " WHERE attempt_id = ? AND execution_id = ? AND evaluation_status = 'observed'",
                (_utc_now(), type(error).__name__, str(error), attempt_id, execution_id),
            )
            if updated.rowcount != 1:
                raise ValueError(f"Cannot record an assessor failure for execution {execution_id}.")

    def evaluation_runs(self, attempt_id: str) -> tuple[EvaluationRun, ...]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT execution_id, child_version_id, recorded_at, evaluation_status,"
                " evaluation_finished_at, evaluation_error_type, evaluation_error_message,"
                " source_execution_id, assessor_id"
                " FROM effect_executions WHERE attempt_id = ? ORDER BY recorded_at, rowid",
                (attempt_id,),
            )
            return tuple(
                EvaluationRun(
                    row["execution_id"], row["child_version_id"], row["recorded_at"],
                    EvaluationStatus(row["evaluation_status"]), row["evaluation_finished_at"],
                    row["evaluation_error_type"], row["evaluation_error_message"],
                    row["source_execution_id"], row["assessor_id"],
                )
                for row in rows
            )

    def record_effect_execution(
        self,
        attempt_id: str,
        execution_id: str,
        child_version_id: str,
        assessments: Iterable[EffectAssessment],
        *,
        observations: dict[str, JsonValue] | None = None,
    ) -> tuple[RecordedEffect, ...]:
        """Accept a trusted executor's report and expose its decisive assessments as experiences."""
        _require_execution_id(execution_id)
        results = tuple(assessments)
        if not results or any(not isinstance(result, EffectAssessment) for result in results):
            raise ValueError("An effect execution requires at least one assessment.")
        result_ids = {result.effect_id for result in results}
        if len(result_ids) != len(results):
            raise ValueError("An execution can assess each effect at most once.")
        report = [asdict(result) for result in sorted(results, key=lambda result: result.effect_id)]
        observed_json = _canonical_json({} if observations is None else observations)
        digest = hashlib.sha256(
            _canonical_json({"assessments": report, "observations_json": observed_json}).encode("utf-8")
        ).hexdigest()

        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            attempt = self._archived_attempt(conn, attempt_id, child_version_id)
            expected = {effect.effect_id: effect for effect in attempt.expected_effects}
            if result_ids - expected.keys():
                raise ValueError("The report refers to effects outside the recorded proposal.")
            previous = conn.execute(
                "SELECT observations_json, report_digest, evaluation_status FROM effect_executions"
                " WHERE attempt_id = ? AND execution_id = ?",
                (attempt_id, execution_id),
            ).fetchone()
            finished_at = _utc_now()
            if previous is None:
                conn.execute(
                    "INSERT INTO effect_executions"
                    " (attempt_id, execution_id, child_version_id, recorded_at, observations_json,"
                    " report_digest, evaluation_finished_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (attempt_id, execution_id, child_version_id, finished_at, observed_json, digest, finished_at),
                )
            elif previous["evaluation_status"] == EvaluationStatus.COMPLETED.value:
                if digest != previous["report_digest"]:
                    raise ValueError("The execution ID already has a different report.")
                return _read_effects(conn, attempt_id, execution_id)
            else:
                if previous["evaluation_status"] != EvaluationStatus.OBSERVED.value:
                    raise ValueError("The execution already has an assessor failure.")
                if observed_json != _canonical_json(json.loads(previous["observations_json"])):
                    raise ValueError("A report cannot replace the stored raw observations.")
                conn.execute(
                    "UPDATE effect_executions SET report_digest = ?, evaluation_status = 'completed',"
                    " evaluation_finished_at = ? WHERE attempt_id = ? AND execution_id = ?",
                    (digest, finished_at, attempt_id, execution_id),
                )
            conn.executemany(
                "INSERT INTO effect_assessments"
                " (attempt_id, execution_id, effect_id, scope, expected_effect_json,"
                " verdict, observation, evidence_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    (
                        attempt_id, execution_id, result["effect_id"],
                        expected[result["effect_id"]].scope,
                        _canonical_json(asdict(expected[result["effect_id"]])),
                        result["verdict"], result["observation"], _canonical_json(result["evidence"]),
                    )
                    for result in report
                ),
            )
            return _read_effects(conn, attempt_id, execution_id)

    def effect_assessments(self, attempt_id: str) -> tuple[RecordedEffect, ...]:
        with self._connection() as conn:
            return _read_effects(conn, attempt_id)

    def execution_observations(self, attempt_id: str, execution_id: str, *, _timeout: float = 15) -> JsonValue:
        with self._connection(_timeout) as conn:
            row = _get_execution(conn, attempt_id, execution_id)
            return json.loads(row["observations_json"])

    def get_experience(
        self, attempt_id: str, execution_id: str, effect_id: str, *, _timeout: float = 15,
    ) -> RecordedEffect | None:
        with self._connection(_timeout) as conn:
            row = conn.execute(
                _EFFECT_ROWS + " WHERE r.attempt_id = ? AND r.execution_id = ? AND r.effect_id = ?"
                " AND r.verdict IN ('met', 'not_met')",
                (attempt_id, execution_id, effect_id),
            ).fetchone()
            return _effect_record(row) if row is not None else None

    def list_experiences(
        self,
        *,
        parent_version_id: str | None = None,
        scope: str | None = None,
        kind: str | None = None,
        limit: int = 100,
        offset: int = 0,
        experiment_id: str | None = None,
        match_experiment: bool = False,
        _timeout: float = 15,
    ) -> tuple[RecordedEffect, ...]:
        if limit < 1:
            raise ValueError("The experience limit must be positive.")
        if type(offset) is not int or not 0 <= offset < 2**63:
            raise ValueError("The experience offset must be a non-negative SQLite integer.")
        if kind not in (None, "success", "failure"):
            raise ValueError("Experience kind must be success or failure.")
        conditions = ["r.verdict IN ('met', 'not_met')"]
        args = []
        if match_experiment or experiment_id is not None:
            _validate_experiment_id(experiment_id)
            conditions.append("a.experiment_id IS ?")
            args.append(experiment_id)
        if parent_version_id is not None:
            conditions.append("a.parent_version_id = ?")
            args.append(parent_version_id)
        if scope is not None:
            conditions.append("r.scope = ?")
            args.append(scope)
        if kind is not None:
            conditions.append("r.verdict = ?")
            args.append(EffectVerdict.MET.value if kind == "success" else EffectVerdict.NOT_MET.value)
        with self._connection(_timeout) as conn:
            rows = conn.execute(
                _EFFECT_ROWS + " WHERE " + " AND ".join(conditions)
                + " ORDER BY recorded_at DESC, e.rowid DESC, r.effect_id LIMIT ? OFFSET ?",
                (*args, limit, offset),
            )
            return tuple(_effect_record(row) for row in rows)

    @staticmethod
    def _archived_attempt(
        conn: sqlite3.Connection, attempt_id: str, child_version_id: str,
    ) -> AttemptRecord:
        attempt = AttemptLog._get(conn, attempt_id)
        if attempt.child_version_id is None or attempt.child_version_id != child_version_id:
            raise ValueError("The report must refer to the attempt's archived child version.")
        return attempt

    @staticmethod
    def _get(conn: sqlite3.Connection, attempt_id: str) -> AttemptRecord:
        row = conn.execute("SELECT * FROM attempts WHERE attempt_id = ?", (attempt_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown attempt: {attempt_id}")
        return _record(row)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _record(row: sqlite3.Row) -> AttemptRecord:
    values = dict(row)
    values["status"] = AttemptStatus(values["status"])
    proposal = values.pop("proposal_json")
    return AttemptRecord(proposal=json.loads(proposal) if proposal is not None else None, **values)


def _canonical_json(value: JsonValue) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _execution_values(row: sqlite3.Row) -> dict:
    values = dict(row)
    if values["timeout_seconds"] == _NO_WORKER_DEADLINE:
        values["timeout_seconds"] = None
    return values


def _worker_call(row: sqlite3.Row) -> WorkerCall:
    return WorkerCall(**_execution_values(row))


def _task_run(row: sqlite3.Row) -> TaskRunRecord:
    values = _execution_values(row)
    for key in ("task_id", "contract_key", "case_key", "assessment_verdict"):
        values.pop(key)
    task = TaskRequest(**json.loads(values.pop("task_json")))
    observed = values.pop("observation_json")
    assessment = _task_assessment(values.pop("assessment_json"))
    return TaskRunRecord(
        task=task, observation=TaskObservation(**json.loads(observed)) if observed else None,
        assessment=assessment, **values,
    )


def _task_assessment(encoded: str | None) -> TaskAssessment | None:
    if encoded is None:
        return None
    data = json.loads(encoded)
    data["verdict"] = EffectVerdict(data["verdict"])
    return TaskAssessment(**data)


def _effective_task_run(conn: sqlite3.Connection, original: TaskRunRecord) -> TaskRunRecord:
    row = conn.execute(
        "SELECT * FROM task_reassessments WHERE run_id = ? ORDER BY rowid DESC LIMIT 1", (original.run_id,),
    ).fetchone()
    if row is None:
        return original
    return replace(original, assessment=_task_assessment(row["assessment_json"]),
                   assessor_id=row["assessor_id"], assessor_error=row["assessor_error"])


def _read_history_exchanges(rows: Iterable[sqlite3.Row]) -> tuple[HistoryExchange, ...]:
    return tuple(
        HistoryExchange(row["sequence"], json.loads(row["request_json"]), json.loads(row["response_json"]))
        for row in rows
    )


def _ensure_columns(conn: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
    existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
    if columns.keys() <= existing:
        return
    if not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")
    existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
    for name, definition in columns.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")


def _validate_experiment_id(experiment_id: str | None) -> None:
    if experiment_id is not None and (
        not isinstance(experiment_id, str) or _EXPERIMENT_ID.fullmatch(experiment_id) is None
    ):
        raise ValueError("An experiment ID must be 1–128 letters, digits, dots, underscores, or hyphens and start with a letter or digit.")


def _require_execution_id(execution_id: str) -> None:
    if not isinstance(execution_id, str) or not execution_id.strip():
        raise ValueError("An effect execution requires an execution ID.")


def _get_execution(conn: sqlite3.Connection, attempt_id: str, execution_id: str) -> sqlite3.Row:
    row = conn.execute(
        "SELECT * FROM effect_executions WHERE attempt_id = ? AND execution_id = ?",
        (attempt_id, execution_id),
    ).fetchone()
    if row is None:
        raise KeyError(f"Unknown effect execution: {execution_id}")
    return row


def _read_effects(
    conn: sqlite3.Connection, attempt_id: str, execution_id: str | None = None,
) -> tuple[RecordedEffect, ...]:
    query = _EFFECT_ROWS + " WHERE e.attempt_id = ?"
    args = (attempt_id,)
    if execution_id is not None:
        query += " AND e.execution_id = ?"
        args += (execution_id,)
    rows = conn.execute(query + " ORDER BY recorded_at, e.rowid, r.effect_id", args)
    return tuple(_effect_record(row) for row in rows)


def _effect_record(row: sqlite3.Row) -> RecordedEffect:
    return RecordedEffect(
        attempt_id=row["attempt_id"],
        execution_id=row["execution_id"],
        parent_version_id=row["parent_version_id"],
        child_version_id=row["child_version_id"],
        recorded_at=row["recorded_at"],
        expected_effect=ExpectedEffect(**json.loads(row["expected_effect_json"])),
        assessment=EffectAssessment(
            row["effect_id"], EffectVerdict(row["verdict"]), row["observation"], json.loads(row["evidence_json"]),
        ),
        source_execution_id=row["source_execution_id"],
    )
