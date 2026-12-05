"""Persist the plan and completed stages of a manually resumable execution."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from .attempt_log import AttemptLog
from .core import JsonValue
from .replay import ordered_json

_ID = re.compile(r"[0-9a-f]{32}")


class RecoveryBusyError(RuntimeError):
    """A process on this host already owns the recovery plan."""


@dataclass(frozen=True, slots=True)
class RecoveryPlan:
    plan_id: str
    kind: str
    config: dict[str, JsonValue]
    completed: bool


@dataclass(frozen=True, slots=True)
class RecoveryStage:
    stage_id: str
    step: str
    status: str
    result: dict[str, JsonValue] | None
    error: str | None = None


class RecoveryStore:
    """Store recovery metadata in the ledger and preserve each plan's history view."""

    def __init__(self, log: AttemptLog) -> None:
        self._log = log
        self._directory = log.path.with_name(f"{log.path.name}.recovery")
        with log._connection() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS recovery_plans (
                    plan_id TEXT NOT NULL PRIMARY KEY,
                    kind TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    snapshot_digest TEXT NOT NULL,
                    completed INTEGER NOT NULL DEFAULT 0 CHECK (completed IN (0, 1))
                );
                CREATE TABLE IF NOT EXISTS recovery_stages (
                    stage_id TEXT NOT NULL PRIMARY KEY,
                    plan_id TEXT NOT NULL REFERENCES recovery_plans (plan_id),
                    step TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'interrupted')),
                    result_json TEXT,
                    error TEXT,
                    CHECK ((status = 'completed') = (result_json IS NOT NULL)),
                    CHECK ((status = 'interrupted') = (error IS NOT NULL))
                );
                CREATE INDEX IF NOT EXISTS recovery_stage_plan ON recovery_stages (plan_id);
                CREATE UNIQUE INDEX IF NOT EXISTS recovery_stage_active
                    ON recovery_stages (plan_id, step) WHERE status != 'interrupted';
            """)

    def create(
        self, kind: str, config: dict[str, JsonValue], *,
        snapshot: AttemptLog | None = None, plan_id: str | None = None,
    ) -> RecoveryPlan:
        """Save the history snapshot before publishing a resumable plan."""
        _require_text(kind, "Recovery kind")
        config_json = _object_json(config, "Recovery configuration")
        plan_id = uuid4().hex if plan_id is None else _validate_id(plan_id)
        with self._lock(plan_id):
            try:
                existing = self._plan_row(plan_id)
            except KeyError:
                existing = None
            if existing is not None:
                if existing["kind"] != kind or existing["config_json"] != config_json:
                    raise ValueError("This recovery plan ID already identifies a different plan.")
                self._check_snapshot(plan_id, existing["snapshot_digest"])
                return _plan(existing)

            temporary = self._directory / f"{plan_id}.{uuid4().hex}.tmp"
            try:
                source = self._log if snapshot is None else snapshot
                source.snapshot(temporary)
                snapshot_digest = _file_digest(temporary)
                temporary.replace(self._snapshot_path(plan_id))
                with self._log._connection() as conn:
                    conn.execute(
                        "INSERT INTO recovery_plans (plan_id, kind, config_json, snapshot_digest) VALUES (?, ?, ?, ?)",
                        (plan_id, kind, config_json, snapshot_digest),
                    )
            finally:
                temporary.unlink(missing_ok=True)
        return self.get(plan_id)

    def get(self, plan_id: str) -> RecoveryPlan:
        return _plan(self._plan_row(_validate_id(plan_id)))

    def list_pending(self) -> tuple[RecoveryPlan, ...]:
        with self._log._connection() as conn:
            rows = conn.execute("SELECT * FROM recovery_plans WHERE completed = 0 ORDER BY rowid")
            return tuple(_plan(row) for row in rows)

    def history(self, plan_id: str) -> AttemptLog:
        """Open the immutable history view used when this plan was prepared."""
        row = self._plan_row(_validate_id(plan_id))
        path = self._check_snapshot(plan_id, row["snapshot_digest"])
        return AttemptLog(path, _read_only=True)

    @contextmanager
    def claim(self, plan_id: str) -> Iterator[RecoveryPlan]:
        """Claim a plan on this host until the context or process exits."""
        with self._lock(_validate_id(plan_id)):
            yield self.get(plan_id)

    def stages(self, plan_id: str, step: str | None = None) -> tuple[RecoveryStage, ...]:
        self.get(plan_id)
        query = "SELECT * FROM recovery_stages WHERE plan_id = ?"
        parameters = (plan_id,)
        if step is not None:
            _require_text(step, "Recovery step")
            query += " AND step = ?"
            parameters += (step,)
        with self._log._connection() as conn:
            rows = conn.execute(query + " ORDER BY rowid", parameters)
            return tuple(_stage(row) for row in rows)

    def start(self, plan_id: str, step: str) -> RecoveryStage:
        _validate_id(plan_id)
        _require_text(step, "Recovery step")
        stage_id = uuid4().hex
        with self._log._connection() as conn:
            inserted = conn.execute("""
                INSERT INTO recovery_stages (stage_id, plan_id, step, status)
                SELECT ?, plan_id, ?, 'running' FROM recovery_plans
                WHERE plan_id = ? AND completed = 0 AND NOT EXISTS (
                    SELECT 1 FROM recovery_stages WHERE plan_id = ? AND step = ? AND status != 'interrupted'
                )
            """, (stage_id, step, plan_id, plan_id, step))
            if inserted.rowcount != 1:
                raise ValueError(f"Cannot start recovery step {step!r} in plan {plan_id}.")
        return RecoveryStage(stage_id, step, "running", None)

    def complete(self, plan_id: str, stage_id: str, result: dict[str, JsonValue]) -> RecoveryStage:
        return self._end_stage(
            plan_id, stage_id, "completed", _object_json(result, "Recovery stage result"), None,
        )

    def interrupt(self, plan_id: str, stage_id: str, error: str) -> RecoveryStage:
        _require_text(error, "Interruption reason")
        return self._end_stage(plan_id, stage_id, "interrupted", None, error)

    def finish(self, plan_id: str) -> RecoveryPlan:
        _validate_id(plan_id)
        with self._log._connection() as conn:
            updated = conn.execute("""
                UPDATE recovery_plans SET completed = 1 WHERE plan_id = ? AND NOT EXISTS (
                    SELECT 1 FROM recovery_stages WHERE plan_id = ? AND status = 'running'
                )
            """, (plan_id, plan_id))
            if updated.rowcount != 1:
                raise ValueError(f"Recovery plan {plan_id} is unknown or still has work running.")
        return self.get(plan_id)

    def _plan_row(self, plan_id: str) -> sqlite3.Row:
        with self._log._connection() as conn:
            row = conn.execute("SELECT * FROM recovery_plans WHERE plan_id = ?", (plan_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown recovery plan: {plan_id}")
        return row

    def _end_stage(
        self, plan_id: str, stage_id: str, status: str, result_json: str | None, error: str | None,
    ) -> RecoveryStage:
        _validate_id(plan_id)
        _validate_id(stage_id)
        with self._log._connection() as conn:
            conn.execute("""
                UPDATE recovery_stages SET status = ?, result_json = ?, error = ?
                WHERE plan_id = ? AND stage_id = ? AND status = 'running'
            """, (status, result_json, error, plan_id, stage_id))
            row = conn.execute(
                "SELECT * FROM recovery_stages WHERE plan_id = ? AND stage_id = ?", (plan_id, stage_id),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown recovery stage: {stage_id}")
            if (row["status"], row["result_json"], row["error"]) != (status, result_json, error):
                raise ValueError(f"Recovery stage {stage_id} already has a different result.")
            return _stage(row)

    def _snapshot_path(self, plan_id: str) -> Path:
        return self._directory / f"{plan_id}.sqlite3"

    def _check_snapshot(self, plan_id: str, digest: str) -> Path:
        path = self._snapshot_path(plan_id)
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(f"Frozen history for recovery plan {plan_id} is unavailable.")
        if _file_digest(path) != digest:
            raise ValueError(f"Frozen history for recovery plan {plan_id} changed after creation.")
        return path

    @contextmanager
    def _lock(self, plan_id: str) -> Iterator[None]:
        self._directory.mkdir(mode=0o700, exist_ok=True)
        with _claim_file(self._directory / f"{plan_id}.lock", f"Recovery plan {plan_id}"):
            yield


@contextmanager
def _claim_file(path: Path, label: str) -> Iterator[None]:
    with path.open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise RecoveryBusyError(f"{label} is in use.") from exc
            raise
        yield  # Closing the file releases the process's claim.


def _plan(row: sqlite3.Row) -> RecoveryPlan:
    return RecoveryPlan(row["plan_id"], row["kind"], json.loads(row["config_json"]), bool(row["completed"]))


def _stage(row: sqlite3.Row) -> RecoveryStage:
    result = None if row["result_json"] is None else json.loads(row["result_json"])
    return RecoveryStage(row["stage_id"], row["step"], row["status"], result, row["error"])


def _file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _validate_id(value: str) -> str:
    if not isinstance(value, str) or _ID.fullmatch(value) is None:
        raise ValueError("Recovery IDs use 32 lowercase hexadecimal characters.")
    return value


def _require_text(value: str, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be nonempty text.")


def _object_json(value: dict[str, JsonValue], label: str) -> str:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object.")
    return ordered_json(value)
