"""Run and resume a complete task-driven search step using the existing ledgers."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from uuid import uuid4

from .attempt_log import AttemptLog, AttemptStatus, TaskRunRecord, _validate_experiment_id
from .core import TaskRequest
from .docker_runtime import DockerStrategyRuntime, FatalImproverError, _Assessor, _TaskAssessor
from .effect_evidence import EffectVerdict
from .recovery import _claim_file
from .search import SearchResult, VersionTreeSearch, _read_step


_CaseReward = Callable[[TaskRunRecord], float | None]


def _whole_case_reward(run: TaskRunRecord) -> float | None:
    if run.assessment is None or run.assessor_error is not None:
        return None
    if run.assessment.verdict == EffectVerdict.MET:
        return 1.0
    if run.assessment.verdict == EffectVerdict.NOT_MET:
        return 0.0
    return None


def score_panel(runs: Iterable[TaskRunRecord], case_reward: _CaseReward) -> float | None:
    """Weight tasks equally and abstain if any task has no comparable measurement."""
    scores = []
    for run in runs:
        score = case_reward(run)
        if score is None:
            return None
        scores.append(score)
    return sum(scores) / len(scores) if scores else None


@dataclass(frozen=True, slots=True)
class SearchRoundResult:
    search_result: SearchResult
    attempt_id: str
    status: AttemptStatus
    parent_run_id: str
    verification_run_ids: tuple[str, ...]
    score_run_ids: tuple[str, ...]


class SearchRoundRunner:
    """Resume the sole active round of a search before choosing another parent."""

    def __init__(
        self, search: VersionTreeSearch, runtime: DockerStrategyRuntime, log: AttemptLog, *,
        experiment_id: str, scoring_cases: Iterable[TaskRequest], assess: _TaskAssessor,
        assessor_id: str, assess_effects: _Assessor | None = None,
        development_assessor: tuple[str, _TaskAssessor] | None = None,
        scoring_protocol: tuple[str, _CaseReward] | None = None,
    ) -> None:
        _validate_experiment_id(experiment_id)
        if experiment_id is None:
            raise ValueError("Use a named development experiment.")
        if not isinstance(assessor_id, str) or not assessor_id.strip() or not callable(assess):
            raise ValueError("A round requires a callable task assessor and a stable assessor ID.")
        development_id, development_assess = assessor_id, assess
        if development_assessor is not None:
            development_id, development_assess = development_assessor
            if (not isinstance(development_id, str) or not development_id.strip()
                    or development_id == assessor_id or not callable(development_assess)):
                raise ValueError("A separate development assessor requires a callable and distinct stable ID.")
        if assess_effects is not None and not callable(assess_effects):
            raise TypeError("An effect assessor must be callable.")
        if search._store.directory.resolve() != runtime._store.directory.resolve():
            raise ValueError("The search and runtime must use the same Git archive.")
        cases = tuple(scoring_cases)
        if not cases or len({case.case_key for case in cases}) != len(cases):
            raise ValueError("Supply a nonempty scoring panel without repeated cases.")

        self._search = search
        self._runtime = runtime
        self._log = log
        self._experiment_id = experiment_id
        self._assessor_id = assessor_id
        self._assess = assess
        self._development_assessor_id = development_id
        self._development_assess = development_assess
        self._assess_effects = assess_effects
        self._lock_path = search.path.with_name(f"{search.path.name}.round.lock")
        panel = [asdict(case) for case in cases]
        settings = {
            "log_path": str(log.path.resolve()), "experiment_id": experiment_id, "assessor_id": assessor_id,
            "assess_effects": assess_effects is not None, "scoring_cases": panel,
        }
        if development_assessor is not None:
            settings["development_assessor_id"] = development_id
        self._case_reward = _whole_case_reward
        if scoring_protocol is not None:
            reward_id, case_reward = scoring_protocol
            if not isinstance(reward_id, str) or not reward_id.strip() or not callable(case_reward):
                raise ValueError("A custom reward requires a callable and a stable scoring protocol ID.")
            settings["scoring_protocol"] = reward_id
            self._case_reward = case_reward
        model = runtime._model_config()
        if model is not None:
            settings["model"] = model
        config = _encode(settings)
        with search._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS search_round_config (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    config_json TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS search_rounds (
                    step_id INTEGER PRIMARY KEY REFERENCES search_steps (step_id),
                    plan_json TEXT NOT NULL,
                    outcome_json TEXT,
                    closed INTEGER NOT NULL DEFAULT 0 CHECK (closed IN (0, 1)),
                    CHECK (closed = 0 OR outcome_json IS NOT NULL)
                )
            """)
            conn.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS one_pending_search_round ON search_rounds (closed)
                WHERE closed = 0
            """)
            conn.execute("INSERT OR IGNORE INTO search_round_config VALUES (1, ?)", (config,))
            row = conn.execute("SELECT config_json FROM search_round_config WHERE singleton = 1").fetchone()
            if row["config_json"] != config:
                raise ValueError("Reopen this search with its original attempt log and scoring protocol.")
        self._scoring_cases = tuple(TaskRequest(**case) for case in json.loads(config)["scoring_cases"])

    def run_next(self, development_task: TaskRequest) -> SearchRoundResult:
        """Run one round. A pending round uses its saved development task."""
        with _claim_file(self._lock_path, "Search round coordinator"):
            row = self._pending()
            if row is None:
                plan = {
                    "development_task": asdict(development_task),
                    "development_plan_id": uuid4().hex,
                    "improvement_plan_id": uuid4().hex,
                    "verification_plan_id": uuid4().hex,
                    "scoring_plan_ids": [uuid4().hex for _ in self._scoring_cases],
                }
                with self._search._connection() as conn:
                    conn.execute("BEGIN IMMEDIATE")
                    step = self._search._reserve_step(conn)
                    conn.execute("INSERT INTO search_rounds (step_id, plan_json) VALUES (?, ?)",
                                 (step.step_id, _encode(plan)))
                    row = conn.execute("SELECT * FROM search_rounds WHERE step_id = ?", (step.step_id,)).fetchone()
            return self._run(row)

    def resume_pending(self) -> SearchRoundResult | None:
        """Continue an already journaled round without reserving a new search step."""
        with _claim_file(self._lock_path, "Search round coordinator"):
            row = self._pending()
            return self._run(row) if row is not None else None

    def _pending(self) -> sqlite3.Row | None:
        with self._search._connection() as conn:
            return conn.execute("SELECT * FROM search_rounds WHERE closed = 0").fetchone()

    def _run(self, row: sqlite3.Row) -> SearchRoundResult:
        step_id = row["step_id"]
        if row["outcome_json"] is None:
            outcome = self._execute(step_id, json.loads(row["plan_json"]))
            with self._search._connection() as conn:
                conn.execute("UPDATE search_rounds SET outcome_json = ? WHERE step_id = ?",
                             (_encode(outcome), step_id))
        else:
            outcome = json.loads(row["outcome_json"])

        result = self._search.finish_step(
            step_id, child_version_id=outcome["child_version_id"], reward=outcome["reward"],
            fatal_parent=outcome.get("fatal_parent", False),
        )
        with self._search._connection() as conn:
            conn.execute("UPDATE search_rounds SET closed = 1 WHERE step_id = ?", (step_id,))
        return SearchRoundResult(
            result, outcome["attempt_id"], AttemptStatus(outcome["status"]), outcome["parent_run_id"],
            tuple(outcome["verification_run_ids"]), tuple(outcome["score_run_ids"]),
        )

    def _execute(self, step_id: int, plan: dict) -> dict:
        with self._search._connection() as conn:
            row = self._search._get_step(conn, step_id)
        if row["finished"]:
            raise ValueError("The search step was completed before its round result was saved.")
        step = _read_step(row)
        parent = self._search._store.load(step.parent_version_id)
        parent_run = self._runtime.run_task(
            parent.version, TaskRequest(**plan["development_task"]), self._log,
            assess=self._development_assess, assessor_id=self._development_assessor_id,
            experiment_id=self._experiment_id,
            plan_id=plan["development_plan_id"],
        )
        attempt = self._runtime.improve_task(self._log, parent_run.run_id, plan_id=plan["improvement_plan_id"])
        child_id = attempt.child_version_id
        fatal_parent = (step.parent_version_id != self._search.root_version_id
                        and attempt.status == AttemptStatus.EXECUTION_FAILED
                        and attempt.error_type == FatalImproverError.__name__)
        outcome = {
            "attempt_id": attempt.attempt_id, "status": attempt.status.value, "parent_run_id": parent_run.run_id,
            "child_version_id": child_id, "verification_run_ids": [], "score_run_ids": [], "reward": None,
            "fatal_parent": fatal_parent,
        }
        if child_id is None or any(result.child_version_id == child_id for result in self._search.history()):
            return outcome

        verification = self._runtime.verify_task_candidate(
            self._log, attempt.attempt_id, self._development_assess, assessor_id=self._development_assessor_id,
            assess_effects=self._assess_effects, plan_id=plan["verification_plan_id"],
        )
        child = self._search._store.load(child_id)
        runs = [
            self._runtime.run_task(
                child.version, case, self._log, assess=self._assess, assessor_id=self._assessor_id,
                experiment_id=f"score-{plan_id}", plan_id=plan_id,
            )
            for case, plan_id in zip(self._scoring_cases, plan["scoring_plan_ids"], strict=True)
        ]
        outcome["reward"] = score_panel(runs, self._case_reward)
        outcome["verification_run_ids"] = [run.run_id for run in verification]
        outcome["score_run_ids"] = [run.run_id for run in runs]
        return outcome


def _encode(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
