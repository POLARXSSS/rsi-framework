"""Run one formal Polyglot search lineage and freeze the online checkpoints."""

from __future__ import annotations

import json
import signal
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict
from functools import lru_cache, partial
from pathlib import Path
from threading import current_thread, main_thread
from time import monotonic, time
from uuid import NAMESPACE_URL, uuid4, uuid5

from .attempt_log import AttemptLog, TaskRunRecord
from .core import ExpectedEffect
from .docker_runtime import DockerStrategyRuntime, _TaskAssessor
from .effect_evidence import EffectAssessment, EffectVerdict, TaskObservation
from .git_store import ArchivedVersion, GitVersionStore
from .polyglot import (
    POLYGLOT_ASSESSOR_ID, POLYGLOT_DEVELOPMENT_ASSESSOR_ID, PolyglotDataset, PolyglotPythonAssessor,
)
from .polyglot_pilot import _framework_environment
from .polyglot_strategies import polyglot_strategies
from .recovery import RecoveryStore, _claim_file
from .search import SearchPolicy, VersionTreeSearch
from .search_round import SearchRoundRunner, _whole_case_reward, score_panel
from .starter_tools import starter_tools
from .vllm_client import VLLMClient


_DEVELOPMENT_EXPERIMENT = "poly-formal-dev"
WHOLE_CASE = "whole_case"
TEST_PASS_FRACTION = "test_pass_fraction"
_POLYGLOT_PASS_EFFECT = ExpectedEffect(
    "original-case-pass", "task", "original Polyglot development case",
    "The original development case passes the pinned Polyglot tests.",
)


def run_search(
    directory: Path, dataset: PolyglotDataset, model: VLLMClient, *, image: str,
    development_schedule: tuple[str, ...], scoring: tuple[str, ...], max_rounds: int = 20,
    checkpoints: tuple[int, ...] = (0, 5, 10, 15, 20), worker_timeout: int | None = 600,
    max_model_calls: int | None = 4, search_budget_seconds: int = 86400,
    runtime_factory: Callable[..., DockerStrategyRuntime] | None = None,
    assessor: PolyglotPythonAssessor | None = None,
    score_mode: str = WHOLE_CASE, scoring_test_totals: Mapping[str, int] | None = None,
) -> dict:
    """Continue one lineage until its proposal or single-GPU time budget expires."""
    if type(max_rounds) is not int or max_rounds < 1 or len(development_schedule) != max_rounds:
        raise ValueError("Supply exactly one development case per requested search round.")
    if not scoring or not all(case.startswith("python__") for case in (*development_schedule, *scoring)):
        raise ValueError("Formal searches require Python cases and a nonempty online scoring panel.")
    if (not checkpoints or checkpoints[0] != 0 or checkpoints[-1] > max_rounds
            or any(type(point) is not int for point in checkpoints)
            or tuple(sorted(set(checkpoints))) != checkpoints):
        raise ValueError("Checkpoints must be increasing integers from round 0 through the round budget.")
    if type(search_budget_seconds) is not int or search_budget_seconds < 1:
        raise ValueError("Set a positive search time budget in seconds.")
    scoring_config = _scoring_configuration(scoring, score_mode, scoring_test_totals)

    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    policy = SearchPolicy()
    splits = dataset.manifest(development=tuple(dict.fromkeys(development_schedule)), scoring=scoring, holdout=())
    config = {
        "dataset_revision": splits["revision"],
        "dataset_sha256": splits["archive_sha256"],
        "development_schedule": list(development_schedule),
        "scoring": list(scoring),
        "max_rounds": max_rounds,
        "checkpoint_rounds": list(checkpoints),
        "search_budget_seconds": search_budget_seconds,
        "worker_image": image,
        "worker_timeout": worker_timeout,
        "max_model_calls": max_model_calls,
        "model": model.config(),
        "assessor_id": POLYGLOT_ASSESSOR_ID,
        "search_policy": asdict(policy),
        **scoring_config,
    }
    judge = assessor if assessor is not None else PolyglotPythonAssessor(dataset)
    with _claim_file(directory / "formal-search.lock", "Formal search"):
        config_path = directory / "search-config.json"
        assess_development = getattr(judge, "assess_development", None)
        development_assessor = None
        # A previously frozen lineage keeps the assessment mode it started with.
        if callable(assess_development) and (
            not config_path.exists() or "development_assessor_id" in _read_json(config_path)
        ):
            development_assessor = (POLYGLOT_DEVELOPMENT_ASSESSOR_ID, assess_development)
            config["development_assessor_id"] = POLYGLOT_DEVELOPMENT_ASSESSOR_ID
        _freeze_config(config_path, config)
        frozen = directory / "checkpoints.json"
        if frozen.exists():
            return _read_json(frozen)
        repo_path = directory / "versions.git"
        store = GitVersionStore(repo_path) if repo_path.exists() else GitVersionStore.initialize(repo_path)
        root_file = directory / "root.json"
        if root_file.exists():
            root_meta = _read_json(root_file)
            root = store.load(root_meta["root_version_id"])
            if root.commit != root_meta["root_commit"]:
                raise ValueError("The original root commit has changed.")
        else:
            # The formal protocol and holdout coordinator belong to the external experiment.
            environment = {name: source for name, source in _framework_environment().items()
                           if not name.startswith("rsi_framework/polyglot_formal")}
            strategies = polyglot_strategies(improve_calls=max_model_calls)
            root = store.create_root(*strategies, tools=starter_tools(), environment=environment)
            _write_json(root_file, {"root_version_id": root.version.version_id, "root_commit": root.commit})
        return _run_search(
            directory, dataset, model, config, policy, store, root,
            runtime_factory or DockerStrategyRuntime, judge, development_assessor,
        )


def _run_search(
    directory: Path, dataset: PolyglotDataset, model: VLLMClient, config: dict,
    policy: SearchPolicy, store: GitVersionStore, root: ArchivedVersion,
    runtime_factory: Callable[..., DockerStrategyRuntime], assessor: _TaskAssessor,
    development_assessor: tuple[str, _TaskAssessor] | None,
) -> dict:
    log = AttemptLog(directory / "attempts.sqlite3")
    runtime = runtime_factory(
        store, image=config["worker_image"], model=model, timeout_seconds=config["worker_timeout"],
        max_model_calls=config["max_model_calls"],
    )
    path = directory / "search.sqlite3"
    search = VersionTreeSearch(store, path) if path.exists() else None
    versions = lru_cache(maxsize=None)(store.load)
    baseline: list[TaskRunRecord] = []
    root_score = search.stats(root.version.version_id).reward if search is not None else None
    schedule = config["development_schedule"]
    scoring = config["scoring"]
    scoring_protocol = None
    case_reward = _whole_case_reward
    if config.get("score_mode") == TEST_PASS_FRACTION:
        totals = config["scoring_test_totals"]
        case_reward = partial(_test_pass_fraction, totals)
        scoring_protocol = (json.dumps([TEST_PASS_FRACTION, totals], sort_keys=True), case_reward)
    clock = _SearchClock(directory / "search-clock.json", config["search_budget_seconds"])
    stop_reason = "max_rounds"

    def save_progress(phase: str) -> list[dict]:
        rounds = _settled_rounds(search, log, root, root_score, versions) if search is not None else []
        _write_json(directory / "rounds.json", {"rounds": rounds})
        _write_json(directory / "progress.json", {
            "phase": phase,
            "rounds_completed": len(rounds),
            "rounds_planned": len(schedule),
            "depth": max((row["child_depth"] or 0 for row in rounds), default=0),
            "search_seconds": round(clock.elapsed, 3),
        })
        return rounds

    try:
        with clock.running():
            if search is None:
                save_progress("root_scoring")
            for case in scoring:
                if clock.elapsed >= clock.limit:
                    raise _SearchBudgetExpired
                plan_id = uuid5(NAMESPACE_URL, "rsi/formal/root/" + case).hex
                run = runtime.run_task(
                    root.version, dataset.task(case), log, assess=assessor, assessor_id=POLYGLOT_ASSESSOR_ID,
                    experiment_id=f"formal-root-score-{plan_id}", plan_id=plan_id,
                )
                baseline.append(run)
                _write_json(directory / "root-scoring.json", {"cases": [_task_summary(item) for item in baseline]})
            root_score = score_panel(baseline, case_reward)
            if search is None:
                search = VersionTreeSearch.create(store, path, root.version.version_id, policy=policy, root_reward=root_score)
            elif search.root_version_id != root.version.version_id or search.stats(root.version.version_id).reward != root_score:
                raise ValueError("The root or its online scoring results changed during recovery.")
            runner = SearchRoundRunner(
                search, runtime, log, experiment_id=_DEVELOPMENT_EXPERIMENT,
                scoring_cases=(dataset.task(case) for case in scoring), assess=assessor,
                assessor_id=POLYGLOT_ASSESSOR_ID, assess_effects=_effect_assessor(search, log),
                development_assessor=development_assessor, scoring_protocol=scoring_protocol,
            )
            rounds = save_progress("search")
            for index in range(len(rounds), len(schedule)):
                if clock.elapsed >= clock.limit:
                    raise _SearchBudgetExpired
                runner.run_next(dataset.task(schedule[index]))
                save_progress("search")
    except _SearchBudgetExpired:
        stop_reason = "search_budget"
    rounds = save_progress("frozen")
    completed = len(rounds)
    checkpoint_rows = _freeze_checkpoints(root, root_score, rounds, tuple(config["checkpoint_rounds"]), versions)
    terminal = None
    if checkpoint_rows[-1]["round"] < completed:
        terminal = _freeze_checkpoints(root, root_score, rounds, (completed,), versions)[0]
    final = {
        "root_version_id": root.version.version_id,
        "root_commit": root.commit,
        "stop_reason": stop_reason,
        "rounds_completed": completed,
        "rounds_planned": len(schedule),
        "search_seconds": round(clock.elapsed, 3),
        "checkpoints": checkpoint_rows,
        "terminal_checkpoint": terminal,
        "pending_round": _pending_step(search),
    }
    _write_json(directory / "checkpoints.json", final)
    return final


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: dict) -> None:
    draft = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        draft.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        draft.replace(path)
    finally:
        draft.unlink(missing_ok=True)


def _freeze_config(path: Path, config: dict) -> None:
    if not path.exists():
        _write_json(path, config)
    elif _read_json(path) != config:
        raise ValueError("Reopen a formal lineage with its original experimental configuration.")


def _scoring_configuration(
    scoring: tuple[str, ...], mode: str, totals: Mapping[str, int] | None,
) -> dict:
    if mode == WHOLE_CASE and totals is None:
        # Earlier lineages omitted these fields and used whole-case scoring.
        return {}
    if mode != TEST_PASS_FRACTION:
        raise ValueError("Use whole_case without totals or test_pass_fraction with fixed test totals.")
    if (not isinstance(totals, Mapping) or set(totals) != set(scoring)
            or any(type(count) is not int or count < 1 for count in totals.values())):
        raise ValueError("Supply one positive official test total for each online scoring case.")
    return {"score_mode": mode, "scoring_test_totals": dict(totals)}


def _test_pass_fraction(totals: Mapping[str, int], run: TaskRunRecord) -> float | None:
    assessment = run.assessment
    if (assessment is None or run.assessor_error is not None
            or assessment.verdict not in (EffectVerdict.MET, EffectVerdict.NOT_MET)):
        return None
    evidence = assessment.evidence if isinstance(assessment.evidence, dict) else {}
    status = evidence.get("status")
    code = evidence.get("exit_code")
    if assessment.verdict == EffectVerdict.NOT_MET and (status == "invalid" or (status == "timeout" and code == 124)):
        return 0.0
    if ((status, code) not in (("pass", 0), ("fail", 1), ("fail", 2))
            or (evidence.get("stdout_truncated") and evidence.get("test_summary_complete") is not True)):
        return None
    counts = evidence.get("test_counts")
    if (not isinstance(counts, dict) or not counts
            or any(type(count) is not int or count < 0 for count in counts.values())):
        return None
    total = totals[run.task.task_input["instance_id"]]
    completed = sum(counts.get(kind, 0) for kind in ("passed", "failed", "skipped", "xfailed", "xpassed"))
    errors = counts.get("error", 0)
    if completed > total or (code != 2 and completed + errors < total) or (code == 2 and not errors):
        return None
    return counts.get("passed", 0) / total


def _pending_step(search: VersionTreeSearch | None) -> int | None:
    if search is None:
        return None
    with search._connection() as conn:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'search_rounds'").fetchone() is None:
            return None
        row = conn.execute("SELECT step_id FROM search_rounds WHERE closed = 0").fetchone()
    return row["step_id"] if row is not None else None


def _task_summary(run: TaskRunRecord) -> dict:
    assessment = run.assessment
    evidence = assessment.evidence if assessment is not None else None
    evidence = evidence if isinstance(evidence, dict) else {}
    observation = run.observation
    return {
        "run_id": run.run_id,
        "case_id": run.task.task_input["instance_id"],
        "version_id": run.version_id,
        "commit": run.commit,
        "verdict": assessment.verdict.value if assessment is not None and run.assessor_error is None else None,
        "assessment_status": evidence.get("status") or (observation.failure_kind if observation else None),
        "judge_image": evidence.get("image_digest"),
        "test_counts": evidence.get("test_counts"),
        "test_exit_code": evidence.get("exit_code"),
        "judge_stdout_truncated": evidence.get("stdout_truncated"),
        "duration_ms": observation.duration_ms if observation else None,
        "assessor_error": run.assessor_error,
        "worker_error": observation.error if observation else None,
    }


def _settled_rounds(
    search: VersionTreeSearch, log: AttemptLog, root: ArchivedVersion, root_score: float | None,
    versions: Callable[[str], ArchivedVersion],
) -> list[dict]:
    with search._connection() as conn:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'search_rounds'").fetchone() is None:
            return []
        outcomes = {
            row["step_id"]: json.loads(row["outcome_json"])
            for row in conn.execute("SELECT step_id, outcome_json FROM search_rounds WHERE closed = 1")
        }
    scores = {root.version.version_id: root_score}
    rounds = []
    for item in search.history():
        step = item.step
        if step.step_id not in outcomes:
            continue
        outcome = outcomes[step.step_id]
        attempt = log.get(outcome["attempt_id"])
        parent = versions(step.parent_version_id)
        child = versions(item.child_version_id) if item.child_version_id is not None else None
        score = scores[step.parent_version_id]
        rounds.append({
            "round": step.step_id,
            "phase": step.phase.value,
            "path": list(step.path),
            "parent_version_id": step.parent_version_id,
            "parent_commit": parent.commit,
            "parent_score": score,
            "attempt_id": attempt.attempt_id,
            "attempt_status": attempt.status.value,
            "attempt_duration_ms": attempt.duration_ms,
            "attempt_error_type": attempt.error_type,
            "attempt_error": attempt.error_message,
            "fatal_parent": item.fatal_parent,
            "decision": (attempt.proposal or {}).get("decision"),
            "child_version_id": item.child_version_id,
            "child_commit": child.commit if child is not None else None,
            "child_depth": len(step.path) if child is not None else None,
            "duplicate_version_id": item.duplicate_version_id,
            "child_score": item.reward,
            "parent_child_delta": item.reward - score if item.reward is not None and score is not None else None,
            "host_changed_from_parent": (
                child.version.environment_revision != parent.version.environment_revision if child is not None else None
            ),
            "host_changed_from_root": (
                child.version.environment_revision != root.version.environment_revision if child is not None else None
            ),
            "developer_case": _task_summary(log.task_run_with_assessment(outcome["parent_run_id"])),
            "verification": [_task_summary(log.task_run_with_assessment(run_id))
                             for run_id in outcome["verification_run_ids"]],
            "online_scoring": [_task_summary(log.task_run_with_assessment(run_id))
                               for run_id in outcome["score_run_ids"]],
        })
        if child is not None:
            scores[child.version.version_id] = item.reward
    return rounds


def _freeze_checkpoints(
    root: ArchivedVersion, root_score: float | None, rounds: list[dict], checkpoints: tuple[int, ...],
    versions: Callable[[str], ArchivedVersion],
) -> list[dict]:
    scores = {root.version.version_id: root_score}
    wanted = set(checkpoints)
    frozen = []

    def record(round_number: int) -> None:
        if round_number in wanted:
            best = max(scores, key=lambda version_id: scores[version_id] if scores[version_id] is not None else -1.0)
            frozen.append({"round": round_number, "version_id": best,
                           "commit": versions(best).commit, "search_score": scores[best]})

    record(0)
    for row in rounds:
        if row.get("fatal_parent"):
            scores.pop(row["parent_version_id"], None)
        if row["child_score"] is not None:
            scores[row["child_version_id"]] = row["child_score"]
        record(row["round"])
    return frozen


def _effect_assessor(search: VersionTreeSearch, log: AttemptLog):
    """Assess the starter's declared effect against the exact persisted development case."""
    def assess(effects: tuple[ExpectedEffect, ...], child: TaskObservation,
               parent: TaskObservation | None) -> list[EffectAssessment]:
        with search._connection() as conn:
            row = conn.execute("SELECT plan_json FROM search_rounds WHERE closed = 0").fetchone()
        plan = json.loads(row["plan_json"])
        attempt = log.get(plan["improvement_plan_id"])
        (case,) = [stage for stage in RecoveryStore(log).stages(plan["verification_plan_id"], "case:0:run")
                   if stage.status == "completed"]
        candidate_run = log.task_run_with_assessment(case.result["run_id"])
        parent_run = log.task_run_with_assessment(attempt.task_run_id)
        if candidate_run.observation != child or parent_run.observation != parent:
            raise ValueError("The persisted development runs do not match the observed candidate and parent.")
        before = _task_summary(parent_run)
        after = _task_summary(candidate_run)
        return [
            EffectAssessment(
                effect.effect_id,
                EffectVerdict(after["verdict"]) if effect == _POLYGLOT_PASS_EFFECT and after["verdict"] is not None
                else EffectVerdict.INCONCLUSIVE,
                "Checked the declared effect using the pinned development-case evaluation."
                if effect == _POLYGLOT_PASS_EFFECT else "No fixed evaluator was defined for this effect.",
                {"parent": before, "child": after},
            )
            for effect in effects
        ]
    return assess


class _SearchBudgetExpired(BaseException):
    """Stop model work and preserve the last settled checkpoint."""


class _SearchClock:
    """Persist single-GPU active wall time across ordinary process restarts."""

    def __init__(self, path: Path, limit: int) -> None:
        self.path = path
        self.limit = limit
        self._spent = 0.0
        self._started = None
        if path.exists():
            state = _read_json(path)
            self._spent = state["seconds"]
            if state["active_since"] is not None:
                # Conservatively charge time since the last durable start after an unclean exit.
                self._spent += max(0.0, time() - state["active_since"])

    @property
    def elapsed(self) -> float:
        return self._spent + (monotonic() - self._started if self._started is not None else 0.0)

    @contextmanager
    def running(self) -> Iterator[None]:
        remaining = self.limit - self.elapsed
        if remaining <= 0:
            raise _SearchBudgetExpired
        alarm = hasattr(signal, "setitimer") and current_thread() is main_thread()
        previous = None
        if alarm:
            previous = signal.signal(signal.SIGALRM, self._expire)
        _write_json(self.path, {"seconds": self._spent, "active_since": time()})
        if alarm:
            signal.setitimer(signal.ITIMER_REAL, remaining)
        self._started = monotonic()
        try:
            yield
        finally:
            if alarm:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, previous)
            self._spent = self.elapsed
            self._started = None
            _write_json(self.path, {"seconds": self._spent, "active_since": None})

    @staticmethod
    def _expire(_signum, _frame) -> None:
        raise _SearchBudgetExpired
