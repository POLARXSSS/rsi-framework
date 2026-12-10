"""Versioned development-panel search and two-stage Polyglot evaluation."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import wait
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from threading import Condition
from time import monotonic

from .attempt_log import AttemptLog, AttemptStatus
from .docker_runtime import DockerStrategyRuntime, FatalImproverError
from .effect_evidence import TaskFailureKind
from .git_store import GitVersionStore
from .polyglot import POLYGLOT_ASSESSOR_ID, POLYGLOT_DEVELOPMENT_ASSESSOR_ID
from .polyglot_formal_evaluation import _case_result
from .polyglot_formal_search import _freeze_config, _read_json, _test_pass_fraction, _write_json
from .polyglot_panel_execution import PolyglotPanelExecutor
from .polyglot_pilot import _framework_environment
from .polyglot_strategies import polyglot_strategies
from .recovery import _claim_file
from .search import SearchPolicy, VersionTreeSearch
from .search_round import _whole_case_reward
from .starter_tools import starter_tools


PANEL_PROTOCOL = "development-panel-v1"
_PROPOSAL_SCOPE = "formal-panel-proposals"
_RETRY_COUNT = 1


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _key(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:32]


def _require_manifest(path: Path, parsed: dict) -> dict:
    _freeze_config(path, parsed)
    return _read_json(path)


def panel_totals(splits: dict, totals: dict) -> dict[str, int]:
    """Require the frozen official denominator of every development and evaluation case."""
    if not isinstance(totals, dict):
        raise ValueError("Supply the fixed official test counts for all three panels.")
    cases = []
    for split, size in (("development", 10), ("scoring", 8), ("holdout", 16)):
        members = splits.get(split, ())
        if len(members) != size or any(not isinstance(case, str) or not case.startswith("python__")
                                      for case in members):
            raise ValueError(f"The {split} panel must contain {size} Python cases.")
        cases.extend(members)
    if len(set(cases)) != len(cases) or set(cases) != set(totals):
        raise ValueError("Panels must be disjoint and counts must cover exactly their cases.")
    if any(type(value) is not int or value < 1 for value in totals.values()):
        raise ValueError("Each official denominator must be a positive integer.")
    return {case: totals[case] for case in cases}


class _ArchiveOrder:
    """Let independent proposals run concurrently while committing their edits in step order."""

    def __init__(self, step_ids):
        self._pending = set(step_ids)
        self._condition = Condition()
        self._failure = None

    @contextmanager
    def proposal(self, step_id: int):
        def before_archive():
            with self._condition:
                self._condition.wait_for(lambda: self._failure is not None or step_id == min(self._pending))
                if self._failure is not None:
                    raise RuntimeError("An earlier proposal did not finish; the batch can be resumed.") from self._failure

        try:
            yield before_archive
        except BaseException as error:
            with self._condition:
                self._failure = self._failure or error
            raise
        finally:
            with self._condition:
                self._pending.remove(step_id)
                self._condition.notify_all()


class _Panels:
    """Evaluate immutable version/case pairs and save one comparable result for each pair."""

    def __init__(self, directory, store, dataset, assessor, executor, totals):
        self.directory = directory
        self.store = store
        self.dataset = dataset
        self.assessor = assessor
        self.executor = executor
        self.totals = totals

    def evaluate(self, phase: str, versions, cases: tuple[str, ...]) -> dict:
        phase_dir = self.directory / "panels" / phase
        phase_dir.mkdir(parents=True, exist_ok=True)
        ledger_path = self.directory / ("attempts.sqlite3" if phase == "dev" else f"{phase}.sqlite3")
        log = AttemptLog(ledger_path)
        plans = {}
        results = {}
        jobs = []
        tasks = {case: self.dataset.task(case) for case in cases}
        assessor, assessor_id = (
            (self.assessor.assess_development, POLYGLOT_DEVELOPMENT_ASSESSOR_ID)
            if phase == "dev" else (self.assessor, POLYGLOT_ASSESSOR_ID)
        )
        assess = self.executor.limit_assessor(assessor)
        for version_id in dict.fromkeys(versions):
            archived = self.store.load(version_id)
            cache = phase_dir / f"{version_id}.json"
            keys = [_key(PANEL_PROTOCOL, phase, version_id, archived.commit, case) for case in cases]
            route_offset = int(version_id[:8], 16)
            routes = self.executor.routes_for(keys, offset=route_offset)
            manifest = {
                "phase": phase, "version_id": version_id, "commit": archived.commit,
                "cases": list(cases), "official_test_totals": {case: self.totals[case] for case in cases},
                "routes": routes, "case_plan_ids": dict(zip(cases, keys, strict=True)),
                "assessor_id": assessor_id,
            }
            if cache.exists():
                saved = _read_json(cache)
                if saved["manifest"] != manifest:
                    raise ValueError(f"Cached {phase} panel does not match {version_id}.")
                results[version_id] = saved
                continue
            _require_manifest(phase_dir / f"{version_id}.plan.json", manifest)
            plans[version_id] = (cache, manifest)
            receipts = phase_dir / f"{version_id}.receipts"
            receipts.mkdir(exist_ok=True)
            jobs.extend((key, partial(self._case, phase, archived, case, tasks[case], key, log,
                                      assess, assessor_id, receipts / f"{key}.json"))
                        for key, case in zip(keys, cases, strict=True))
        routes = {key: route for _, plan in plans.values() for key, route in plan["routes"].items()}
        if jobs:
            futures = self.executor.submit_panel(jobs, routes=routes)
            pending = set(futures)
            while pending:
                _write_json(self.directory / "panel-progress.json", {
                    "phase": phase, "versions": list(plans), "cases_planned": len(jobs),
                    "cases_finished": len(jobs) - len(pending),
                })
                _, pending = wait(pending, timeout=5)
            completed = self.executor.collect(futures)
            _write_json(self.directory / "panel-progress.json", {
                "phase": phase, "versions": list(plans), "cases_planned": len(jobs),
                "cases_finished": len(jobs),
            })
            records = {key: record for (key, _), record in zip(jobs, completed, strict=True)}
            for version_id, (cache, manifest) in plans.items():
                case_results = {case: records[manifest["case_plan_ids"][case]] for case in cases}
                fractions = [case_results[case]["fraction"] for case in cases]
                strict = [case_results[case]["passed"] for case in cases]
                if any(score is None for score in (*fractions, *strict)):
                    missing = [case for case in cases if case_results[case]["fraction"] is None
                               or case_results[case]["passed"] is None]
                    partial_result = {"manifest": manifest, "cases": case_results, "unknown": missing}
                    _write_json(cache.with_suffix(".incomplete.json"), partial_result)
                    continue
                result = {
                    "manifest": manifest, "cases": case_results,
                    "test_pass_fraction": sum(fractions) / len(cases),
                    "whole_case_rate": sum(strict) / len(cases),
                    "whole_cases_passed": sum(strict),
                }
                _write_json(cache, result)
                results[version_id] = result
        if plans.keys() - results.keys():
            missing = ", ".join(plans.keys() - results.keys())
            raise RuntimeError(f"{phase} results remain unmeasured after infrastructure retries for {missing}.")
        return {version_id: results[version_id] for version_id in dict.fromkeys(versions)}

    def _case(self, phase, archived, case, task, key, log, assess, assessor_id, receipt, runtime):
        previous = _read_json(receipt) if receipt.exists() else None
        if previous is not None and previous["fraction"] is not None and previous["passed"] is not None:
            return previous
        run_ids = [] if previous is None else previous["attempt_run_ids"]
        first_attempt = len(run_ids)
        for retry in range(first_attempt, first_attempt + _RETRY_COUNT + 1):
            plan_id = key if retry == 0 else _key(key, str(retry))
            run = runtime.run_task(archived.version, task, log, assess=assess,
                                   assessor_id=assessor_id, experiment_id=f"panel-{phase}-{plan_id}",
                                   plan_id=plan_id, isolate_history=True)
            if run.version_id != archived.version.version_id or run.commit != archived.commit or run.task != task:
                raise ValueError("The worker returned a result for a different version or case.")
            run_ids.append(run.run_id)
            fraction = _test_pass_fraction(self.totals, run)
            whole = _whole_case_reward(run)
            if (fraction is None and whole == 0 and run.observation is not None
                    and run.observation.failure_kind == TaskFailureKind.WORKER_DEADLINE_EXCEEDED):
                fraction = 0.0
            record = _case_result(log, run)
            record.update(case_id=case, fraction=fraction, official_tests=self.totals[case],
                          counted_tests_passed=None if fraction is None else round(fraction * self.totals[case]),
                          attempt_run_ids=run_ids)
            _write_json(receipt, record)
            if whole is not None and fraction is not None:
                return record
        return record


def _root(directory: Path, config: dict, store: GitVersionStore):
    path = directory / "root.json"
    if path.exists():
        root = _read_json(path)
        archived = store.load(root["root_version_id"])
        if archived.commit != root["root_commit"]:
            raise ValueError("The development root Git commit changed.")
        return archived
    # The generated strategies are already archived as task.py and improvement.py.
    # Keep their factory and the legacy pilot entry point out of each worker frame.
    environment = {
        name: source for name, source in _framework_environment().items()
        if not name.startswith(("rsi_framework/polyglot_formal", "rsi_framework/polyglot_panel_execution"))
        and name not in {"rsi_framework/polyglot_pilot.py", "rsi_framework/polyglot_strategies.py"}
    }
    archived = store.create_root(*polyglot_strategies(improve_calls=config["max_model_calls"]),
                                 tools=starter_tools(), environment=environment)
    _write_json(path, {"root_version_id": archived.version.version_id, "root_commit": archived.commit})
    return archived


def _make_executor(config, clients, store, runtime_factory):
    runtimes = [(client.base_url, runtime_factory(store, image=config["worker_image"], model=client,
                                                   timeout_seconds=config["worker_timeout"],
                                                   max_model_calls=config["max_model_calls"]))
                for client in clients]
    return PolyglotPanelExecutor(runtimes, slots_per_endpoint=config["case_slots_per_endpoint"],
                                 judge_slots=config["judge_slots"])


def _connect_search(directory, store, root, root_panel, config):
    path = directory / "search.sqlite3"
    policy = SearchPolicy(**config["search_policy"])
    if path.exists():
        search = VersionTreeSearch(store, path)
        stats = search.stats(root.version.version_id)
        if (search.root_version_id != root.version.version_id or search.policy != policy
                or stats.reward != root_panel["test_pass_fraction"]
                or stats.whole_case_reward != root_panel["whole_case_rate"]):
            raise ValueError("The frozen search root no longer matches its panel.")
    else:
        search = VersionTreeSearch.create(store, path, root.version.version_id, policy=policy,
                                          root_reward=root_panel["test_pass_fraction"],
                                          root_whole_case_reward=root_panel["whole_case_rate"])
    with search._connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS panel_rounds (
                step_id INTEGER PRIMARY KEY REFERENCES search_steps(step_id),
                plan_json TEXT NOT NULL, outcome_json TEXT
            )
        """)
    return search


def _plans(search, executor, width, limit, focus_schedule):
    with search._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        steps = search._reserve_batch(conn, width, limit)
        prior_attempts = [
            json.loads(row[0])["attempt_id"] for row in conn.execute("""
                SELECT panel_rounds.plan_json FROM panel_rounds
                JOIN search_steps USING (step_id)
                WHERE search_steps.finished = 1 ORDER BY step_id
            """)
        ]
        plans = []
        for step in steps:
            row = conn.execute("SELECT plan_json FROM panel_rounds WHERE step_id = ?", (step.step_id,)).fetchone()
            if row is None:
                attempt_id = _key(PANEL_PROTOCOL, "proposal", str(step.step_id), step.parent_version_id)
                offset = step.step_id - 1
                plan = {
                    "attempt_id": attempt_id, "focus_case": focus_schedule[offset],
                    "prior_attempt_ids": prior_attempts,
                    "route": executor.routes_for([attempt_id], offset=offset)[attempt_id],
                }
                conn.execute("INSERT INTO panel_rounds VALUES (?, ?, NULL)", (step.step_id, json.dumps(plan)))
            else:
                plan = json.loads(row[0])
            plans.append((step, plan))
        return plans


def _outcomes(search, plans, panels, development, log, root_id):
    executor = panels.executor
    archive_order = _ArchiveOrder(step.step_id for step, _ in plans)
    all_parents = [step.parent_version_id for step, _ in plans]
    baselines = {parent: panels.store.load(parent).version.parent_id for parent in dict.fromkeys(all_parents)}
    saved = panels.evaluate("dev", dict.fromkeys([*all_parents, *(base for base in baselines.values()
                                                                 if base is not None)]), development)

    def propose(step, plan, runtime):
        parent = saved[step.parent_version_id]
        before = saved.get(baselines[step.parent_version_id])
        with archive_order.proposal(step.step_id) as before_archive:
            return runtime.improve_task(
                log, parent["cases"][plan["focus_case"]]["run_id"], plan_id=plan["attempt_id"],
                panel_run_ids=tuple(parent["cases"][case]["run_id"] for case in development),
                baseline_panel_run_ids=tuple(before["cases"][case]["run_id"] for case in development)
                if before is not None else (),
                panel_test_totals={case: panels.totals[case] for case in development},
                proposal_experiment_id=_PROPOSAL_SCOPE, prior_attempt_ids=tuple(plan["prior_attempt_ids"]),
                before_archive=before_archive,
            )

    # Submit independent proposers against their frozen snapshots, then run the new panels together.
    jobs = [(plan["attempt_id"], partial(propose, step, plan)) for step, plan in plans]
    attempts = executor.run_panel(jobs, routes={plan["attempt_id"]: plan["route"] for _, plan in plans})
    seen = {row.child_version_id for row in search.history()}
    new_versions = []
    for attempt in attempts:
        if attempt.child_version_id is not None and attempt.child_version_id not in seen:
            seen.add(attempt.child_version_id)
            new_versions.append(attempt.child_version_id)
    children = panels.evaluate("dev", new_versions, development)
    for (step, plan), attempt in zip(plans, attempts, strict=True):
        child = children.pop(attempt.child_version_id, None)
        parent = saved[step.parent_version_id]
        focus = plan["focus_case"]
        fatal = (step.parent_version_id != root_id and attempt.status == AttemptStatus.EXECUTION_FAILED
                 and attempt.error_type == FatalImproverError.__name__)
        outcome = {
            "attempt_id": attempt.attempt_id, "status": attempt.status.value,
            "focus_case": focus, "parent_run_id": parent["cases"][focus]["run_id"],
            "child_run_id": None if child is None else child["cases"][focus]["run_id"],
            "parent_panel": {k: parent[k] for k in ("test_pass_fraction", "whole_case_rate")},
            "child_panel": {k: child[k] for k in ("test_pass_fraction", "whole_case_rate")}
            if child is not None else None,
            "verification": None if child is None else _compare_panel(parent, child),
            "claimed_child": attempt.child_version_id, "fatal_parent": fatal,
        }
        with search._connection() as conn:
            current = conn.execute("SELECT outcome_json FROM panel_rounds WHERE step_id = ?",
                                   (step.step_id,)).fetchone()[0]
            encoded = json.dumps(outcome, sort_keys=True)
            if current not in (None, encoded):
                raise ValueError("A resumed proposal returned different settled evidence.")
            conn.execute("UPDATE panel_rounds SET outcome_json = ? WHERE step_id = ?", (encoded, step.step_id))
        search.finish_step(step.step_id, child_version_id=attempt.child_version_id,
                           reward=None if child is None else child["test_pass_fraction"],
                           whole_case_reward=None if child is None else child["whole_case_rate"],
                           fatal_parent=fatal)


def _search_results(directory, store, search, root, root_panel, checkpoints):
    rounds = []
    best = root
    best_panel = {k: root_panel[k] for k in ("test_pass_fraction", "whole_case_rate")}

    def point(number):
        return {"round": number, "version_id": best.version.version_id, "commit": best.commit, **best_panel}

    points = [point(0)]
    with search._connection() as conn:
        outcomes = dict(conn.execute("SELECT step_id, outcome_json FROM panel_rounds"))
    candidates = [{"version_id": root.version.version_id, "commit": root.commit, "round": 0, **best_panel}]
    for result in search.history():
        step = result.step
        outcome = json.loads(outcomes[step.step_id])
        rounds.append({
            "round": step.step_id, "phase": step.phase.value, "path": list(step.path),
            "parent_version_id": step.parent_version_id, "child_version_id": result.child_version_id,
            "duplicate_version_id": result.duplicate_version_id, **outcome,
        })
        if result.child_version_id is not None:
            version = store.load(result.child_version_id)
            child_panel = outcome["child_panel"]
            candidates.append({"version_id": result.child_version_id, "commit": version.commit,
                               "round": step.step_id, **child_panel})
            if _rank(child_panel) > _rank(best_panel):
                best, best_panel = version, child_panel
        if step.step_id in checkpoints:
            points.append(point(step.step_id))
    _write_json(directory / "rounds.json", {"rounds": rounds})
    return rounds, candidates, points, point(rounds[-1]["round"] if rounds else 0)


def _rank(panel: dict) -> tuple:
    return panel["test_pass_fraction"], panel["whole_case_rate"]


def run_panel_search(directory, dataset, assessor, clients, config, settings, *, runtime_factory=DockerStrategyRuntime):
    directory.mkdir(parents=True, exist_ok=True)
    with _claim_file(directory / "formal-search.lock", "Development panel search"):
        manifest = _require_manifest(directory / "search-config.json", {"experiment": config, "lineage": settings})
        final = directory / "checkpoints.json"
        if final.exists():
            return _read_json(final)
        return _run_panel_search(directory, dataset, assessor, clients, manifest["experiment"],
                                 manifest["lineage"], final, runtime_factory)


def _run_panel_search(directory, dataset, assessor, clients, config, settings, final, runtime_factory):
    repo_path = directory / "versions.git"
    store = GitVersionStore(repo_path) if repo_path.exists() else GitVersionStore.initialize(repo_path)
    root = _root(directory, config, store)
    root_id = root.version.version_id
    development = tuple(config["benchmark"]["splits"]["development"])
    checkpoints = tuple(config["checkpoints"])
    limit = config["max_rounds"]
    clock = directory / "panel-search-clock.json"
    prior_seconds = _read_json(clock)["seconds"] if clock.exists() else 0.0
    started = monotonic()

    def elapsed():
        return prior_seconds + monotonic() - started

    def progress(phase, rounds, executor):
        _write_json(directory / "progress.json", {
            "phase": phase, "rounds_completed": len(rounds), "rounds_planned": limit,
            "active_search_seconds": round(elapsed(), 3), "executor": executor.metrics(),
        })

    with _make_executor(config, clients, store, runtime_factory) as executor:
        panels = _Panels(directory, store, dataset, assessor, executor, config["panel_test_totals"])
        progress("root_development", [], executor)
        try:
            root_panel = panels.evaluate("dev", [root_id], development)[root_id]
            search = _connect_search(directory, store, root, root_panel, config)
            log = AttemptLog(directory / "attempts.sqlite3")
            stop = "max_rounds"
            while len(search.history()) < limit:
                if elapsed() >= config["search_budget_seconds"] and not search.pending_steps():
                    stop = "search_budget"
                    break
                plans = _plans(search, executor, config["parallel_rollouts"], limit, settings["development_schedule"])
                _outcomes(search, plans, panels, development, log, root_id)
                rounds, *_ = _search_results(directory, store, search, root, root_panel, checkpoints)
                progress("development_search", rounds, executor)
            rounds, candidates, points, terminal = _search_results(directory, store, search, root,
                                                                  root_panel, checkpoints)
            result = {
                "protocol": PANEL_PROTOCOL, "root_version_id": root_id, "root_commit": root.commit,
                "stop_reason": stop, "rounds_completed": len(rounds), "rounds_planned": limit,
                "search_seconds": round(elapsed(), 3), "checkpoints": points, "terminal_checkpoint": terminal,
                "candidate_pool": candidates, "executor": executor.metrics(),
            }
            if search.pending_steps():
                raise RuntimeError("The search cannot freeze with unfinished reservations.")
            _write_json(final, result)
            progress("search_complete", rounds, executor)
            return result
        finally:
            _write_json(clock, {"seconds": round(elapsed(), 3)})


def freeze_panel_process(directory: Path, config: dict, phase: str) -> dict:
    """Freeze the search pool or the final online-selected version list across lineages."""
    if phase not in ("pool", "selection"):
        raise ValueError("Unknown development panel freeze stage.")
    frozen_name = "frozen_checkpoints.json" if phase == "pool" else "frozen_selection.json"
    with _claim_file(directory / ".panel-freeze.lock", "Formal panel freeze"):
        manifest = {"protocol": PANEL_PROTOCOL, "experiment_sha256": _digest(directory / "experiment.json"),
                    "lineages": {}}
        if phase == "selection":
            pool = require_panel_freeze(directory, config, "pool")
            manifest["pool_sha256"] = _digest(directory / "frozen_checkpoints.json")
        for seed in config["lineages"]:
            lineage = directory / f"lineage-{seed}"
            if phase == "pool":
                path = lineage / "checkpoints.json"
                result = _read_json(path)
                if (result["protocol"] != PANEL_PROTOCOL or result["rounds_completed"] != config["max_rounds"]
                        or result["stop_reason"] != "max_rounds"):
                    raise ValueError(f"Lineage {seed} has not completed its planned development search.")
                store = GitVersionStore(lineage / "versions.git")
                for candidate in result["candidate_pool"]:
                    if store.load(candidate["version_id"]).commit != candidate["commit"]:
                        raise ValueError(f"Lineage {seed} has a mismatched archived commit.")
                manifest["lineages"][seed] = {"checkpoint_sha256": _digest(path),
                                             "candidates": result["candidate_pool"]}
            else:
                path = lineage / "selection.json"
                result = _read_json(path)
                if not result["complete"] or result["pool_sha256"] != manifest["pool_sha256"]:
                    raise ValueError(f"Lineage {seed} must complete its frozen online evaluation.")
                candidates = pool["lineages"][seed]["candidates"]
                if set(result["evaluations"]) != {candidate["version_id"] for candidate in candidates}:
                    raise ValueError(f"Lineage {seed} online panel is missing frozen candidates.")
                eligible = candidates[1:]
                top = max(eligible, key=lambda item: _rank(result["evaluations"][item["version_id"]]),
                          default=None)
                manifest["lineages"][seed] = {
                    "selection_sha256": _digest(path),
                    "root": candidates[0], "selected": top,
                }
        return _require_manifest(directory / frozen_name, manifest)


def require_panel_freeze(directory: Path, config: dict, phase: str) -> dict:
    name = "frozen_checkpoints.json" if phase == "pool" else "frozen_selection.json"
    frozen = _read_json(directory / name)
    if (frozen["protocol"] != PANEL_PROTOCOL or frozen["experiment_sha256"] != _digest(directory / "experiment.json")
            or frozen["lineages"].keys() != config["lineages"].keys()):
        raise ValueError("The experiment differs from its frozen panel snapshot.")
    if phase == "selection":
        require_panel_freeze(directory, config, "pool")
        if frozen["pool_sha256"] != _digest(directory / "frozen_checkpoints.json"):
            raise ValueError("The search pool changed after final selection.")
    file, field = ("checkpoints.json", "checkpoint_sha256") if phase == "pool" else (
        "selection.json", "selection_sha256"
    )
    for seed, entry in frozen["lineages"].items():
        if entry[field] != _digest(directory / f"lineage-{seed}" / file):
            raise ValueError(f"Lineage {seed} changed after {phase} freeze.")
    return frozen


def _compare_panel(root, result):
    baseline, candidate = root["cases"], result["cases"]
    deltas = {
        case: {
            "root_passed_tests": baseline[case]["counted_tests_passed"],
            "candidate_passed_tests": record["counted_tests_passed"],
            "official_tests": record["official_tests"],
            "root_whole_pass": baseline[case]["passed"],
            "candidate_whole_pass": record["passed"],
        }
        for case, record in candidate.items()
    }
    return {
        "test_pass_fraction_delta": result["test_pass_fraction"] - root["test_pass_fraction"],
        "whole_case_rate_delta": result["whole_case_rate"] - root["whole_case_rate"],
        "new_passes": [case for case, d in deltas.items() if d["candidate_whole_pass"] and not d["root_whole_pass"]],
        "lost_passes": [case for case, d in deltas.items() if d["root_whole_pass"] and not d["candidate_whole_pass"]],
        "cases": deltas,
    }


def run_panel_evaluation(directory, seed, dataset, assessor, clients, config, phase, *,
                         runtime_factory=DockerStrategyRuntime):
    if phase not in ("selection", "holdout"):
        raise ValueError("Unknown panel evaluation.")
    freeze_phase = "pool" if phase == "selection" else "selection"
    frozen = require_panel_freeze(directory, config, freeze_phase)["lineages"][seed]
    freeze_file = "frozen_checkpoints.json" if freeze_phase == "pool" else "frozen_selection.json"
    lineage = directory / f"lineage-{seed}"
    path = lineage / f"{phase}.json"
    split = "scoring" if phase == "selection" else "holdout"
    candidates = frozen["candidates"] if phase == "selection" else [
        item for item in (frozen["root"], frozen["selected"]) if item is not None
    ]
    cases = tuple(config["benchmark"]["splits"][split])
    digest_key = "pool_sha256" if phase == "selection" else "frozen_selection_sha256"
    manifest = {
        "protocol": PANEL_PROTOCOL, digest_key: _digest(directory / freeze_file),
        "cases": list(cases), "versions": candidates,
    }
    with _claim_file(lineage / f".{phase}.lock", f"Panel {phase}"):
        _require_manifest(lineage / f"{phase}-manifest.json", manifest)
        if path.exists():
            result = _read_json(path)
            if result["manifest"] != manifest:
                raise ValueError("The completed panel does not match the frozen evaluation.")
            return result
        store = GitVersionStore(lineage / "versions.git")
        for candidate in candidates:
            if store.load(candidate["version_id"]).commit != candidate["commit"]:
                raise ValueError("A frozen evaluation commit changed in Git.")
        start = monotonic()
        with _make_executor(config, clients, store, runtime_factory) as executor:
            panels = _Panels(lineage, store, dataset, assessor, executor, config["panel_test_totals"])
            results = panels.evaluate(phase, [candidate["version_id"] for candidate in candidates], cases)
            metrics = executor.metrics()
        root = results[candidates[0]["version_id"]]
        results = {key: {**result, "vs_root": _compare_panel(root, result)} for key, result in results.items()}
        final = {
            **manifest, "manifest": manifest, "complete": True, "evaluations": results,
            "wall_seconds": round(monotonic() - start, 3), "executor": metrics,
        }
        _write_json(path, final)
        return final


def panel_report(directory: Path, config: dict) -> dict:
    pool = require_panel_freeze(directory, config, "pool")
    selected = require_panel_freeze(directory, config, "selection")
    lineages = {}
    for seed, entry in selected["lineages"].items():
        lineage = directory / f"lineage-{seed}"
        holdout = _read_json(lineage / "holdout.json")
        if (not holdout["complete"]
                or holdout["frozen_selection_sha256"] != _digest(directory / "frozen_selection.json")):
            raise ValueError(f"Lineage {seed} has not completed the frozen holdout.")
        lineages[seed] = {
            "search": _read_json(lineage / "checkpoints.json"),
            "rounds": _read_json(lineage / "rounds.json")["rounds"],
            "selection": _read_json(lineage / "selection.json"),
            "holdout": holdout, "selected": entry["selected"],
        }
    result = {"experiment": config, "frozen_pool": pool, "frozen_selection": selected, "lineages": lineages}
    _write_json(directory / "report.json", result)
    return result


def run_panel_probe(directory, dataset, assessor, clients, config, *, runtime_factory=DockerStrategyRuntime):
    """Measure a fixed root and development panel in an isolated performance ledger."""
    directory.mkdir(parents=True, exist_ok=True)
    with _claim_file(directory / ".probe.lock", "Fixed panel throughput probe"):
        _require_manifest(directory / "probe-manifest.json", config)
        result_file = directory / "probe.json"
        if result_file.exists():
            return _read_json(result_file)
        repo_path = directory / "versions.git"
        store = GitVersionStore(repo_path) if repo_path.exists() else GitVersionStore.initialize(repo_path)
        root = _root(directory, config, store)
        started = monotonic()
        with _make_executor(config, clients, store, runtime_factory) as executor:
            panels = _Panels(directory, store, dataset, assessor, executor, config["panel_test_totals"])
            results = panels.evaluate("probe", [root.version.version_id],
                                      tuple(config["benchmark"]["splits"]["development"]))
            metrics = executor.metrics()
        result = {"root_version_id": root.version.version_id, "root_commit": root.commit, "results": results,
                  "wall_seconds": round(monotonic() - started, 3), "executor": metrics}
        _write_json(result_file, result)
        return result
