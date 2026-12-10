"""Start a small Qwen/vLLM Polyglot pilot and export its evidence."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .attempt_log import AttemptLog
from .docker_runtime import DockerStrategyRuntime
from .effect_evidence import EffectAssessment, EffectVerdict
from .git_store import GitVersionStore, StrategySource
from .polyglot import (
    POLYGLOT_ASSESSOR_ID, POLYGLOT_DEVELOPMENT_ASSESSOR_ID, PolyglotDataset, PolyglotPythonAssessor,
)
from .polyglot_strategies import polyglot_strategies
from .search import VersionTreeSearch
from .search_round import SearchRoundRunner
from .starter_tools import starter_tools
from .vllm_client import VLLMClient


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def _framework_environment() -> dict[str, bytes]:
    """Snapshot the framework sources that a Polyglot proposal can inspect and change."""
    package = Path(__file__).resolve().parent
    # Formal controllers and their queues execute on the experimental host.
    sources = sorted(
        path for path in package.glob("*.py")
        if not path.name.startswith("polyglot_formal") and path.name != "polyglot_panel_execution.py"
    )
    sources.append(package / "editing_guide.md")
    return {f"rsi_framework/{source.name}": source.read_bytes() for source in sources}


def _task_evidence(log: AttemptLog, run_id: str) -> dict:
    run = log.task_run_with_assessment(run_id)
    calls = log.task_history_exchanges(run_id)
    return {
        "run": asdict(run),
        "model_calls": [asdict(call) for call in calls if call.request.get("method") == "model_chat"],
        "tools": list(log.tool_events(run_id, task_run=True)),
    }


def _known_score(log: AttemptLog, run_ids: list[str]) -> float | None:
    assessments = [log.task_run_with_assessment(run_id).assessment for run_id in run_ids]
    if any(item is None or item.verdict == EffectVerdict.INCONCLUSIVE for item in assessments):
        return None
    return sum(item.verdict == EffectVerdict.MET for item in assessments) / len(assessments)


def run_pilot(args: argparse.Namespace) -> dict:
    dataset = PolyglotDataset(args.archive)
    manifest = dataset.manifest(
        development=(args.development,), scoring=tuple(args.score), holdout=tuple(args.holdout),
    )
    if any(not case.startswith("python__") for case in (args.development, *args.score)):
        raise ValueError("The current pilot judge supports Python cases.")
    client = VLLMClient(
        args.endpoint, args.model, timeout_seconds=args.model_timeout, max_tokens=args.max_tokens,
        temperature=0.0, chat_template_kwargs={"enable_thinking": False}, model_revision=args.model_revision,
    )
    client.check_model()
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    store = GitVersionStore.initialize(directory / "versions.git")
    log = AttemptLog(directory / "attempts.sqlite3")
    runtime = DockerStrategyRuntime(
        store, image=args.worker, timeout_seconds=args.worker_timeout, max_model_calls=4,
    )
    model_runtime = DockerStrategyRuntime(
        store, image=args.worker, timeout_seconds=args.worker_timeout, model=client, max_model_calls=4,
    )
    worker_image = model_runtime._inspect_worker_image().image_id
    judge = PolyglotPythonAssessor(dataset)
    development = dataset.task(args.development)
    score_cases = tuple(dataset.task(case) for case in args.score)
    task, improvement = polyglot_strategies()
    root = store.create_root(task, improvement, tools=starter_tools(), environment=_framework_environment())
    _write(directory / "manifest.json", {
        **manifest, "model": client.config(), "model_revision": args.model_revision, "worker_image": worker_image,
        "assessor_id": POLYGLOT_ASSESSOR_ID, "development_assessor_id": POLYGLOT_DEVELOPMENT_ASSESSOR_ID,
        "worker_timeout": args.worker_timeout,
        "model_calls_per_worker": 4, "root_version_id": root.version.version_id, "root_commit": root.commit,
        "root_environment_revision": root.version.environment_revision,
    })

    control_task = StrategySource("unchanged-starter", "def solve(task):\n    return {'files': task['files']}\n")
    control = store.create_root(control_task, improvement)
    control_run = runtime.run_task(control.version, development, log, assess=judge,
                                   assessor_id=POLYGLOT_ASSESSOR_ID, experiment_id="starter-control")
    baseline_runs = [
        model_runtime.run_task(root.version, case, log, assess=judge, assessor_id=POLYGLOT_ASSESSOR_ID,
                               experiment_id=f"root-score-{index}").run_id
        for index, case in enumerate(score_cases)
    ]
    baseline_score = _known_score(log, baseline_runs)
    search = VersionTreeSearch.create(store, directory / "search.sqlite3", root.version.version_id,
                                      root_reward=baseline_score)

    def assess_effects(effects, candidate, parent):
        records = log.list_task_runs(development.task_id, experiment_id="poly-dev", case_key=development.case_key)
        scored = [next((item.assessment for item in records if item.observation == observation), None)
                  for observation in (parent, candidate)]
        assessments = []
        for effect in effects:
            verdict = (scored[1].verdict if effect.effect_id == "original-case-pass" and scored[1] is not None
                       else EffectVerdict.INCONCLUSIVE)
            assessments.append(EffectAssessment(
                effect.effect_id, verdict, "Checked the declared effect against the original case.",
                {"parent": scored[0].verdict if scored[0] is not None else None,
                 "child": scored[1].verdict if scored[1] is not None else None},
            ))
        return assessments

    runner = SearchRoundRunner(
        search, model_runtime, log, experiment_id="poly-dev", scoring_cases=score_cases,
        assess=judge, assessor_id=POLYGLOT_ASSESSOR_ID, assess_effects=assess_effects,
        development_assessor=(POLYGLOT_DEVELOPMENT_ASSESSOR_ID, judge.assess_development),
    )
    result = runner.run_next(development)
    attempt = log.get(result.attempt_id)
    calls = log.worker_calls(result.attempt_id)
    proposal_evidence = [{
        "worker": asdict(call),
        "model_calls": [asdict(item) for item in log.worker_history_exchanges(call.call_id)
                        if item.request.get("method") == "model_chat"],
        "tools": list(log.tool_events(call.call_id)),
    } for call in calls]
    root_evidence = [_task_evidence(log, run_id) for run_id in baseline_runs]
    candidate_evidence = [_task_evidence(log, run_id) for run_id in result.score_run_ids]
    development_evidence = _task_evidence(log, result.parent_run_id)
    verification_evidence = [_task_evidence(log, run_id) for run_id in result.verification_run_ids]
    control_evidence = _task_evidence(log, control_run.run_id)
    counts = Counter(
        (item["run"]["assessment"] or {}).get("evidence", {}).get("status", "worker_error")
        for item in [control_evidence, *root_evidence, development_evidence, *verification_evidence, *candidate_evidence]
    )
    replay = model_runtime.replay_worker_call(log, calls[0].call_id) if calls and calls[0].status == "succeeded" else None
    solve_replay = model_runtime.replay_task_run(log, baseline_runs[0])
    summary = {
        "directory": str(directory), "attempt_status": attempt.status.value,
        "candidate_version_id": result.search_result.child_version_id,
        "root_score": baseline_score, "candidate_score": result.search_result.reward,
        "verdict_counts": dict(counts),
        "task_model_calls": sum(len(item["model_calls"]) for item in
                                [*root_evidence, development_evidence, *verification_evidence, *candidate_evidence]),
        "improvement_model_calls": sum(len(item["model_calls"]) for item in proposal_evidence),
        "task_replay_match": solve_replay.matches,
        "proposal_replay_match": None if replay is None else replay.matches,
    }
    _write(directory / "evidence.json", {
        "summary": summary, "attempt": asdict(attempt), "unchanged_starter_control": control_evidence,
        "root_scoring": root_evidence, "parent_development": development_evidence,
        "proposal": proposal_evidence, "verification": verification_evidence, "candidate_scoring": candidate_evidence,
        "effects": [asdict(effect) for effect in log.effect_assessments(attempt.attempt_id)],
        "search": asdict(result.search_result),
    })
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--worker", default="rsi-framework-worker:local")
    parser.add_argument("--development", required=True)
    parser.add_argument("--score", nargs="+", required=True)
    parser.add_argument("--holdout", nargs="*", default=[])
    parser.add_argument("--max-tokens", type=int, default=32_768,
                        help="Maximum generated tokens per model reply (default: %(default)s).")
    parser.add_argument("--model-timeout", type=int, default=600,
                        help="HTTP timeout in seconds per vLLM request (default: %(default)s).")
    parser.add_argument("--worker-timeout", type=int, default=600,
                        help="Wall-clock limit in seconds per task or improvement worker (default: %(default)s).")
    print(json.dumps(run_pilot(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
