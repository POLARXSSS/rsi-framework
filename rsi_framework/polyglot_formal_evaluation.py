"""Evaluate immutable Polyglot search checkpoints in an isolated holdout ledger."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from .attempt_log import AttemptLog, TaskRunRecord
from .core import TaskRequest
from .docker_runtime import DockerStrategyRuntime
from .effect_evidence import EffectVerdict, TaskAssessment, TaskObservation
from .git_store import ArchivedVersion, GitVersionStore
from .polyglot import (
    POLYGLOT_ARCHIVE_SHA256, POLYGLOT_ASSESSOR_ID, POLYGLOT_REVISION, PolyglotDataset,
    PolyglotPythonAssessor,
)
from .recovery import _claim_file
from .vllm_client import VLLMClient


def run_holdout(
    directory: Path,
    dataset: PolyglotDataset,
    model: VLLMClient,
    *,
    image: str,
    holdout: tuple[str, ...],
    worker_timeout: int | None = 600,
    max_model_calls: int | None = 4,
    runtime_for: Callable[[ArchivedVersion], DockerStrategyRuntime] | None = None,
    assess: Callable[[TaskRequest, TaskObservation], TaskAssessment] | None = None,
) -> dict:
    """After search is frozen, evaluate the checkpoints once per version and case."""
    if (not holdout or len(set(holdout)) != len(holdout)
            or any(not case.startswith("python__") for case in holdout)):
        raise ValueError("Holdout requires distinct Python Polyglot cases.")
    directory = Path(directory)
    with _claim_file(directory / "holdout.lock", "The holdout evaluation"):
        return _evaluate_checkpoints(
            directory, dataset, model, image, holdout, worker_timeout, max_model_calls, runtime_for, assess,
        )


def _evaluate_checkpoints(
    directory, dataset, model, image, holdout, worker_timeout, max_model_calls, runtime_for, assess,
) -> dict:
    store = GitVersionStore(directory / "versions.git")
    frozen = (directory / "checkpoints.json").read_bytes()
    checkpoints, terminal_checkpoint, versions = _load_checkpoints(frozen, store)
    runtime = DockerStrategyRuntime(
        store, image=image, timeout_seconds=worker_timeout, model=model, max_model_calls=max_model_calls,
    )
    image_id = runtime._inspect_worker_image().image_id
    runtime = DockerStrategyRuntime(
        store, image=image_id, timeout_seconds=worker_timeout, model=model, max_model_calls=max_model_calls,
    )
    manifest = {
        "checkpoint_sha256": hashlib.sha256(frozen).hexdigest(),
        "dataset_revision": POLYGLOT_REVISION,
        "archive_sha256": POLYGLOT_ARCHIVE_SHA256,
        "holdout": list(holdout),
        "judge": POLYGLOT_ASSESSOR_ID,
        "model": model.config(),
        "worker_image": image_id,
        "worker_timeout": worker_timeout,
        "max_model_calls": max_model_calls,
    }
    manifest_path = directory / "holdout-manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_bytes()) != manifest:
            raise ValueError("Holdout checkpoints or runtime configuration changed after evaluation started.")
    else:
        _write_json(manifest_path, manifest)

    report_path = directory / "holdout.json"
    if report_path.is_file():
        previous = json.loads(report_path.read_bytes())
        if previous.get("manifest") != manifest:
            raise ValueError("The holdout report and its manifest disagree.")
        if previous.get("complete") is True:
            return previous

    cases = {case: dataset.task(case) for case in holdout}
    judge = assess if assess is not None else PolyglotPythonAssessor(dataset)
    ledger = AttemptLog(directory / "holdout.sqlite3")
    results = {
        version_id: {"commit": version.commit, "environment_revision": version.version.environment_revision, "cases": {}}
        for version_id, version in versions.items()
    }
    report = {
        "complete": False, "manifest": manifest, "checkpoints": checkpoints, "evaluations": results,
        "terminal_checkpoint": terminal_checkpoint,
    }
    for version_id, version in versions.items():
        candidate_runtime = runtime if runtime_for is None else runtime_for(version)
        case_results = results[version_id]["cases"]
        for case, task in cases.items():
            # The key is stable on resume and creates an isolated history namespace for every pair.
            plan_id = hashlib.sha256(f"holdout\0{version.commit}\0{case}".encode("utf-8")).hexdigest()[:32]
            run = candidate_runtime.run_task(
                version.version, task, ledger, assess=judge, assessor_id=POLYGLOT_ASSESSOR_ID,
                experiment_id=f"holdout-{plan_id}", plan_id=plan_id,
            )
            if run.version_id != version_id or run.commit != version.commit or run.image_id != image_id:
                raise ValueError("Holdout evaluation returned a run with a different version or worker.")
            case_results[case] = _case_result(ledger, run)
            _write_json(report_path, report)

    baseline = results[checkpoints[0]["version_id"]]["cases"]
    for version_id, result in results.items():
        measured = sum(case["passed"] is not None for case in result["cases"].values())
        passed = sum(case["passed"] is True for case in result["cases"].values())
        result.update(
            measured=measured, unknown=len(holdout) - measured, passed=passed,
            score=passed / len(holdout) if measured == len(holdout) else None,
            vs_root=_compare_pairs(baseline, result["cases"]),
        )
    report["complete"] = True
    _write_json(report_path, report)
    return report


def _load_checkpoints(
    raw: bytes, store: GitVersionStore,
) -> tuple[list[dict], dict | None, dict[str, ArchivedVersion]]:
    data = json.loads(raw)
    checkpoints = data.get("checkpoints") if isinstance(data, dict) else None
    if not isinstance(checkpoints, list) or not checkpoints:
        raise ValueError("Holdout requires frozen search checkpoints.")
    terminal_checkpoint = data.get("terminal_checkpoint")
    selected = checkpoints if terminal_checkpoint is None else [*checkpoints, terminal_checkpoint]
    versions = {}
    previous_round = -1
    for checkpoint in selected:
        if not isinstance(checkpoint, dict):
            raise ValueError("Invalid frozen checkpoint.")
        round_number = checkpoint.get("round")
        version_id = checkpoint.get("version_id")
        commit = checkpoint.get("commit")
        if (type(round_number) is not int or round_number <= previous_round
                or not isinstance(version_id, str) or not isinstance(commit, str)):
            raise ValueError("Frozen checkpoints must identify Git versions in increasing round order.")
        if version_id not in versions:
            versions[version_id] = store.load(version_id)
        if versions[version_id].commit != commit:
            raise ValueError("The frozen checkpoint commit does not match the Git archive.")
        if previous_round == -1 and (round_number != 0 or versions[version_id].version.parent_id is not None):
            raise ValueError("The first holdout checkpoint must be the initial Git version at round zero.")
        previous_round = round_number
    return checkpoints, terminal_checkpoint, versions


def _case_result(ledger: AttemptLog, run: TaskRunRecord) -> dict:
    assessment = run.assessment
    verdict = assessment.verdict if assessment is not None and run.assessor_error is None else None
    passed = verdict == EffectVerdict.MET if verdict in (EffectVerdict.MET, EffectVerdict.NOT_MET) else None
    evidence = assessment.evidence if assessment is not None and isinstance(assessment.evidence, dict) else {}
    observation = run.observation
    return {
        "run_id": run.run_id,
        "verdict": verdict.value if verdict is not None else None,
        "status": evidence.get("status") or (
            observation.failure_kind.value if observation is not None and observation.failure_kind is not None else None
        ),
        "passed": passed,
        "assessor_error": run.assessor_error,
        "worker_error": observation.error if observation is not None else None,
        "duration_ms": observation.duration_ms if observation is not None else None,
        "test_counts": evidence.get("test_counts"),
        "test_exit_code": evidence.get("exit_code"),
        "judge_image": evidence.get("image_digest"),
        "model_calls": [
            {
                "sequence": call.sequence,
                "finish_reason": reply.get("finish_reason"),
                "usage": reply.get("usage"),
                "latency_ms": reply.get("latency_ms"),
                "error": call.response.get("error"),
            }
            for call in ledger.task_history_exchanges(run.run_id)
            if call.request.get("method") == "model_chat"
            for reply in [_model_reply(call.response.get("value"))]
        ],
    }


def _model_reply(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def _compare_pairs(baseline: dict, candidate: dict) -> dict:
    paired = {
        name: (baseline[name]["passed"], case["passed"])
        for name, case in candidate.items()
        if baseline[name]["passed"] is not None and case["passed"] is not None
    }
    gained = [name for name, (before, after) in paired.items() if not before and after]
    lost = [name for name, (before, after) in paired.items() if before and not after]
    return {
        "paired_measured": len(paired), "paired_unknown": len(candidate) - len(paired),
        "new_passes": gained, "lost_passes": lost, "net_passes": len(gained) - len(lost),
        "paired_score_delta": (len(gained) - len(lost)) / len(candidate) if len(paired) == len(candidate) else None,
    }


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
