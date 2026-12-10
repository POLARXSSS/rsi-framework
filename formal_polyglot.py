"""Freeze, run, and report the 5090 Polyglot RSI experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from random import Random
import socket
import subprocess
from tempfile import NamedTemporaryFile

from rsi_framework.git_store import GitVersionStore
from rsi_framework.polyglot import PolyglotDataset, PolyglotPythonAssessor, _IMAGE_PREFIX
from rsi_framework.polyglot_formal_panel import (
    PANEL_PROTOCOL, freeze_panel_process, panel_report, panel_totals, require_panel_freeze,
    run_panel_evaluation, run_panel_probe, run_panel_search,
)
from rsi_framework.polyglot_formal_search import TEST_PASS_FRACTION, WHOLE_CASE, _scoring_configuration
from rsi_framework.search import SearchPolicy
from rsi_framework.vllm_client import VLLMClient


_LINEAGE_SEEDS = (17, 29, 53)
_SPLIT_SEED = 20261205
_CHECKPOINTS = (0, 5, 10, 15, 20)
_SEARCH_BUDGET_SECONDS = 24 * 60 * 60
_CONTEXT_WINDOW = 262_144


def _read(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _write(path: Path, value: dict) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _splits(dataset: PolyglotDataset) -> dict:
    development = ("python__dominoes", "python__proverb", "python__transpose")
    held = "python__wordy"
    pool = [name for name in dataset.instance_ids()
            if name.startswith("python__") and name not in (*development, held)]
    if len(pool) != 30:
        raise ValueError("The pinned Python panel must contain exactly 34 exercises.")
    Random(_SPLIT_SEED).shuffle(pool)
    return dataset.manifest(development=(*development, *pool[:7]), scoring=tuple(pool[7:15]),
                            holdout=(held, *pool[15:]))


def _service_endpoints() -> dict[int, str]:
    sockets = []
    try:
        for _ in _LINEAGE_SEEDS:
            bound = socket.socket()
            sockets.append(bound)
            bound.bind(("127.0.0.1", 0))
        return {seed: f"http://127.0.0.1:{bound.getsockname()[1]}/v1"
                for seed, bound in zip(_LINEAGE_SEEDS, sockets, strict=True)}
    finally:
        for bound in sockets:
            bound.close()


def _image_id(image: str) -> str:
    return subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image],
        text=True, timeout=15,
    ).strip()


def prepare(
    directory: Path, archive: Path, model: str, model_revision: str, worker: str, *,
    score_mode: str = WHOLE_CASE, scoring_test_totals: dict[str, int] | None = None,
    panel_options: dict | None = None,
) -> dict:
    archive = archive.resolve()
    dataset = PolyglotDataset(archive)
    benchmark = _splits(dataset)
    scoring_config = _scoring_configuration(tuple(benchmark["splits"]["scoring"]), score_mode, scoring_test_totals)
    assessor_images = {}
    common_judge = None if panel_options is None else panel_options.get("judge_image")
    common_judge_id = _image_id(common_judge) if common_judge else None
    for split in benchmark["splits"].values():
        for case in split:
            tag = f"{_IMAGE_PREFIX}{case}:latest"
            assessor_images[tag] = common_judge_id or _image_id(tag)
    endpoints = _service_endpoints() if panel_options is None else {}
    lineages = {}
    configured_seeds = _LINEAGE_SEEDS if panel_options is None else panel_options["seeds"]
    for seed in configured_seeds:
        rng = Random(seed)
        schedule = []
        for _ in range(2):
            block = list(benchmark["splits"]["development"])
            rng.shuffle(block)
            schedule.extend(block)
        if panel_options is None:
            lineages[str(seed)] = {"development_schedule": schedule, "endpoint": endpoints[seed]}
        else:
            lineages[str(seed)] = {"development_schedule": schedule, "endpoints": panel_options["endpoints"]}
    policy = SearchPolicy()
    experiment = {
        "benchmark": benchmark, "archive": str(archive), "split_seed": _SPLIT_SEED,
        "model": model, "model_revision": model_revision, "worker_image": _image_id(worker),
        "assessor_images": assessor_images, "context_window": _CONTEXT_WINDOW,
        "temperature": 0.0, "enable_thinking": False, "max_tokens": 32_768,
        "model_context_budget": {"min_completion_tokens": 4096, "context_margin": 256},
        "worker_timeout": None, "model_timeout": None, "max_model_calls": None,
        "assessor_timeout": 20, "checkpoints": list(_CHECKPOINTS),
        "search_budget_seconds": _SEARCH_BUDGET_SECONDS, "max_rounds": _CHECKPOINTS[-1],
        "search_policy": {"exploration_weight": policy.exploration_weight,
                          "exploration_interval": policy.exploration_interval,
                          "root_attempts": policy.root_attempts},
        "lineages": lineages,
        **scoring_config,
    }
    if panel_options is not None:
        rounds = panel_options["rounds"]
        for setting in lineages.values():
            setting["development_schedule"] = setting["development_schedule"][:rounds]
        experiment.update(
            protocol=PANEL_PROTOCOL, score_mode=TEST_PASS_FRACTION,
            panel_test_totals=panel_totals(benchmark["splits"], panel_options["test_totals"]),
            case_slots_per_endpoint=panel_options["case_slots_per_endpoint"],
            judge_slots=panel_options["judge_slots"], parallel_rollouts=panel_options["parallel_rollouts"],
            worker_timeout=panel_options["worker_timeout"], model_timeout=panel_options["model_timeout"],
            max_model_calls=panel_options["max_model_calls"],
            search_budget_seconds=panel_options["search_budget_seconds"],
            max_rounds=rounds, checkpoints=[point for point in _CHECKPOINTS if point < rounds] + [rounds],
        )
    directory.mkdir(parents=True, exist_ok=False)
    _write(directory / "experiment.json", experiment)
    return experiment


def _lineage(directory: Path, seed: str, experiment: dict) -> tuple[Path, dict]:
    settings = experiment["lineages"].get(seed)
    if settings is None:
        raise ValueError(f"Lineage {seed!r} is not part of this experiment.")
    return directory / f"lineage-{seed}", settings


def _dependencies(experiment: dict, endpoints, *, panel: bool):
    dataset = PolyglotDataset(experiment["archive"])
    budget = experiment.get("model_context_budget")
    budget_options = {} if budget is None else {"context_window": experiment["context_window"], **budget}
    clients = [
        VLLMClient(endpoint, experiment["model"], model_revision=experiment["model_revision"],
                   timeout_seconds=experiment["model_timeout"], max_tokens=experiment["max_tokens"],
                   temperature=experiment["temperature"],
                   chat_template_kwargs={"enable_thinking": experiment["enable_thinking"]},
                   **budget_options)
        for endpoint in endpoints
    ]
    for client in clients:
        client.check_model()
    assessor = PolyglotPythonAssessor(dataset, timeout_seconds=experiment["assessor_timeout"],
                                     retain_test_summary=panel)
    assessor._image_ids.update(experiment["assessor_images"])
    return dataset, clients, assessor


def _run_dependencies(experiment: dict, settings: dict) -> tuple[PolyglotDataset, VLLMClient, PolyglotPythonAssessor]:
    dataset, clients, assessor = _dependencies(experiment, [settings["endpoint"]], panel=False)
    return dataset, clients[0], assessor


def search(directory: Path, seed: str) -> dict:
    from rsi_framework.polyglot_formal_search import run_search

    experiment = _read(directory / "experiment.json")
    lineage, settings = _lineage(directory, seed, experiment)
    if (directory / "frozen_checkpoints.json").exists():
        raise ValueError("The search is frozen for leave-out evaluation.")
    if experiment.get("protocol") == PANEL_PROTOCOL:
        dataset, clients, assessor = _dependencies(experiment, settings["endpoints"], panel=True)
        return run_panel_search(lineage, dataset, assessor, clients, experiment, settings)
    dataset, client, assessor = _run_dependencies(experiment, settings)
    return run_search(
        lineage, dataset, client, image=experiment["worker_image"],
        development_schedule=tuple(settings["development_schedule"]),
        scoring=tuple(experiment["benchmark"]["splits"]["scoring"]),
        max_rounds=experiment["max_rounds"], checkpoints=tuple(experiment["checkpoints"]),
        worker_timeout=experiment["worker_timeout"], max_model_calls=experiment["max_model_calls"],
        search_budget_seconds=experiment["search_budget_seconds"], assessor=assessor,
        score_mode=experiment.get("score_mode", WHOLE_CASE),
        scoring_test_totals=experiment.get("scoring_test_totals"),
    )


def freeze(directory: Path) -> dict:
    experiment_path = directory / "experiment.json"
    experiment = _read(experiment_path)
    if experiment.get("protocol") == PANEL_PROTOCOL:
        return freeze_panel_process(directory, experiment, "pool")
    manifest = {"experiment_sha256": _digest(experiment_path), "lineages": {}}
    for seed in experiment["lineages"]:
        lineage, _ = _lineage(directory, seed, experiment)
        path = lineage / "checkpoints.json"
        result = _read(path)
        selections = result["checkpoints"]
        terminal = result.get("terminal_checkpoint")
        if not selections or selections[0]["round"] != 0:
            raise ValueError(f"Missing root checkpoint for lineage {seed}.")
        store = GitVersionStore(lineage / "versions.git")
        for selection in selections if terminal is None else [*selections, terminal]:
            if store.load(selection["version_id"]).commit != selection["commit"]:
                raise ValueError(f"Checkpoint commit mismatch for lineage {seed}.")
        manifest["lineages"][seed] = {
            "checkpoints_sha256": _digest(path), "checkpoints": selections, "terminal_checkpoint": terminal,
        }
    path = directory / "frozen_checkpoints.json"
    if path.exists() and _read(path) != manifest:
        raise ValueError("The selected checkpoints have already been frozen.")
    if not path.exists():
        _write(path, manifest)
    return manifest


def _require_frozen(directory: Path, experiment: dict) -> dict:
    frozen = _read(directory / "frozen_checkpoints.json")
    if frozen["experiment_sha256"] != _digest(directory / "experiment.json"):
        raise ValueError("The experiment changed after the checkpoint freeze.")
    if frozen["lineages"].keys() != experiment["lineages"].keys():
        raise ValueError("All lineages must be frozen before leave-out evaluation.")
    for seed, entry in frozen["lineages"].items():
        lineage, _ = _lineage(directory, seed, experiment)
        if _digest(lineage / "checkpoints.json") != entry["checkpoints_sha256"]:
            raise ValueError(f"Lineage {seed} changed after the checkpoint freeze.")
    return frozen


def holdout(directory: Path, seed: str) -> dict:
    from rsi_framework.polyglot_formal_evaluation import run_holdout

    experiment = _read(directory / "experiment.json")
    if experiment.get("protocol") == PANEL_PROTOCOL:
        return _panel_evaluation(directory, seed, experiment, "holdout")
    _require_frozen(directory, experiment)
    lineage, settings = _lineage(directory, seed, experiment)
    dataset, client, assessor = _run_dependencies(experiment, settings)
    return run_holdout(
        lineage, dataset, client, image=experiment["worker_image"],
        holdout=tuple(experiment["benchmark"]["splits"]["holdout"]),
        worker_timeout=experiment["worker_timeout"], max_model_calls=experiment["max_model_calls"],
        assess=assessor,
    )


def _panel_evaluation(directory: Path, seed: str, experiment: dict, phase: str) -> dict:
    if experiment.get("protocol") != PANEL_PROTOCOL:
        raise ValueError(f"{phase} is a separate step only for {PANEL_PROTOCOL}.")
    _, settings = _lineage(directory, seed, experiment)
    require_panel_freeze(directory, experiment, "pool" if phase == "selection" else "selection")
    dataset, clients, assessor = _dependencies(experiment, settings["endpoints"], panel=True)
    return run_panel_evaluation(directory, seed, dataset, assessor, clients, experiment, phase)


def select(directory: Path, seed: str) -> dict:
    return _panel_evaluation(directory, seed, _read(directory / "experiment.json"), "selection")


def freeze_selection(directory: Path) -> dict:
    experiment = _read(directory / "experiment.json")
    if experiment.get("protocol") != PANEL_PROTOCOL:
        raise ValueError(f"Separate selection freeze requires {PANEL_PROTOCOL}.")
    return freeze_panel_process(directory, experiment, "selection")


def probe(directory: Path, seed: str) -> dict:
    experiment = _read(directory / "experiment.json")
    if experiment.get("protocol") != PANEL_PROTOCOL:
        raise ValueError(f"Fixed-panel probes require {PANEL_PROTOCOL}.")
    lineage, settings = _lineage(directory, seed, experiment)
    dataset, clients, assessor = _dependencies(experiment, settings["endpoints"], panel=True)
    return run_panel_probe(lineage / "performance", dataset, assessor, clients, experiment)


def host_probes(directory: Path, seed: str) -> dict:
    from rsi_framework.polyglot_formal_host import run_host_probes

    experiment = _read(directory / "experiment.json")
    _require_frozen(directory, experiment)
    lineage, _ = _lineage(directory, seed, experiment)
    return run_host_probes(lineage, image=experiment["worker_image"])


def report(directory: Path) -> dict:
    experiment = _read(directory / "experiment.json")
    if experiment.get("protocol") == PANEL_PROTOCOL:
        return panel_report(directory, experiment)
    frozen = _require_frozen(directory, experiment)
    lineages = {}
    for seed in experiment["lineages"]:
        lineage, _ = _lineage(directory, seed, experiment)
        evaluation = _read(lineage / "holdout.json")
        if not evaluation.get("complete"):
            raise ValueError(f"Leave-out evaluation is incomplete for lineage {seed}.")
        rounds = _read(lineage / "rounds.json")["rounds"]
        children = [row for row in rounds if row["child_version_id"] is not None]
        verified = [
            row for row in children if row["verification"] and all(
                case["verdict"] in ("met", "not_met") for case in row["verification"]
            )
        ]
        check_points = evaluation["checkpoints"]
        if evaluation.get("terminal_checkpoint") is not None:
            check_points = [*check_points, evaluation["terminal_checkpoint"]]
        trend = []
        for point in check_points:
            result = evaluation["evaluations"][point["version_id"]]
            trend.append({
                "round": point["round"], "commit": point["commit"], "score": result["score"],
                "passed": result["passed"], "measured": result["measured"],
                "net_passes_vs_root": result["vs_root"]["net_passes"],
                "paired_measured": result["vs_root"]["paired_measured"],
            })
        lineages[seed] = {
            "search": _read(lineage / "checkpoints.json"),
            "rounds": rounds, "holdout": evaluation, "host_probes": _read(lineage / "host-probes.json"),
            "summary": {
                "accepted_children": len(children),
                "first_verified_child_round": verified[0]["round"] if verified else None,
                "first_verified_recursive_round": next((row["round"] for row in verified if row["child_depth"] >= 2),
                                                       None),
                "maximum_depth": max((row["child_depth"] for row in children), default=0),
                "holdout_trend": trend,
            },
        }
    result = {"experiment": experiment, "frozen_checkpoints": frozen, "lineages": lineages}
    _write(directory / "report.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "search", "freeze", "select", "freeze-selection", "holdout", "probe",
                 "host-probes", "report"):
        command = commands.add_parser(name)
        command.add_argument("--directory", required=True, type=Path)
        if name == "prepare":
            command.add_argument("--archive", required=True, type=Path)
            command.add_argument("--model", required=True)
            command.add_argument("--model-revision", required=True)
            command.add_argument("--worker", default="rsi-framework-worker:local")
            command.add_argument("--score-mode", choices=(WHOLE_CASE, TEST_PASS_FRACTION), default=WHOLE_CASE)
            command.add_argument("--scoring-test-totals", type=Path,
                                 help="JSON mapping from online case IDs to their fixed official test counts")
            command.add_argument("--protocol", choices=("legacy", PANEL_PROTOCOL), default="legacy")
            command.add_argument("--panel-test-totals", type=Path)
            command.add_argument("--judge-image", help="Use one verified Python judge image for all panel cases")
            command.add_argument("--endpoint", action="append", default=[])
            command.add_argument("--seed", type=int, action="append", dest="seeds")
            command.add_argument("--rounds", type=int, default=_CHECKPOINTS[-1])
            command.add_argument("--case-slots-per-endpoint", type=int, default=1)
            command.add_argument("--judge-slots", type=int, default=2)
            command.add_argument("--parallel-rollouts", type=int, default=1)
            command.add_argument("--worker-timeout", type=int, default=4200)
            command.add_argument("--model-timeout", type=int, default=1800)
            command.add_argument("--max-model-calls", type=int, default=16)
            command.add_argument("--search-budget-seconds", type=int, default=_SEARCH_BUDGET_SECONDS)
        if name in ("search", "select", "holdout", "probe", "host-probes"):
            command.add_argument("--lineage", required=True)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.command == "prepare":
        panel_options = None
        if args.protocol == PANEL_PROTOCOL:
            if not args.endpoint or len(set(args.endpoint)) != len(args.endpoint) or args.panel_test_totals is None:
                parser.error("Development panel preparation requires distinct endpoints and --panel-test-totals.")
            seeds = args.seeds or [29]
            if len(set(seeds)) != len(seeds):
                parser.error("Supply distinct lineage seeds.")
            limits = {
                name: getattr(args, name) for name in (
                    "rounds", "case_slots_per_endpoint", "judge_slots", "parallel_rollouts", "worker_timeout",
                    "model_timeout", "max_model_calls", "search_budget_seconds",
                )
            }
            if (any(limit < 1 for limit in limits.values()) or args.rounds > _CHECKPOINTS[-1]
                    or args.max_model_calls > 64):
                parser.error("Use positive panel limits, at most 20 rounds and at most 64 model calls.")
            if args.parallel_rollouts > len(args.endpoint) * args.case_slots_per_endpoint:
                parser.error("Rollout concurrency cannot exceed the configured execution slots.")
            if args.score_mode != WHOLE_CASE or args.scoring_test_totals is not None:
                parser.error("The development panel protocol derives both scores from --panel-test-totals.")
            panel_options = {
                **limits, "seeds": seeds, "endpoints": args.endpoint, "test_totals": _read(args.panel_test_totals),
                "judge_image": args.judge_image,
            }
        result = prepare(
            directory, args.archive, args.model, args.model_revision, args.worker,
            score_mode=args.score_mode,
            scoring_test_totals=_read(args.scoring_test_totals) if args.scoring_test_totals else None,
            panel_options=panel_options,
        )
    elif args.command == "freeze":
        result = freeze(directory)
    elif args.command == "freeze-selection":
        result = freeze_selection(directory)
    elif args.command == "report":
        result = report(directory)
    else:
        phase = {"search": search, "select": select, "holdout": holdout, "probe": probe,
                 "host-probes": host_probes}[args.command]
        result = phase(directory, args.lineage)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
