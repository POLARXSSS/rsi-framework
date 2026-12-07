"""Materialize the published seed-29 protocol for a local rerun."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

from formal_polyglot import _digest, _image_id, _read, _write
from rsi_framework.polyglot import PolyglotDataset
from rsi_framework.vllm_client import _local_base_url


REFERENCE = Path(__file__).resolve().parents[1] / "experiments/polyglot-write-test-repair20.json"
REFERENCE_SOURCE_COMMIT = "7fe9216ec06e2110a7931f2d29c1da90f77ae6a1"


def _installed_image(reference: str) -> str:
    if not reference or reference.startswith("-") or any(char.isspace() for char in reference):
        raise ValueError("Use a local Docker image name or digest.")
    try:
        return _image_id(reference)
    except subprocess.CalledProcessError as error:
        raise ValueError(f"Docker image is unavailable: {reference}") from error


def prepare(directory: Path, archive: Path, endpoint: str, *, worker_image: str | None = None,
            judge_image: str | None = None) -> Path:
    experiment = _read(REFERENCE)["parameters"]
    benchmark = experiment["benchmark"]
    archive = archive.resolve(strict=True)
    dataset = PolyglotDataset(archive)
    if dataset.manifest(**benchmark["splits"]) != benchmark:
        raise ValueError("The dataset does not match the published experiment.")

    experiment["archive"] = str(archive)
    experiment["lineages"]["29"]["endpoint"] = _local_base_url(endpoint)
    original_worker = experiment["worker_image"]
    experiment["worker_image"] = _installed_image(worker_image if worker_image is not None else original_worker)

    recorded_judges = experiment["assessor_images"]
    if judge_image is None:
        for digest in sorted(set(recorded_judges.values())):
            if _installed_image(digest) != digest:
                raise ValueError(f"Docker resolved an unexpected judge image for {digest}.")
    else:
        digest = _installed_image(judge_image)
        experiment["assessor_images"] = dict.fromkeys(recorded_judges, digest)

    directory.mkdir(parents=True, exist_ok=False)
    _write(directory / "reproduction.json", {
        "reference_source_commit": REFERENCE_SOURCE_COMMIT,
        "reference_manifest_sha256": _digest(REFERENCE),
        "worker_matches_recorded": experiment["worker_image"] == original_worker,
        "judges_match_recorded": experiment["assessor_images"] == recorded_judges,
    })
    path = directory / "experiment.json"
    _write(path, experiment)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True, help="New run directory.")
    parser.add_argument("--archive", type=Path, required=True, help="Pinned Aider Polyglot ZIP.")
    parser.add_argument("--endpoint", required=True, help="Local vLLM endpoint, including /v1.")
    parser.add_argument("--worker-image", help="Local worker image. Defaults to the recorded image ID.")
    parser.add_argument("--judge-image", help="Opt in to one rebuilt Python judge for all cases.")
    args = parser.parse_args()
    try:
        print(prepare(args.directory, args.archive, args.endpoint,
                      worker_image=args.worker_image, judge_image=args.judge_image))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
