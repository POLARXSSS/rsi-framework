"""Launch archived host modules for a fixed probe apart from formal scoring."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .environment import materialize_environment
from .git_store import ArchivedVersion, GitVersionStore
from .polyglot import _run_tests
from .recovery import _claim_file


_FIXTURE = {"task_id": "host-probe", "goal": "Read the supplied public input.", "task_input": {"value": 7}}
_EXPECTED = {
    "task_id": _FIXTURE["task_id"],
    "task_input": _FIXTURE["task_input"],
    "progress_status": "no_matching_run",
}
_PROBE = """
import json
import sys
from pathlib import Path

snapshot = Path("/submission")
sys.path.insert(0, str(snapshot))
from rsi_framework import attempt_log, core, work_orders

for module in (attempt_log, core, work_orders):
    if not Path(module.__file__).resolve().is_relative_to(snapshot / "rsi_framework"):
        raise RuntimeError("The archived module did not load.")

task = core.TaskRequest(**json.loads(sys.argv[1]))
ledger = attempt_log.AttemptLog(Path("/tmp/host-probe.sqlite3"))
order = work_orders.task_work_order(
    ledger, task, experiment_id="host-probe", version_id="a" * 64,
    image_id="sha256:" + "b" * 64, profile="host-probe",
    timeout_seconds=600, max_output_bytes=131072, assessor_id="host-probe", tools=[],
)
print(json.dumps({
    "task_id": order.task.task_id,
    "task_input": order.task.task_input,
    "progress_status": order.progress["status"],
}, allow_nan=False))
"""


def _changed_python(root: ArchivedVersion, version: ArchivedVersion) -> list[str]:
    return sorted(
        path for path in root.environment.keys() | version.environment.keys()
        if path.endswith(".py") and (
            root.environment.get(path) != version.environment.get(path)
            or (path in root.environment_executable) != (path in version.environment_executable)
        )
    )


def _probe_host(image: str, version: ArchivedVersion) -> dict:
    files = {path: content for path, content in version.environment.items() if path.startswith("rsi_framework/")}
    isolated_package = replace(
        version, environment=files, environment_executable=version.environment_executable.intersection(files),
    )
    with TemporaryDirectory(prefix="rsi-formal-host-") as temporary:
        package = materialize_environment(isolated_package, Path(temporary) / "package")
        for path in (package, *package.rglob("*")):
            path.chmod(0o755 if path.is_dir() else 0o444)
        command = ["python", "-I", "-B", "-c", _PROBE, json.dumps(_FIXTURE)]
        try:
            code, output = _run_tests(image, command, package, timeout_seconds=30)
        except subprocess.TimeoutExpired:
            return {"status": "timeout"}
        except (OSError, subprocess.SubprocessError) as error:
            return {"status": "infrastructure_error", "error": type(error).__name__}
    outcome = {"exit_code": code, **output}
    if code == 125:
        return {"status": "infrastructure_error", **outcome}
    if code or output["stdout_truncated"] or output["stderr_truncated"]:
        return {"status": "contract_failed", **outcome}
    try:
        response = json.loads(output["stdout"])
    except (ValueError, RecursionError):
        return {"status": "contract_failed", **outcome}
    return {"status": "contract_passed" if response == _EXPECTED else "contract_failed", **outcome}


def _save(path: Path, report: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_host_probes(directory: Path, *, image: str) -> dict:
    """Test changed archived packages with public inputs and no access to search or judging."""
    directory = Path(directory)
    report_path = directory / "host-probes.json"
    with _claim_file(directory / ".host-probes.lock", "Formal archived host probes"):
        frozen = (directory / "checkpoints.json").read_bytes()
        baseline = json.loads(frozen)["checkpoints"][0]
        store = GitVersionStore(directory / "versions.git")
        root = store.load(baseline["version_id"])
        if baseline["round"] != 0 or baseline["commit"] != root.commit:
            raise ValueError("The frozen round-zero checkpoint does not match the Git root.")
        versions = {}
        for version_id in store.list_version_ids():
            version = store.load(version_id)
            changed = _changed_python(root, version)
            if changed:
                revision = version.version.environment_revision
                _, _, ids = versions.setdefault(revision, (version, changed, []))
                ids.append(version_id)
        protocol = {
            "checkpoints_sha256": hashlib.sha256(frozen).hexdigest(),
            "image": image,
            "scope": "Archived-host startup and public task-work-order contract only",
            "formal_scoring": "Fixed external evaluator with the trusted host",
            "full_candidate_host_performance_measured": False,
        }
        report = {"config": protocol, "probes": [], "complete": False}
        if report_path.exists():
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if report["config"] != protocol:
                raise ValueError("An existing host probe report belongs to a different frozen configuration.")
        recorded = {probe["environment_revision"] for probe in report["probes"]}
        for revision, (version, changed, ids) in versions.items():
            if revision in recorded:
                continue
            report["probes"].append({
                "environment_revision": revision,
                "representative_version_id": version.version.version_id,
                "version_ids": ids,
                "commit": version.commit,
                "changed_python_files": changed,
                **_probe_host(image, version),
            })
            _save(report_path, report)
        report["complete"] = True
        _save(report_path, report)
        return report
