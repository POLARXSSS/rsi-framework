"""Pinned Aider Polyglot task inputs and a host-side Python pilot judge."""

from __future__ import annotations

import hashlib
import io
import json
import re
import subprocess
import time
import uuid
import zipfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from threading import Thread

from .core import TaskRequest
from .effect_evidence import EffectVerdict, TaskAssessment, TaskObservation


POLYGLOT_REVISION = "7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f"
POLYGLOT_ARCHIVE_SHA256 = "98c528e991135c82ff309d297e140dd3f648b9e466785f58d251cf2ef8496203"
POLYGLOT_ARCHIVE_URL = f"https://github.com/Aider-AI/polyglot-benchmark/archive/{POLYGLOT_REVISION}.zip"
POLYGLOT_ASSESSOR_ID = f"polyglot-python-{POLYGLOT_REVISION[:8]}-v1"
POLYGLOT_DEVELOPMENT_ASSESSOR_ID = f"{POLYGLOT_ASSESSOR_ID}-development-diagnostics-v1"
_ROOT = f"polyglot-benchmark-{POLYGLOT_REVISION}"
_META = re.compile(rf"{_ROOT}/([a-z]+)/exercises/practice/([a-z0-9-]+)/[.]meta/config[.]json")
_IMAGE_PREFIX = "dgm-a565fd2-polyglot.eval.x86_64."
_PYTHON = "/opt/miniconda3/envs/testbed/bin/python"
_OUTPUT_LIMIT = 4096
_DIAGNOSTICS_LIMIT = 64 * 1024
_DIAGNOSTIC_RECORDS = 16
_DIAGNOSTICS_NAME = "_rsi_polyglot_diagnostics"
_DIAGNOSTICS_FRAME = b"\x1eRSI_FAILURE_DETAILS "
_TEST_COUNTS = re.compile(r"\b(\d+) (passed|failed|errors?|skipped|xfailed|xpassed|deselected)\b")
_FAILED_TEST = re.compile(r"^(FAILED|ERROR)\s+(\S+)", re.MULTILINE)


def _paths(value: object) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("An exercise must declare at least one file.")
    paths = []
    for name in value:
        if not isinstance(name, str) or not name or "\\" in name or ":" in name or "\0" in name:
            raise ValueError(f"Malformed Polyglot path: {name!r}")
        path = PurePosixPath(name)
        if path.is_absolute() or not path.parts or ".." in path.parts or path.as_posix() != name:
            raise ValueError(f"Malformed Polyglot path: {name!r}")
        paths.append(name)
    if len(set(paths)) != len(paths):
        raise ValueError("The exercise repeats a file path.")
    return tuple(paths)


class PolyglotDataset:
    """Read the exact upstream archive and expose only public files to the worker."""

    def __init__(self, archive: str | Path) -> None:
        self._archive = Path(archive).read_bytes()
        if hashlib.sha256(self._archive).hexdigest() != POLYGLOT_ARCHIVE_SHA256:
            raise ValueError(f"Expected the pinned Polyglot ZIP: {POLYGLOT_ARCHIVE_URL}")
        self._cases: dict[str, tuple[str, str]] = {}
        with self._zip() as dataset:
            for name in dataset.namelist():
                match = _META.fullmatch(name)
                if match is not None:
                    language, exercise = match.groups()
                    self._cases[f"{language}__{exercise}"] = (language, name.removesuffix("/.meta/config.json"))

    def _zip(self) -> zipfile.ZipFile:
        return zipfile.ZipFile(io.BytesIO(self._archive))

    def instance_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._cases))

    def task(self, instance_id: str) -> TaskRequest:
        language, root = self._cases[instance_id]
        with self._zip() as dataset:
            files = json.loads(dataset.read(f"{root}/.meta/config.json"))["files"]
            starter = {name: dataset.read(f"{root}/{name}").decode("utf-8") for name in _paths(files["solution"])}
            docs = sorted(name for name in dataset.namelist() if name.startswith(f"{root}/.docs/")
                          and name.endswith(".md"))
            goal = "\n\n".join(dataset.read(name).decode("utf-8").strip() for name in docs).strip()
            if not goal:
                raise ValueError(f"Polyglot case {instance_id} has no instructions.")
        return TaskRequest(
            f"polyglot:{instance_id}", goal, {"instance_id": instance_id, "language": language, "files": starter},
            rules=("Submit complete source files using exactly the provided solution paths.",),
            output_format='{"files": {"relative_solution_path": "complete source text"}}',
        )

    def manifest(
        self, *, development: tuple[str, ...], scoring: tuple[str, ...], holdout: tuple[str, ...],
    ) -> dict:
        """Record disjoint splits, keeping translations of an exercise on the same side."""
        groups = {"development": list(development), "scoring": list(scoring), "holdout": list(holdout)}
        used: dict[str, str] = {}
        for split, cases in groups.items():
            if len(set(cases)) != len(cases):
                raise ValueError(f"Duplicate cases in Polyglot split {split}.")
            for case in cases:
                if case not in self._cases:
                    raise ValueError(f"Unknown Polyglot case {case!r}.")
                exercise = case.split("__", 1)[1]
                if used.setdefault(exercise, split) != split:
                    raise ValueError(f"Polyglot exercise {exercise!r} occurs in multiple splits.")
        return {
            "dataset": "Aider Polyglot", "revision": POLYGLOT_REVISION, "archive_sha256": POLYGLOT_ARCHIVE_SHA256,
            "archive_url": POLYGLOT_ARCHIVE_URL, "total_available": len(self._cases), "splits": groups,
        }

    def _test_files(self, instance_id: str) -> dict[str, bytes]:
        _, root = self._cases[instance_id]
        with self._zip() as dataset:
            files = json.loads(dataset.read(f"{root}/.meta/config.json"))["files"]
            return {name: dataset.read(f"{root}/{name}") for name in _paths(files["test"])}


class PolyglotPythonAssessor:
    """Run the pinned Python tests in a separate restricted Docker container."""

    def __init__(self, dataset: PolyglotDataset, *, timeout_seconds: int = 20,
                 retain_test_summary: bool = False) -> None:
        if type(timeout_seconds) is not int or timeout_seconds < 1:
            raise ValueError("Polyglot test timeout must be a positive integer.")
        self._dataset = dataset
        self._timeout = timeout_seconds
        self._retain_test_summary = retain_test_summary
        self._image_ids: dict[str, str] = {}

    def __call__(self, task: TaskRequest, observation: TaskObservation) -> TaskAssessment:
        return self._assess(task, observation, development=False)

    def assess_development(self, task: TaskRequest, observation: TaskObservation) -> TaskAssessment:
        """Run the same tests and collect bounded failure details for the development task."""
        return self._assess(task, observation, development=True)

    def _assess(self, task: TaskRequest, observation: TaskObservation, *, development: bool) -> TaskAssessment:
        instance_id = task.task_input["instance_id"]
        evidence = {
            "instance_id": instance_id, "benchmark_revision": POLYGLOT_REVISION,
            "archive_sha256": POLYGLOT_ARCHIVE_SHA256, "image_digest": None, "command": None,
            "candidate_sha256": {}, "test_sha256": {}, "exit_code": None, "elapsed_ms": 0,
            "stdout": "", "stderr": "", "stdout_truncated": False, "stderr_truncated": False,
            "test_counts": {}, "failed_tests": [],
        }
        if development:
            evidence["failure_details"] = []

        def finish(verdict: EffectVerdict, status: str, diagnostic: str) -> TaskAssessment:
            return TaskAssessment(verdict, diagnostic, evidence={"status": status, **evidence})

        official_task = self._dataset.task(instance_id)
        if official_task != task or official_task.task_input["language"] != "python":
            return finish(EffectVerdict.INCONCLUSIVE, "infra", "The judge requires the pinned Python task.")
        if observation.error is not None:
            return finish(EffectVerdict.INCONCLUSIVE, "infra", "The task worker did not return an observation.")
        output = observation.output
        encoded_output = json.dumps(output, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
        evidence["output_sha256"] = hashlib.sha256(encoded_output).hexdigest()
        files = output.get("files") if isinstance(output, dict) and set(output) == {"files"} else None
        if (not isinstance(files, dict) or set(files) != set(official_task.task_input["files"])
                or any(not isinstance(value, str) or "\0" in value for value in files.values())):
            return finish(EffectVerdict.NOT_MET, "invalid", "Submit exactly the specified complete solution files.")
        try:
            submitted = {name: content.encode("utf-8") for name, content in files.items()}
        except UnicodeEncodeError:
            return finish(EffectVerdict.NOT_MET, "invalid", "Solution files must be UTF-8 text.")
        tests = self._dataset._test_files(instance_id)
        if set(submitted) & set(tests):
            return finish(EffectVerdict.INCONCLUSIVE, "infra", "The archive overlaps solution and test paths.")
        evidence["candidate_sha256"] = {name: hashlib.sha256(data).hexdigest() for name, data in submitted.items()}
        evidence["test_sha256"] = {name: hashlib.sha256(data).hexdigest() for name, data in tests.items()}
        image = f"{_IMAGE_PREFIX}{instance_id}:latest"
        started = time.monotonic()
        try:
            digest = self._image_ids.get(image)
            if digest is None:
                # Pin once in this judge process; the result records the actual daemon digest.
                digest = subprocess.check_output(
                    ["docker", "image", "inspect", "--format", "{{.Id}}", image],
                    stderr=subprocess.DEVNULL, text=True, timeout=10,
                ).strip()
                if re.fullmatch(r"sha256:[0-9a-f]{64}", digest) is None:
                    raise ValueError("Docker returned no image digest.")
                self._image_ids[image] = digest
            evidence["image_digest"] = digest
            # Do not relay tracebacks, hidden test source, or pytest-captured candidate output.
            command = [
                "/usr/bin/timeout", "-k", "2", str(self._timeout), _PYTHON, "-B", "-m", "pytest",
                "-q", "--tb=no", "--show-capture=no", "--disable-warnings", "-p", "no:cacheprovider",
            ]
            if development:
                command.extend(("-p", _DIAGNOSTICS_NAME))
            command.extend(("--", *sorted(tests)))
            evidence["command"] = command
            with TemporaryDirectory(prefix="rsi-polyglot-") as directory:
                root = Path(directory)
                root.chmod(0o755)
                for name, data in {**submitted, **tests}.items():
                    path = root / name
                    path.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
                    path.write_bytes(data)
                output_options = {"retain_test_summary": True} if self._retain_test_summary else {}
                code, streams = _run_tests(digest, command, root, self._timeout + 15, development=development,
                                           **output_options)
                details_frame = streams.pop("failure_details_frame", b"")
                summary = streams.pop("stdout_test_summary", None)
                evidence.update(streams)
                evidence["exit_code"] = code
                evidence.update(_test_summary(streams["stdout"], streams["stdout_truncated"]))
                if summary is not None:
                    counts = _test_summary(summary, False)["test_counts"]
                    if counts:
                        evidence.update(test_summary_complete=True, test_counts=counts)
                if development and code in (1, 2):
                    evidence["failure_details"] = _failure_details(details_frame, evidence["failed_tests"])
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            evidence["elapsed_ms"] = round((time.monotonic() - started) * 1000)
            evidence["error_type"] = type(error).__name__
            return finish(EffectVerdict.INCONCLUSIVE, "infra", "Could not run the pinned benchmark test container.")
        evidence["elapsed_ms"] = round((time.monotonic() - started) * 1000)
        if code == 0 and (re.search(r"\b[1-9][0-9]* passed\b", evidence["stdout"])
                          or (evidence.get("test_summary_complete") and evidence["test_counts"].get("passed", 0))):
            return finish(EffectVerdict.MET, "pass", "All pinned tests passed.")
        if code in (1, 2):
            return finish(EffectVerdict.NOT_MET, "fail", "The submitted solution failed the pinned tests.")
        if code == 124:
            return finish(EffectVerdict.NOT_MET, "timeout", "The submitted solution exceeded the test budget.")
        return finish(EffectVerdict.INCONCLUSIVE, "infra", "The test harness did not produce a valid verdict.")


def _test_summary(stdout: str, truncated: bool) -> dict:
    lines = stdout.strip().splitlines()
    counts = {}
    if lines and not truncated:
        for count, outcome in _TEST_COUNTS.findall(lines[-1]):
            counts["error" if outcome == "errors" else outcome] = int(count)
    return {
        "test_counts": counts,
        "failed_tests": [{"status": status.lower(), "id": name} for status, name in _FAILED_TEST.findall(stdout)],
    }


def _failure_details(payload: bytes, failed_tests: list[dict[str, str]]) -> list[dict[str, str]]:
    """Read only known fields for tests already identified in the verdict stream."""
    if not payload or len(payload) > _DIAGNOSTICS_LIMIT:
        return []
    try:
        records = json.loads(payload)
    except (ValueError, RecursionError):
        return []
    if not isinstance(records, list):
        return []

    failed_ids = {item["id"] for item in failed_tests}
    seen: set[str] = set()
    details = []
    for record in records[:_DIAGNOSTIC_RECORDS]:
        if not isinstance(record, dict):
            continue
        test_id, exception_type = record.get("test_id"), record.get("exception_type")
        if (not isinstance(test_id, str) or len(test_id) > 256 or test_id not in failed_ids or test_id in seen
                or not _diagnostic_identifier(exception_type)):
            continue
        detail = {"test_id": test_id, "exception_type": exception_type}
        object_type, attribute = record.get("object_type"), record.get("missing_attribute")
        if exception_type == "AttributeError" and _diagnostic_identifier(object_type) and _diagnostic_identifier(attribute):
            detail.update(object_type=object_type, missing_attribute=attribute)
        details.append(detail)
        seen.add(test_id)
    return details


def _diagnostic_identifier(value: object) -> bool:
    return isinstance(value, str) and len(value) <= 96 and value.isidentifier()


def _run_tests(image: str, command: list[str], directory: Path, timeout_seconds: int, *,
               development: bool = False, retain_test_summary: bool = False) -> tuple[int, dict]:
    name = f"rsi-poly-judge-{uuid.uuid4().hex}"
    arguments = [
        "docker", "run", "--rm", "--name", name, "--pull=never", "--network=none", "--read-only",
        "--user", "65534:65534", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=64",
        "--memory=512m", "--cpus=1", "--log-driver=none", "--tmpfs", "/tmp:rw,noexec,nosuid,size=32m",
        # The cached judge image contains a full exercise copy, including a reference solution.
        "--tmpfs", "/polyglot:ro,nosuid,nodev,noexec,size=1m",
        "--tmpfs", "/testbed:ro,nosuid,nodev,noexec,size=1m",
        "--mount", f"type=bind,source={directory.resolve()},target=/submission,readonly",
        "--workdir", "/submission", "--entrypoint", command[0],
        "--env", "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
    ]
    if development:
        plugin = Path(__file__).with_name("_polyglot_diagnostics.py").resolve()
        arguments.extend((
            "--mount", f"type=bind,source={plugin},target=/rsi-hooks/{_DIAGNOSTICS_NAME}.py,readonly",
            "--env", "PYTHONPATH=/rsi-hooks",
        ))
    arguments.extend((image, *command[1:]))
    buffers = {stream: bytearray() for stream in ("stdout", "stderr")}
    totals = dict.fromkeys(buffers, 0)
    stdout_tail = bytearray()
    details_frame: bytes | None = None

    def drain(stream: str, pipe) -> None:
        nonlocal details_frame
        collect_details = development and stream == "stderr"
        read = pipe.readline if collect_details else pipe.read
        read_size = _DIAGNOSTICS_LIMIT + len(_DIAGNOSTICS_FRAME) + 2 if collect_details else 4096
        while chunk := read(read_size):
            if collect_details:
                ordinary, marker, payload = chunk.partition(_DIAGNOSTICS_FRAME)
                if marker:
                    # Reject a second or incomplete frame.
                    if details_frame is None and payload.endswith(b"\n") and len(payload) <= _DIAGNOSTICS_LIMIT + 1:
                        details_frame = payload[:-1]
                    else:
                        details_frame = b""
                    chunk = ordinary
            totals[stream] += len(chunk)
            remaining = _OUTPUT_LIMIT - len(buffers[stream])
            if remaining:
                buffers[stream].extend(chunk[:remaining])
            if retain_test_summary and stream == "stdout":
                stdout_tail.extend(chunk)
                if len(stdout_tail) > _OUTPUT_LIMIT:
                    del stdout_tail[:-_OUTPUT_LIMIT]

    with subprocess.Popen(arguments, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        readers = [Thread(target=drain, args=(stream, getattr(process, stream))) for stream in buffers]
        for reader in readers:
            reader.start()
        try:
            code = process.wait(timeout=timeout_seconds)
        finally:
            if process.poll() is None:
                try:
                    process.kill()
                    subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, timeout=8, check=False)
                finally:
                    process.wait()
            for reader in readers:
                reader.join()
    streams = {stream: data.decode("utf-8", errors="replace") for stream, data in buffers.items()}
    streams.update({f"{stream}_truncated": count > _OUTPUT_LIMIT for stream, count in totals.items()})
    if retain_test_summary and streams["stdout_truncated"] and stdout_tail.endswith(b"\n"):
        # Discard an initial fragment so only the complete final pytest line can supply counts.
        lines = stdout_tail.splitlines()
        if len(lines) > 1:
            streams["stdout_test_summary"] = lines[-1].decode("utf-8", errors="replace")
    if details_frame is not None:
        streams["failure_details_frame"] = details_frame
    return code, streams
