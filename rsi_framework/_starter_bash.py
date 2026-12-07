"""Run one shell command inside the current worker's candidate workspace."""

import os
import re
import selectors
import signal
import subprocess
from hashlib import sha256
from io import BytesIO
from time import monotonic

from rsi_framework.tool_output import ToolOutput
from rsi_framework.workspace import workspace_path, workspace_root


_TIMEOUT_SECONDS = 8
_DRAIN_SECONDS = 0.1
_READ_FILE_LIMIT = 1024 * 1024
_BARE_PATH = r"[A-Za-z0-9_.][A-Za-z0-9_./-]*"
_CAT_FILE = r"cat[ \t]+(?P<path>" + _BARE_PATH + r")(?:[ \t]+2>[ \t]*/dev/null)?"
_TAIL_LINES = r"tail[ \t]+-(?:n[ \t]*)?(?P<count>[0-9]{1,9})"
_CAT_READ = re.compile(_CAT_FILE)
_CAT_TAIL_READ = re.compile(_CAT_FILE + r"[ \t]*\|[ \t]*" + _TAIL_LINES)
_TAIL_READ = re.compile(_TAIL_LINES + r"[ \t]+(?P<path>" + _BARE_PATH + r")")
_SED_READ = re.compile(r"sed[ \t]+-n[ \t]+'([1-9][0-9]{0,8}),([1-9][0-9]{0,8}|\$)p'[ \t]+(" + _BARE_PATH + r")")


def _stop_process_group(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _read_ready(streams, output, wait):
    for key, _ in streams.select(wait):
        try:
            chunk = os.read(key.fd, 8192)
        except BlockingIOError:
            continue
        if not chunk:
            streams.unregister(key.fileobj)
            continue
        try:
            output[key.data].write(chunk)
        except OSError as error:
            raise RuntimeError(
                f"Could not retain complete Bash {key.data} in temporary worker storage: {error}."
            ) from error


def _drain_after_timeout(streams, output):
    # Include bytes already waiting in the pipes after killing the process.
    # A detached process may still hold a pipe, so bound the drain as well.
    deadline = monotonic() + _DRAIN_SECONDS
    for key in streams.get_map().values():
        os.set_blocking(key.fd, False)
    while streams.get_map():
        remaining = deadline - monotonic()
        if remaining <= 0:
            break
        _read_ready(streams, output, remaining)


def _capture(process, output):
    deadline = monotonic() + _TIMEOUT_SECONDS
    with selectors.DefaultSelector() as streams:
        streams.register(process.stdout, selectors.EVENT_READ, "stdout")
        streams.register(process.stderr, selectors.EVENT_READ, "stderr")
        while streams.get_map():
            remaining = deadline - monotonic()
            if remaining <= 0:
                _stop_process_group(process)
                _drain_after_timeout(streams, output)
                return True
            _read_ready(streams, output, min(remaining, 0.1))
            if process.poll() is not None:
                # Stop commands left in the background from keeping the pipes open.
                _stop_process_group(process)

    try:
        process.wait(timeout=max(0.0, deadline - monotonic()))
    except subprocess.TimeoutExpired:
        return True
    return False


def _file_read(command, stdout):
    """Describe a simple read only after checking its output against the workspace file."""
    command = command.strip(" \t")
    tail_count = None
    span = _SED_READ.fullmatch(command)
    if span:
        start_text, end_text, location = span.groups()
        start = int(start_text)
        end = None if end_text == "$" else int(end_text)
        if end is not None and end < start:
            return None
    else:
        tail = _CAT_TAIL_READ.fullmatch(command) or _TAIL_READ.fullmatch(command)
        read = tail or _CAT_READ.fullmatch(command)
        if read is None:
            return None
        start, end, location = 1, None, read["path"]
        if tail:
            tail_count = int(tail["count"])

    try:
        path = workspace_path(location)
        if not path.is_file():
            return None
        with path.open("rb") as file:
            content = file.read(_READ_FILE_LIMIT + 1)
    except (OSError, ValueError):
        return None
    if len(content) > _READ_FILE_LIMIT:
        return None
    lines = BytesIO(content).readlines()
    total_lines = len(lines)
    if tail_count is not None:
        start = max(1, total_lines - tail_count + 1)
    stop = total_lines if end is None else min(end, total_lines)
    read_bytes = b"".join(lines[start - 1:stop])
    if not stdout.matches(read_bytes):
        return None
    return {
        "path": path.relative_to(workspace_root()).as_posix(),
        "file_sha256": sha256(content).hexdigest(),
        "content_sha256": sha256(read_bytes).hexdigest(),
        "actual_range": [start, stop] if start <= stop else None,
        "total_lines": total_lines,
        "eof": stop == total_lines,
    }


def run_command(root, command, output):
    """Execute a bounded local Bash command with caller-owned stream capture."""
    if not isinstance(command, str) or not command.strip() or "\x00" in command:
        raise ValueError("command must be a nonempty string without NUL bytes.")

    env = os.environ.copy()
    env.pop("BASH_ENV", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    with subprocess.Popen(
        ["/bin/bash", "--noprofile", "--norc", "-c", command],
        cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, start_new_session=True,
    ) as process:
        try:
            timed_out = _capture(process, output)
        finally:
            _stop_process_group(process)
    return (None if timed_out else process.returncode), timed_out


def run(arguments):
    command = arguments.get("command")
    root = workspace_root()
    with ToolOutput() as stdout, ToolOutput() as stderr:
        output = {"stdout": stdout, "stderr": stderr}
        exit_code, timed_out = run_command(root, command, output)
        result = {
            "exit_code": exit_code,
            "timed_out": timed_out,
            "stdout_truncated": False,
            "stderr_truncated": False,
        }
        pages = {}
        for stream, capture in output.items():
            try:
                result[stream], page = capture.finish()
            except OSError as error:
                raise RuntimeError(
                    f"Could not prepare retained Bash {stream} for paging: {error}."
                ) from error
            if page is not None:
                pages[stream] = page
        if pages:
            result["output_pages"] = pages
        if exit_code == 0 and not result["stderr"]:
            reading = _file_read(command, stdout)
            if reading is not None:
                result["file_read"] = reading
        return result
