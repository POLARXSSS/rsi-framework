"""Run one shell command inside the current worker's candidate workspace."""

import os
import selectors
import signal
import subprocess
from time import monotonic

from rsi_framework.workspace import workspace_root


_TIMEOUT_SECONDS = 8
_OUTPUT_BYTES = 32 * 1024


def _stop_process_group(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _capture(process):
    output = {"stdout": bytearray(), "stderr": bytearray()}
    truncated = {"stdout": False, "stderr": False}
    deadline = monotonic() + _TIMEOUT_SECONDS
    with selectors.DefaultSelector() as streams:
        streams.register(process.stdout, selectors.EVENT_READ, "stdout")
        streams.register(process.stderr, selectors.EVENT_READ, "stderr")
        while streams.get_map():
            remaining = deadline - monotonic()
            if remaining <= 0:
                return output, truncated, True
            for key, _ in streams.select(min(remaining, 0.1)):
                chunk = os.read(key.fd, 8192)
                if not chunk:
                    streams.unregister(key.fileobj)
                    continue
                stream = key.data
                available = _OUTPUT_BYTES - len(output[stream])
                output[stream].extend(chunk[:available])
                truncated[stream] |= len(chunk) > available
            if process.poll() is not None:
                # Stop commands left in the background from keeping the output pipes open.
                _stop_process_group(process)

    try:
        process.wait(timeout=max(0.0, deadline - monotonic()))
    except subprocess.TimeoutExpired:
        return output, truncated, True
    return output, truncated, False


def run(arguments):
    command = arguments.get("command")
    if not isinstance(command, str) or not command.strip() or "\x00" in command:
        raise ValueError("command must be a nonempty string without NUL bytes.")

    root = workspace_root()
    env = os.environ.copy()
    env.pop("BASH_ENV", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    with subprocess.Popen(
        ["/bin/bash", "--noprofile", "--norc", "-c", command],
        cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, start_new_session=True,
    ) as process:
        try:
            output, truncated, timed_out = _capture(process)
        finally:
            _stop_process_group(process)
        return {
            "exit_code": None if timed_out else process.returncode,
            "stdout": output["stdout"].decode("utf-8", errors="replace"),
            "stderr": output["stderr"].decode("utf-8", errors="replace"),
            "timed_out": timed_out,
            "stdout_truncated": truncated["stdout"],
            "stderr_truncated": truncated["stderr"],
        }
