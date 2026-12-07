"""A single solution draft and its checks, isolated inside a task worker."""

from __future__ import annotations

import base64
import json
from codecs import getincrementaldecoder
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

from ._starter_bash import run_command
from .core import JsonValue
from .environment import environment_path
from .tool_output import ToolOutput, read_tool_output

_ROOT = Path("/tmp/rsi-task")
_PAGE = 4096
_MAX_FILE_BYTES = 1024 * 1024
_Record = Callable[[str, dict[str, JsonValue]], None]


def _definition(name, description, properties, required):
    return {"type": "function", "function": {
        "name": name, "description": description, "strict": True,
        "parameters": {"type": "object", "additionalProperties": False,
                       "properties": properties, "required": required},
    }}


_PATH = {"type": "string", "description": "Workspace-relative solution path or a path under checks/."}
_OFFSET = {"type": "integer", "minimum": 0, "description": "Character offset, default 0."}
_TOOLS = (
    _definition("task_read", "Read a draft or a saved self-test. Follow next_offset for later pages.",
                {"path": _PATH, "offset": _OFFSET}, ["path"]),
    _definition("task_write", "Save complete UTF-8 contents of one listed solution file or a self-test under checks/.",
                {"path": _PATH, "content": {"type": "string"}}, ["path", "content"]),
    _definition("task_check", "Run a local Bash check from the task workspace. Use the public task and your own tests. "
                "See exit_code and output_pages. The command stops after 8 seconds.",
                {"command": {"type": "string"}}, ["command"]),
    _definition("task_check_output", "Read another page of a previous check's stdout or stderr.", {
        "check_id": {"type": "integer", "minimum": 1}, "field": {"type": "string", "enum": ["stdout", "stderr"]},
        "offset": _OFFSET,
    }, ["check_id", "field"]),
)


@dataclass(slots=True)
class _CheckStream:
    record: _Record
    check_id: int
    name: str
    capture: ToolOutput
    offset: int = 0
    digest: object = field(default_factory=sha256)
    decoder: object = field(default_factory=lambda: getincrementaldecoder("utf-8")(errors="replace"))

    def write(self, data: bytes) -> None:
        self._record(data, self.decoder.decode(data))
        self.capture.write(data)
        self.offset += len(data)
        self.digest.update(data)

    def finish(self) -> tuple[str, dict | None]:
        tail = self.decoder.decode(b"", final=True)
        if tail:
            self._record(b"", tail)
        return self.capture.finish()

    def _record(self, data: bytes, text: str) -> None:
        self.record("check_output", {
            "check_id": self.check_id, "field": self.name, "offset": self.offset,
            "text_base64": base64.b64encode(data).decode("ascii"), "text": text,
        })


@dataclass(slots=True)
class _TaskWorkspace:
    root: Path
    files: dict[str, str]
    record: _Record
    output_limit: int
    last_valid: dict[str, str] = field(init=False)
    checks: dict[int, dict] = field(default_factory=dict)
    last_check_id: int = 0
    submitted: dict[str, str] | None = None

    def __post_init__(self) -> None:
        self.last_valid = dict(self.files)

    def path(self, location: str) -> Path:
        parts = environment_path(location)
        if location not in self.files and (parts[0] != "checks" or len(parts) < 2):
            raise ValueError("Use a listed solution path or a file under checks/.")
        target = self.root
        for part in parts:
            target /= part
            if target.is_symlink():
                raise ValueError("Task paths cannot contain symbolic links.")
        return target

    def read(self, location: str) -> str:
        target = self.path(location)
        if not target.is_file() or target.stat().st_size > _MAX_FILE_BYTES:
            raise ValueError("A task file must be a regular UTF-8 file no larger than 1 MiB.")
        content = target.read_bytes().decode("utf-8")
        if "\x00" in content:
            raise ValueError("A task file cannot contain NUL bytes.")
        return content

    def write(self, location: str, content: str) -> dict:
        target = self.path(location)
        if not isinstance(content, str) or "\x00" in content:
            raise ValueError("content must be UTF-8 text without NUL bytes.")
        encoded = content.encode("utf-8")
        if len(encoded) > _MAX_FILE_BYTES:
            raise ValueError("A task file cannot exceed 1 MiB.")
        if location in self.files:
            self.require_submittable({**self.last_valid, location: content})
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and not target.is_file():
            raise ValueError("A task write requires a regular file.")
        if target.is_file() and encoded == target.read_bytes():
            return {"path": location, "changed": False}
        target.write_bytes(encoded)
        self.record("file_written", {"path": location, "content": content})
        if location in self.files:
            self.last_valid[location] = content
        return {"path": location, "changed": True}

    def require_submittable(self, files: dict[str, str]) -> None:
        packet = {"type": "result", "value": {"files": files}}
        size = len(json.dumps(packet, ensure_ascii=False).encode("utf-8")) + 1
        if size > self.output_limit:
            raise ValueError(f"The submitted solution files must fit in {self.output_limit} encoded bytes.")

    def sync_solution(self) -> list[str]:
        unavailable = []
        for path in self.files:
            try:
                content = self.read(path)
            except (OSError, ValueError):
                unavailable.append(path)
                continue
            if self.last_valid[path] != content:
                self.record("file_written", {"path": path, "content": content})
                updated = {**self.last_valid, path: content}
                try:
                    self.require_submittable(updated)
                except ValueError:
                    unavailable.append(path)
                    continue
                self.last_valid = updated
        return unavailable

    def check(self, command: str) -> dict:
        if not isinstance(command, str) or not command.strip() or "\x00" in command:
            raise ValueError("command must be a nonempty string without NUL bytes.")
        self.last_check_id += 1
        check_id = self.last_check_id
        self.record("check_started", {"check_id": check_id, "command": command})
        with ToolOutput() as stdout, ToolOutput() as stderr:
            streams = {name: _CheckStream(self.record, check_id, name, capture)
                       for name, capture in (("stdout", stdout), ("stderr", stderr))}
            exit_code, timed_out = run_command(self.root, command, streams)
            result = {"check_id": check_id, "exit_code": exit_code, "timed_out": timed_out}
            pages = {}
            for name, stream in streams.items():
                result[name], page = stream.finish()
                result[f"{name}_bytes"] = stream.offset
                result[f"{name}_sha256"] = stream.digest.hexdigest()
                if page is not None:
                    pages[name] = page
            if pages:
                result["output_pages"] = pages
        self.checks[check_id] = result
        unavailable = self.sync_solution()
        if unavailable:
            result["unavailable_files"] = unavailable
        self.record("check_finished", result)
        return result


_active: ContextVar[_TaskWorkspace | None] = ContextVar("rsi_task_workspace", default=None)


@contextmanager
def install_task_workspace(files: dict[str, str] | None, record: _Record, output_limit: int) -> Iterator[None]:
    if files is None:
        yield
        return
    workspace = _TaskWorkspace(_ROOT, files, record, output_limit)
    _ROOT.mkdir(mode=0o700)
    for location, content in files.items():
        path = workspace.path(location)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode("utf-8"))
    workspace.record("workspace_started", {"files": files})
    token = _active.set(workspace)
    try:
        yield
    finally:
        _active.reset(token)


def task_action_tools() -> tuple[dict, ...]:
    return _TOOLS if _active.get() is not None else ()


def _workspace() -> _TaskWorkspace:
    workspace = _active.get()
    if workspace is None:
        raise RuntimeError("This call has no task workspace.")
    return workspace


def task_action(name: str, arguments: dict) -> dict:
    workspace = _workspace()
    try:
        if name == "task_write" and arguments.keys() == {"path", "content"}:
            return workspace.write(arguments["path"], arguments["content"])
        if name == "task_check" and arguments.keys() == {"command"}:
            return workspace.check(arguments["command"])
        offset = arguments.get("offset", 0)
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a nonnegative integer.")
        if name == "task_read" and "path" in arguments and not arguments.keys() - {"path", "offset"}:
            location = arguments["path"]
            content = workspace.read(location)
            text = content[offset:offset + _PAGE]
            end = offset + len(text)
            workspace.record("file_read", {"path": location, "offset": offset, "characters": len(text)})
            return {"path": location, "text": text, "total_chars": len(content),
                    "next_offset": end if end < len(content) else None}
        if name == "task_check_output" and not arguments.keys() - {"check_id", "field", "offset"}:
            check_id, field = arguments.get("check_id"), arguments.get("field")
            if type(check_id) is not int or check_id not in workspace.checks or field not in ("stdout", "stderr"):
                raise ValueError("Use an existing check_id and field stdout or stderr.")
            result = workspace.checks[check_id]
            page = result.get("output_pages", {}).get(field)
            workspace.record("check_output_read", {"check_id": check_id, "field": field, "offset": offset})
            if page is not None:
                return read_tool_output(page["sha256"], offset, _PAGE)
            return {"text": result[field][offset:], "total_chars": len(result[field]), "next_offset": None}
        raise ValueError("Invalid task tool name or arguments.")
    except (OSError, ValueError) as exc:
        message = str(exc)
        workspace.record("action_error", {"action": name, "error": message})
        return {"error": message}


def task_submission(*, reason: str = "submitted") -> dict:
    """Return the latest complete draft, including a draft that fails its checks."""
    workspace = _workspace()
    unavailable = workspace.sync_solution()
    if unavailable and reason == "submitted":
        raise ValueError(f"Repair these files before submitting: {', '.join(unavailable)}")
    files = dict(workspace.last_valid)
    try:
        workspace.require_submittable(files)
    except ValueError:
        if reason == "submitted":
            raise
        files = {}
    workspace.record("submission", {"files": files, "reason": reason, "recovered_files": unavailable})
    workspace.submitted = files
    return {"files": files}


def record_task_return(value: JsonValue) -> None:
    """Preserve the actual fallback or direct output from a versioned strategy."""
    workspace = _active.get()
    if workspace is not None and (workspace.submitted is None or value != {"files": workspace.submitted}):
        workspace.record("task_returned", {"output": value})
