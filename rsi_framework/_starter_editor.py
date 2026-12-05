"""Editable starter tool for inspecting and modifying candidate workspace files."""

import heapq
import os
from pathlib import Path
import stat
from tempfile import NamedTemporaryFile

from rsi_framework.workspace import remember_edit, undo_edit, workspace_path, workspace_root


_FILE_LIMIT = 1024 * 1024
_VIEW_LIMIT = 12 * 1024
_ENTRY_LIMIT = 100


def _read_file(path):
    if not path.is_file():
        raise ValueError("A regular file is required.")
    with path.open("rb") as file:
        content = file.read(_FILE_LIMIT + 1)
    if len(content) > _FILE_LIMIT:
        raise ValueError("File exceeds the editor size limit.")
    try:
        return content, content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Editor file operations require UTF-8.") from exc


def _view(path, display_path, view_range):
    if path.is_dir():
        if view_range is not None:
            raise ValueError("A view range requires a file.")
        entries = heapq.nsmallest(_ENTRY_LIMIT + 1, path.iterdir(), key=lambda entry: entry.name)
        return {
            "path": display_path,
            "type": "directory",
            "entries": [
                {"name": item.name, "type": _entry_type(item)} for item in entries[:_ENTRY_LIMIT]
            ],
            "truncated": len(entries) > _ENTRY_LIMIT,
        }

    _, text = _read_file(path)
    start, end = 1, -1
    if view_range is not None:
        if not isinstance(view_range, list) or len(view_range) != 2 or any(
            type(number) is not int for number in view_range
        ):
            raise ValueError("view_range must contain two integer line numbers.")
        start, end = view_range
        if start < 1 or (end != -1 and end < start):
            raise ValueError("view_range starts at line 1 and ends at a later line or -1.")
    lines = text.splitlines(keepends=True)
    stop = len(lines) if end == -1 else min(end, len(lines))
    parts = []
    remaining = _VIEW_LIMIT
    next_line = None
    clipped_line = None
    for index in range(start - 1, stop):
        line = lines[index]
        if len(line) > remaining:
            if not parts:
                parts.append(line[:remaining])
                clipped_line = index + 1
                next_line = index + 2 if index + 1 < stop else None
            else:
                next_line = index + 1
            break
        parts.append(line)
        remaining -= len(line)
    return {
        "path": display_path,
        "type": "file",
        "content": "".join(parts),
        "start_line": start,
        "truncated": next_line is not None or clipped_line is not None,
        "next_line": next_line,
        "clipped_line": clipped_line,
    }


def _entry_type(path):
    if path.is_symlink():
        return "symlink"
    if path.is_dir():
        return "directory"
    return "file" if path.is_file() else "other"


def _text(arguments, key):
    value = arguments.get(key)
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string.")
    return value


def _insert(text, line_number, addition):
    lines = text.splitlines(keepends=True)
    if type(line_number) is not int or not 0 <= line_number <= len(lines):
        raise ValueError("insert_line must be between 0 and the number of lines in the file.")
    if not addition:
        return text
    before = "".join(lines[:line_number])
    after = "".join(lines[line_number:])
    newline = "\r\n" if lines and lines[0].endswith("\r\n") else "\n"
    if before and not before.endswith(("\n", "\r")):
        before += newline
    if (after or text.endswith(("\n", "\r"))) and not addition.endswith(("\n", "\r")):
        addition += newline
    return before + addition + after


def _save(path, before, after):
    if len(after) > _FILE_LIMIT:
        raise ValueError("Updated file exceeds the editor size limit.")
    if before == after:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(after)
            file.close()
            if before is None:
                os.link(temporary, path)
            else:
                temporary.chmod(stat.S_IMODE(path.stat().st_mode))
                temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    remember_edit(path, before, after)
    return True


def run(arguments):
    command = _text(arguments, "command")
    path = workspace_path(_text(arguments, "path"))
    display_path = path.relative_to(workspace_root()).as_posix()
    if command == "view":
        return _view(path, display_path, arguments.get("view_range"))
    if command == "undo_edit":
        undo_edit(path)
        return {"path": display_path, "command": command, "changed": True}
    if command == "create":
        if path.exists() or path.is_symlink():
            raise ValueError("The path already exists.")
        before = None
        updated = _text(arguments, "file_text")
    elif command in {"str_replace", "insert"}:
        before, text = _read_file(path)
        if command == "str_replace":
            old_text = _text(arguments, "old_str")
            match = text.find(old_text)
            if not old_text or match == -1 or text.find(old_text, match + 1) != -1:
                raise ValueError("old_str must match exactly one position in the file.")
            updated = text[:match] + _text(arguments, "new_str") + text[match + len(old_text):]
        else:
            updated = _insert(text, arguments.get("insert_line"), _text(arguments, "new_str"))
    else:
        raise ValueError("Unknown editor command.")
    changed = _save(path, before, updated.encode("utf-8"))
    return {"path": display_path, "command": command, "changed": changed}
