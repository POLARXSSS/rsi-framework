"""Editable starter tool for inspecting and modifying candidate workspace files."""

import ast
from hashlib import sha256
import heapq
import io
import keyword
import os
from pathlib import Path
import stat
from tempfile import NamedTemporaryFile
import tokenize
import unicodedata

from rsi_framework.workspace import remember_edit, undo_edit, workspace_path, workspace_root


_FILE_LIMIT = 1024 * 1024
_VIEW_LIMIT = 12 * 1024
_ENTRY_LIMIT = 100
_SYMBOL_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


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
            raise ValueError("Omit view_range when listing a directory.")
        entries = heapq.nsmallest(_ENTRY_LIMIT + 1, path.iterdir(), key=lambda entry: entry.name)
        return {
            "path": display_path,
            "type": "directory",
            "entries": [
                {"name": item.name, "type": _entry_type(item)} for item in entries[:_ENTRY_LIMIT]
            ],
            "truncated": len(entries) > _ENTRY_LIMIT,
        }

    content, text = _read_file(path)
    return {
        **_view_lines(text.splitlines(keepends=True), display_path, view_range),
        "file_sha256": sha256(content).hexdigest(),
    }


def _view_lines(lines, display_path, view_range):
    start, end = 1, -1
    if view_range is not None:
        if not isinstance(view_range, list) or len(view_range) != 2 or any(
            type(number) is not int for number in view_range
        ):
            raise ValueError("Omit view_range to start at line 1, or pass two integers such as [12, -1].")
        start, end = view_range
        if start < 1 or (end != -1 and end < start):
            raise ValueError("view_range start must be at least 1. The inclusive end must be at least start or -1.")
    total_lines = len(lines)
    stop = total_lines if end == -1 else min(end, total_lines)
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
    content = "".join(parts)
    return {
        "path": display_path,
        "type": "file",
        "content": content,
        "content_sha256": sha256(content.encode("utf-8")).hexdigest(),
        "start_line": start,
        "actual_range": [start, start + len(parts) - 1] if parts else None,
        "total_lines": total_lines,
        "eof": stop == total_lines and next_line is None and clipped_line is None,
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


def _find_symbol(text, symbol):
    names = symbol.split(".")
    if any(not name.isidentifier() or keyword.iskeyword(name) for name in names):
        raise ValueError("symbol must be a dot-separated Python function, class or method name.")
    try:
        node = ast.parse(text)
    except SyntaxError as exc:
        raise ValueError(f"Cannot find Python symbols in invalid source: {exc.msg} (line {exc.lineno}).") from exc
    for index, name in enumerate(names):
        normalized = unicodedata.normalize("NFKC", name)
        qualified = ".".join(names[:index + 1])
        matches = [item for item in node.body if isinstance(item, _SYMBOL_TYPES) and item.name == normalized]
        if not matches:
            raise ValueError(f"No Python definition named {qualified!r} here.")
        if len(matches) != 1:
            raise ValueError(f"More than one Python definition matches {qualified!r}.")
        node = matches[0]
    return node


def _symbol_start(node, text):
    if not node.decorator_list:
        return node.lineno
    first = node.decorator_list[0].lineno
    tokens = tokenize.generate_tokens(io.StringIO(text, newline=None).readline)
    # Parenthesized decorators may have their first expression on the next line.
    return max((item.start[0] for item in tokens
                if item.type == tokenize.OP and item.string == "@"
                and item.start[0] <= first and item.start[1] == node.col_offset), default=first)


def _indent_definition(source, indentation):
    if not indentation:
        return source
    literal_lines = set()
    formatted_strings = []
    for item in tokenize.generate_tokens(io.StringIO(source).readline):
        kind = tokenize.tok_name[item.type]
        if kind == "FSTRING_START":
            formatted_strings.append(item.start[0])
        elif kind == "FSTRING_END":
            literal_lines.update(range(formatted_strings.pop() + 1, item.end[0] + 1))
        elif item.type == tokenize.STRING:
            literal_lines.update(range(item.start[0] + 1, item.end[0] + 1))
    # Do not add whitespace inside multiline string values.
    return "\n".join(indentation + line if line and number not in literal_lines else line
                     for number, line in enumerate(source.split("\n"), start=1))


def _replacement_source(source, node, indentation):
    source = io.StringIO(source, newline=None).getvalue().strip("\n")
    wrapped = None
    try:
        body = ast.parse(source).body
    except IndentationError as exc:
        if not indentation:
            raise ValueError("Provide the replacement as a complete unindented Python declaration.") from exc
        wrapped = "if True:\n" + source
        try:
            wrapper = ast.parse(wrapped).body
        except SyntaxError as nested:
            raise ValueError(f"Invalid replacement Python: {nested.msg}.") from nested
        if len(wrapper) != 1 or wrapper[0].orelse:
            raise ValueError("Provide exactly one complete replacement declaration.") from exc
        body = wrapper[0].body
    except SyntaxError as exc:
        raise ValueError(f"Invalid replacement Python: {exc.msg}.") from exc
    if len(body) != 1 or not isinstance(body[0], _SYMBOL_TYPES) or body[0].name != node.name:
        raise ValueError(f"Provide exactly one complete Python definition named {node.name!r}.")
    if wrapped is None:
        return _indent_definition(source, indentation)
    replacement = body[0]
    first_line = wrapped.split("\n")[_symbol_start(replacement, wrapped) - 1]
    if replacement.col_offset != len(indentation) or not first_line.startswith(indentation):
        raise ValueError("Provide the replacement unindented or with the original symbol indentation.")
    return source


def _symbol_operation(command, path, display_path, arguments):
    if path.suffix != ".py":
        raise ValueError("Python symbol operations require a .py file.")
    if not path.is_file():
        raise ValueError(f"{display_path!r} is not a regular file in this candidate workspace.")
    before, text = _read_file(path)
    lines = io.StringIO(text, newline="").readlines()
    symbol = _text(arguments, "symbol")
    node = _find_symbol(text, symbol)
    start = _symbol_start(node, text)
    end = node.end_lineno
    if command == "view_symbol":
        return {
            **_view_lines(lines, display_path, [start, end]),
            "symbol": symbol,
            "end_line": end,
            "file_sha256": sha256(before).hexdigest(),
        }
    indentation = lines[node.lineno - 1][:node.col_offset]
    replacement = _replacement_source(_text(arguments, "new_str"), node, indentation)
    first_line = lines[start - 1]
    newline = "\r\n" if first_line.endswith("\r\n") else "\r" if first_line.endswith("\r") else "\n"
    replacement = replacement.replace("\n", newline)
    if lines[end - 1].endswith(("\n", "\r")):
        replacement += newline
    updated = "".join(lines[:start - 1]) + replacement + "".join(lines[end:])
    try:
        compile(updated, display_path, "exec", dont_inherit=True)
    except SyntaxError as exc:
        raise ValueError(f"Replacement would make {display_path} invalid: {exc.msg} (line {exc.lineno}).") from exc
    changed = _save(path, before, updated.encode("utf-8"))
    return {"path": display_path, "command": command, "symbol": symbol, "changed": changed}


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
    if command in {"view_symbol", "replace_symbol"}:
        return _symbol_operation(command, path, display_path, arguments)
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
