"""An opt-in versioned pair of development tools for a root version."""

import json
from pathlib import Path

from .tools import ToolRegistry


def starter_tools() -> ToolRegistry:
    """Return the initial editor and Bash tools for the improvement role.

    For subsequent versions, edit the workspace's `tools.json` and the matching
    `tools/<name>.py` files. See `ToolRegistry` for the declaration contract.
    """
    specifications = (
        ("editor", (
            "Browse or change UTF-8 candidate workspace files. Prefer view_symbol for a Python definition. "
            "For view, omit view_range to list a directory or read the first page of a file. "
            "If a file view returns next_line=N, use view_range=[N,-1] for the next page. "
            "For a paged view_symbol result, continue with view_range=[next_line,end_line]."
        ), {
            "command": {
                "type": "string",
                "enum": ["view", "view_symbol", "replace_symbol", "create", "str_replace", "insert", "undo_edit"],
            },
            "path": {"type": "string", "description": "A path relative to the candidate workspace."},
            "view_range": {
                "type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2,
                "description": (
                    "Only for view on a file. Omit view_range to start at line 1. "
                    "Pass [start, end] with one-based inclusive line numbers or end=-1 through EOF. "
                    "To continue a paged file view, pass [next_line,-1]."
                ),
            },
            "symbol": {
                "type": "string",
                "description": "Required for view_symbol and replace_symbol on a .py file. "
                               "Use a function, class or dot-qualified method name.",
            },
            "file_text": {"type": "string", "description": "Required for create. Contains the entire new file."},
            "old_str": {
                "type": "string", "minLength": 1,
                "description": "Required for str_replace. Must match exactly one position in the file.",
            },
            "new_str": {
                "type": "string",
                "description": (
                    "Required for str_replace, insert and replace_symbol. "
                    "For replace_symbol, provide the complete replacement definition with the same name."
                ),
            },
            "insert_line": {
                "type": "integer",
                "description": "Required for insert. Insert after this line. Use 0 to insert before the first line.",
            },
        }, ["command", "path"]),
        ("bash", (
            "Run a noninteractive Bash command from the candidate workspace. The command must be nonblank and "
            "contain no NUL bytes. The timeout is 8 seconds. exit_code is null after a timeout. "
            "Each stream starts with a page of up to 4096 characters. When output_pages lists a stream, "
            "use the evidence-reading tool with the returned evidence ID, the stream name as field, and "
            "its next_offset. The remaining captured bytes are kept in temporary worker storage."
        ), {
            "command": {"type": "string", "minLength": 1},
        }, ["command"]),
    )
    declarations = []
    for name, description, properties, required in specifications:
        declarations.append({
            "name": name, "description": description, "roles": ["improvement"], "workspace": True,
            "parameters": {
                "type": "object", "properties": properties, "required": required, "additionalProperties": False,
            },
        })
    sources = {name: Path(__file__).with_name(f"_starter_{name}.py").read_text(encoding="utf-8")
               for name, _, _, _ in specifications}
    return ToolRegistry.from_files(json.dumps({"tools": declarations}), sources)
