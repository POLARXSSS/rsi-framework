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
        ("editor", "Browse or change UTF-8 workspace files. Use view, create, str_replace, insert or undo_edit.", {
            "command": "string", "path": "string", "view_range": "array", "file_text": "string",
            "old_str": "string", "new_str": "string", "insert_line": "integer",
        }, ["command", "path"]),
        ("bash", "Run a noninteractive Bash command in the candidate workspace and capture its result.", {
            "command": "string",
        }, ["command"]),
    )
    declarations = []
    for name, description, properties, required in specifications:
        declarations.append({
            "name": name, "description": description, "roles": ["improvement"], "workspace": True,
            "parameters": {
                "type": "object", "properties": {key: {"type": value} for key, value in properties.items()},
                "required": required, "additionalProperties": False,
            },
        })
    sources = {name: Path(__file__).with_name(f"_starter_{name}.py").read_text(encoding="utf-8")
               for name, _, _, _ in specifications}
    return ToolRegistry.from_files(json.dumps({"tools": declarations}), sources)
