"""Versioned declarations and in-worker dispatch for registered Python tools."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from time import perf_counter_ns
from types import MappingProxyType, ModuleType

from .core import JsonValue
from .tool_output import _install_tool_outputs

_NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")
_ROLES = ("task", "improvement")
_TYPES = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "object": (dict,),
    "array": (list,),
    "null": (type(None),),
}
_EMPTY_MANIFEST = '{"tools": []}\n'
_TOOL_EVENT_LIMIT = 32
# Leave room for tool metadata and the line ending within the 16 KiB frame.
_TOOL_EVENT_VALUE_BYTES = 12 * 1024
_TOOL_EVENT_PREVIEW_BYTES = 1024
_ToolEventWriter = Callable[[dict[str, JsonValue]], None]


@dataclass(frozen=True, slots=True)
class ToolRegistry:
    """Keep validated declarations and sources together within one version.

    Register or change a tool in the candidate's `tools.json` and
    `tools/<name>.py`. Each manifest entry declares a unique name, description,
    roles, and a flat object parameter schema with optional array and string
    constraints. Its source defines a synchronous
    `run(arguments)` function that returns a JSON value. An archived child's
    tools are loaded when it runs. Its strategy can call a visible tool with
    `call_tool(name, arguments)`.
    """

    manifest_text: str = _EMPTY_MANIFEST
    sources: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    revision: str | None = None

    @classmethod
    def from_files(cls, manifest: str, sources: Mapping[str, str]) -> ToolRegistry:
        try:
            raw = json.loads(manifest, object_pairs_hook=_unique_fields, parse_constant=_reject_constant)
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError(f"Invalid tools.json: {exc}") from exc
        if not isinstance(raw, dict) or raw.keys() != {"tools"} or not isinstance(raw["tools"], list):
            raise ValueError("tools.json must contain a tools array.")

        declarations = {}
        for item in raw["tools"]:
            spec = _validate_declaration(item)
            name = spec["name"]
            if name in declarations:
                raise ValueError(f"Duplicate tool registration: {name}.")
            declarations[name] = spec
        missing = declarations.keys() - sources.keys()
        extra = sources.keys() - declarations.keys()
        if missing:
            raise ValueError(f"Tool source is missing for: {', '.join(sorted(missing))}.")
        if extra:
            raise ValueError(f"Tool source is not registered for: {', '.join(sorted(extra))}.")
        if not declarations:
            return cls()

        names = sorted(declarations)
        source_files = {name: sources[name] for name in names}
        for name, source in source_files.items():
            _validate_implementation(name, source)
        manifest_text = json.dumps(
            {"tools": [declarations[name] for name in names]}, ensure_ascii=False, indent=2, sort_keys=True,
        ) + "\n"
        try:
            manifest_text.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("Tool declarations must be valid UTF-8.") from exc
        encoded = json.dumps([manifest_text, source_files], ensure_ascii=True, separators=(",", ":")).encode("ascii")
        return cls(manifest_text, MappingProxyType(source_files), hashlib.sha256(encoded).hexdigest())

    def catalog(self, role: str) -> list[dict[str, JsonValue]]:
        """Return only declarations visible to the requested role."""
        if role not in _ROLES:
            raise ValueError(f"Unknown tool role: {role}.")
        return [spec for spec in json.loads(self.manifest_text)["tools"] if role in spec["roles"]]

    def payload(self, role: str) -> list[dict[str, JsonValue]]:
        return [{**spec, "source": self.sources[spec["name"]]} for spec in self.catalog(role)]


def _unique_fields(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    fields = {}
    for name, value in pairs:
        if name in fields:
            raise ValueError(f"Duplicate field: {name}.")
        fields[name] = value
    return fields


def _reject_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON number: {value}.")


def _validate_declaration(item: JsonValue) -> dict[str, JsonValue]:
    required = {"name", "description", "roles", "parameters"}
    if not isinstance(item, dict) or not required <= item.keys() <= required | {"workspace"}:
        raise ValueError("A tool needs name, description, roles and parameters fields.")
    name, description, roles = item["name"], item["description"], item["roles"]
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError("Tool names must start with a lowercase letter and contain up to 64 letters, digits or underscores.")
    if not isinstance(description, str) or not description.strip():
        raise ValueError(f"Tool {name} requires a nonempty description.")
    if not isinstance(roles, list) or not roles or any(role not in _ROLES for role in roles):
        raise ValueError(f"Tool {name} must declare task, improvement, or both roles.")
    if len(set(roles)) != len(roles):
        raise ValueError(f"Tool {name} lists the same role twice.")
    declaration = {
        "name": name,
        "description": description,
        "roles": [role for role in _ROLES if role in roles],
        "parameters": _validate_parameters(name, item["parameters"]),
    }
    if "workspace" in item:
        if item["workspace"] is not True or roles != ["improvement"]:
            raise ValueError(f"Tool {name} can request a workspace only for the improvement role.")
        declaration["workspace"] = True
    return declaration


def _validate_parameters(name: str, parameters: JsonValue) -> dict[str, JsonValue]:
    if (not isinstance(parameters, dict) or parameters.get("type") != "object"
            or parameters.keys() - {"type", "properties", "required", "additionalProperties"}):
        raise ValueError(f"Tool {name} parameters must be a flat object schema.")
    properties = parameters.get("properties", {})
    required = parameters.get("required", [])
    additional = parameters.get("additionalProperties", True)
    if not isinstance(properties, dict) or not isinstance(required, list) or type(additional) is not bool:
        raise ValueError(f"Tool {name} has invalid properties, required or additionalProperties.")
    if any(not isinstance(key, str) or key not in properties for key in required) or len(set(required)) != len(required):
        raise ValueError(f"Tool {name} required fields must be unique declared properties.")
    for key, spec in properties.items():
        _validate_property(name, key, spec)
    return {
        "type": "object",
        "properties": properties,
        "required": sorted(required),
        "additionalProperties": additional,
    }


def _validate_property(name: str, key: str, spec: JsonValue) -> None:
    label = f"Tool {name} property {key!r}"
    if (not key or not isinstance(spec, dict)
            or not isinstance(spec.get("type"), str) or spec["type"] not in _TYPES
            or ("description" in spec and not isinstance(spec["description"], str))):
        raise ValueError(f"{label} requires a supported JSON type and an optional string description.")
    kind = spec["type"]
    constraints = {
        "array": {"items", "minItems", "maxItems"},
        "string": {"enum", "minLength"},
    }
    if spec.keys() - {"type", "description"} - constraints.get(kind, set()):
        raise ValueError(f"{label} contains an unsupported constraint for type {kind}.")
    for field in ("minItems", "maxItems", "minLength"):
        if field in spec and (type(spec[field]) is not int or spec[field] < 0):
            raise ValueError(f"{label} {field} must be a nonnegative integer.")
    if "maxItems" in spec and spec.get("minItems", 0) > spec["maxItems"]:
        raise ValueError(f"{label} minItems cannot exceed maxItems.")
    if "items" in spec:
        items = spec["items"]
        if (not isinstance(items, dict) or items.keys() != {"type"}
                or not isinstance(items["type"], str) or items["type"] not in _TYPES):
            raise ValueError(f"{label} items must specify one supported JSON type.")
    if "enum" in spec:
        values = spec["enum"]
        if (not isinstance(values, list) or not values or any(not isinstance(value, str) for value in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"{label} enum must contain one or more unique strings.")


def _validate_implementation(name: str, source: str) -> None:
    filename = f"tools/{name}.py"
    try:
        if not isinstance(source, str):
            raise ValueError("Expected Python source text.")
        source.encode("utf-8")
        tree = ast.parse(source, filename=filename)
        compile(tree, filename, "exec")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid tool implementation {filename}: {exc}") from exc
    entrypoints = [
        statement for statement in tree.body
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)) and statement.name == "run"
    ]
    if len(entrypoints) == 1 and isinstance(entrypoints[0], ast.FunctionDef):
        arguments = entrypoints[0].args
        if len(arguments.posonlyargs) + len(arguments.args) == 1 and not (
            arguments.vararg or arguments.kwarg or arguments.kwonlyargs
        ):
            return
    raise ValueError(f"Tool {filename} needs one top-level synchronous run(arguments) function.")


class _ToolRuntime:
    def __init__(self, payload: list[dict[str, JsonValue]], writer: _ToolEventWriter | None) -> None:
        self.declarations = {
            item["name"]: {key: value for key, value in item.items() if key != "source"}
            for item in payload
        }
        self.sources = {item["name"]: item["source"] for item in payload}
        self.modules: dict[str, ModuleType] = {}
        self.events = _ToolEvents(self, writer) if writer is not None else None

    def load(self, name: str) -> ModuleType:
        if name in self.modules:
            return self.modules[name]
        filename = f"tools/{name}.py"
        module = ModuleType(f"rsi_version_tool_{name}")
        module.__file__ = filename
        sys.modules[module.__name__] = module
        self.modules[name] = module
        try:
            exec(compile(self.sources[name], filename, "exec"), module.__dict__)
        except BaseException:
            self.modules.pop(name, None)
            sys.modules.pop(module.__name__, None)
            raise
        return module


class _ToolEvents:
    def __init__(self, runtime: _ToolRuntime, writer: _ToolEventWriter) -> None:
        self.runtime = runtime
        self.write = writer
        self.started = 0
        self.limit_reported = False
        self.revisions: dict[str, str] = {}

    def start(self, name: str, arguments: JsonValue) -> dict[str, JsonValue] | None:
        if self.started >= _TOOL_EVENT_LIMIT:
            if not self.limit_reported:
                self.write({"type": "tool_event", "phase": "limit"})
                self.limit_reported = True
            return None
        requested = str.__str__(name) if isinstance(name, str) else f"<{type(name).__name__}>"
        revision = None
        if isinstance(name, str) and requested in self.runtime.declarations:
            if requested not in self.revisions:
                encoded = json.dumps(
                    [self.runtime.declarations[requested], self.runtime.sources[requested]],
                    ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"),
                ).encode("utf-8")
                self.revisions[requested] = hashlib.sha256(encoded).hexdigest()
            revision = self.revisions[requested]
        self.started += 1
        call = {
            "type": "tool_event", "id": self.started, "tool": _event_label(requested), "revision": revision,
        }
        self.write({**call, "phase": "start", "arguments": _describe_data(arguments)})
        return call


def _event_label(value: str) -> str:
    encoded = value.encode("utf-8", errors="backslashreplace")
    text = encoded.decode("utf-8")
    if len(text) > 128:
        return text[:63] + "#" + hashlib.sha256(encoded).hexdigest()
    return text or "<empty>"


def _describe_data(value: JsonValue) -> dict[str, JsonValue]:
    """Record bounded evidence and fingerprint the complete ordered JSON."""
    try:
        _ensure_json(value)
        encoded = _encode_tool_data(value)
    except (ValueError, TypeError, RecursionError):
        encoded = _encode_tool_data({"invalid_json_type": _event_label(type(value).__name__)})
    descriptor = {"sha256": hashlib.sha256(encoded).hexdigest(), "size_bytes": len(encoded)}
    if len(encoded) <= _TOOL_EVENT_VALUE_BYTES:
        retained = json.loads(encoded)
        # The worker adds spaces between JSON fields and array entries on the wire.
        wire_value = json.dumps(retained, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(wire_value) <= _TOOL_EVENT_VALUE_BYTES:
            descriptor["value"] = retained
            return descriptor
    descriptor["truncated"] = True
    descriptor["preview"] = {
        "head": encoded[:_TOOL_EVENT_PREVIEW_BYTES].decode("utf-8", errors="ignore"),
        "tail": encoded[-_TOOL_EVENT_PREVIEW_BYTES:].decode("utf-8", errors="ignore"),
    }
    return descriptor


def _encode_tool_data(value: JsonValue) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


_active_tools: ContextVar[_ToolRuntime | None] = ContextVar("rsi_active_tools", default=None)


@contextmanager
def _install_tools(
    payload: list[dict[str, JsonValue]], *, record_tool_events: _ToolEventWriter | None = None,
) -> Iterator[None]:
    runtime = _ToolRuntime(payload, record_tool_events)
    token = _active_tools.set(runtime)
    try:
        with _install_tool_outputs():
            yield
    finally:
        _active_tools.reset(token)
        for module in runtime.modules.values():
            if sys.modules.get(module.__name__) is module:
                del sys.modules[module.__name__]


def list_tools() -> list[dict[str, JsonValue]]:
    """List the registered tools visible to the current worker role."""
    runtime = _active_tools.get()
    return deepcopy(list(runtime.declarations.values())) if runtime is not None else []


def call_tool(name: str, arguments: dict[str, JsonValue]) -> JsonValue:
    """Call a registered tool within the current sandbox."""
    runtime = _active_tools.get()
    events = runtime.events if runtime is not None else None
    if events is None or (call := events.start(name, arguments)) is None:
        return _call_registered_tool(runtime, name, arguments)

    started = perf_counter_ns()
    try:
        result = _call_registered_tool(runtime, name, arguments)
    except BaseException as error:
        duration = (perf_counter_ns() - started) // 1_000_000
        try:
            message = str(error)
        except BaseException:
            message = "<unprintable error>"
        events.write({
            **call, "phase": "failed", "duration_ms": duration, "error": {
                "type": _event_label(type(error).__name__), "message": _describe_data(message),
            },
        })
        raise
    duration = (perf_counter_ns() - started) // 1_000_000
    events.write({**call, "phase": "succeeded", "duration_ms": duration, "result": _describe_data(result)})
    return result


def _call_registered_tool(
    runtime: _ToolRuntime | None, name: str, arguments: dict[str, JsonValue],
) -> JsonValue:
    if runtime is None or not isinstance(name, str) or name not in runtime.declarations:
        raise KeyError(f"Tool is not available: {name}.")
    if not isinstance(arguments, dict):
        raise ValueError(f"Tool {name} arguments must be a JSON object.")
    schema = runtime.declarations[name]["parameters"]
    _check_arguments(name, arguments, schema)
    copied_arguments = _copy_json(arguments, f"Tool {name} arguments")
    run = getattr(runtime.load(name), "run", None)
    if not callable(run):
        raise ValueError(f"Tool {name} has no callable run function.")
    return _copy_json(run(copied_arguments), f"Tool {name} result")


def _check_arguments(name: str, arguments: dict[str, JsonValue], schema: dict[str, JsonValue]) -> None:
    properties = schema["properties"]
    required = set(schema["required"])
    if required - arguments.keys():
        raise ValueError(f"Tool {name} is missing required arguments: {', '.join(sorted(required - arguments.keys()))}.")
    for field, value in arguments.items():
        if not isinstance(field, str):
            raise ValueError(f"Tool {name} argument names must be strings.")
        if field in properties:
            _check_property(name, field, value, properties[field])
        elif not schema["additionalProperties"]:
            raise ValueError(f"Tool {name} has no argument named {field}.")


def _check_property(name: str, field: str, value: JsonValue, spec: dict[str, JsonValue]) -> None:
    kind = spec["type"]
    if type(value) not in _TYPES[kind]:
        problem = f"must have type {kind}"
    elif "minLength" in spec and len(value) < spec["minLength"]:
        problem = f"must have a length of at least {spec['minLength']}"
    elif "enum" in spec and value not in spec["enum"]:
        problem = f"must be one of {', '.join(repr(option) for option in spec['enum'])}"
    elif "minItems" in spec and len(value) < spec["minItems"]:
        problem = f"must contain at least {spec['minItems']} items"
    elif "maxItems" in spec and len(value) > spec["maxItems"]:
        problem = f"must contain at most {spec['maxItems']} items"
    elif "items" in spec and any(type(item) not in _TYPES[spec["items"]["type"]] for item in value):
        problem = f"must contain only items of type {spec['items']['type']}"
    else:
        return
    message = f"Tool {name} argument {field} {problem}."
    if hint := spec.get("description"):
        message += f" {hint}"
    raise ValueError(message)


def _copy_json(value: JsonValue, label: str) -> JsonValue:
    try:
        _ensure_json(value)
        return deepcopy(value)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{label} must be valid JSON data.") from exc


def _ensure_json(value: JsonValue) -> None:
    if type(value) is list:
        for item in value:
            _ensure_json(item)
    elif type(value) is dict:
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("JSON object keys must be strings.")
            key.encode("utf-8")
            _ensure_json(item)
    elif type(value) is str:
        value.encode("utf-8")
    elif type(value) not in (int, bool, float, type(None)):
        raise ValueError("Unsupported JSON data.")
    elif type(value) is float and not math.isfinite(value):
        raise ValueError("JSON numbers must be finite.")
