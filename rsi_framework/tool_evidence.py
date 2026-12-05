"""Validate and compare the tool interaction frames reported by a worker."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import zip_longest

from .core import JsonValue
from .tools import _TOOL_EVENT_PREVIEW_BYTES

_SHA256 = re.compile(r"[0-9a-f]{64}")
_CALL_KEYS = {"type", "phase", "id", "tool", "revision"}


@dataclass(frozen=True, slots=True)
class ToolReplayDifference:
    event_index: int
    kind: str
    original: dict[str, JsonValue] | None
    replayed: dict[str, JsonValue] | None


def validate_tool_event(frame: dict[str, JsonValue]) -> None:
    """Check the frame shape and any retained payload before accepting it."""
    if not isinstance(frame, dict) or frame.get("type") != "tool_event":
        raise ValueError("Invalid tool event.")
    phase = frame.get("phase")
    if phase == "limit":
        if frame.keys() != {"type", "phase"}:
            raise ValueError("Invalid tool event limit marker.")
        return

    call_id = frame.get("id")
    if type(call_id) is not int or call_id < 1 or not _is_label(frame.get("tool")):
        raise ValueError("Invalid tool event call identity.")
    revision = frame.get("revision")
    if revision is not None and not _is_sha256(revision):
        raise ValueError("Invalid tool event revision.")
    if phase == "start":
        if frame.keys() != _CALL_KEYS | {"arguments"}:
            raise ValueError("Invalid tool event start fields.")
        _validate_payload(frame["arguments"])
        return

    duration = frame.get("duration_ms")
    if type(duration) is not int or duration < 0:
        raise ValueError("Invalid tool event duration.")
    terminal_keys = _CALL_KEYS | {"duration_ms"}
    if phase == "succeeded" and frame.keys() == terminal_keys | {"result"}:
        _validate_payload(frame["result"])
        return
    if phase == "failed" and frame.keys() == terminal_keys | {"error"}:
        error = frame["error"]
        if not isinstance(error, dict) or error.keys() != {"type", "message"} or not _is_label(error["type"]):
            raise ValueError("Invalid tool event error.")
        _validate_payload(error["message"])
        return
    raise ValueError("Invalid tool event phase or fields.")


def _is_label(value: JsonValue) -> bool:
    if not isinstance(value, str) or not 0 < len(value) <= 128:
        return False
    try:
        value.encode("utf-8")
    except UnicodeError:
        return False
    return True


def _is_sha256(value: JsonValue) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _validate_payload(payload: JsonValue) -> None:
    required = {"sha256", "size_bytes"}
    if not isinstance(payload, dict) or payload.keys() not in (
        required, required | {"value"}, required | {"truncated", "preview"},
    ):
        raise ValueError("Invalid tool event payload.")
    size = payload["size_bytes"]
    if not _is_sha256(payload["sha256"]) or type(size) is not int or size < 0:
        raise ValueError("Invalid tool event payload fingerprint.")
    if "preview" in payload:
        if payload["truncated"] is not True:
            raise ValueError("Invalid tool event payload truncation marker.")
        _validate_preview(payload["preview"], size)
        return
    if "value" not in payload:
        return
    try:
        encoded = _compact_json(payload["value"])
    except (TypeError, ValueError, RecursionError) as error:
        raise ValueError("Invalid tool event payload preview.") from error
    if len(encoded) != size or hashlib.sha256(encoded).hexdigest() != payload["sha256"]:
        raise ValueError("Tool event payload preview disagrees with its fingerprint.")


def _validate_preview(preview: JsonValue, payload_size: int) -> None:
    if not isinstance(preview, dict) or preview.keys() != {"head", "tail"}:
        raise ValueError("Invalid tool event payload preview.")
    retained_size = 0
    for part in preview.values():
        if not isinstance(part, str):
            raise ValueError("Invalid tool event payload preview text.")
        try:
            size = len(part.encode("utf-8"))
        except UnicodeError as error:
            raise ValueError("Invalid tool event payload preview text.") from error
        if not 0 < size <= _TOOL_EVENT_PREVIEW_BYTES:
            raise ValueError("Invalid tool event payload preview size.")
        retained_size += size
    if retained_size >= payload_size:
        raise ValueError("The tool event preview must omit part of the payload.")


def compare_tool_events(
    original: Sequence[dict[str, JsonValue]], replayed: Sequence[dict[str, JsonValue]],
) -> ToolReplayDifference | None:
    """Compare observed event order and content, with duration for inspection only."""
    open_calls: dict[int, tuple[dict[str, JsonValue], ToolReplayDifference]] = {}
    next_call = 1
    limit: ToolReplayDifference | None = None
    for index, (before, after) in enumerate(zip_longest(original, replayed), start=1):
        if before is None:
            return ToolReplayDifference(index, "extra", before, after)
        if after is None:
            return ToolReplayDifference(index, "missing", before, after)
        kind = _event_difference(before, after)
        if kind is not None:
            return ToolReplayDifference(index, kind, before, after)

        incomplete = ToolReplayDifference(index, "incomplete", before, after)
        phase = before["phase"]
        if phase == "limit":
            limit = limit or incomplete
        elif phase == "start":
            call_id = before["id"]
            if call_id != next_call or limit is not None:
                return incomplete
            open_calls[call_id] = before, incomplete
            next_call += 1
        else:
            start = open_calls.pop(before["id"], None)
            if start is None or not _same_call(start[0], before):
                return incomplete
    if open_calls:
        return next(iter(open_calls.values()))[1]
    return limit


def _event_difference(before: dict[str, JsonValue], after: dict[str, JsonValue]) -> str | None:
    phase = before["phase"]
    if phase != after["phase"]:
        if phase in ("succeeded", "failed") and after["phase"] in ("succeeded", "failed") and before["id"] == after["id"]:
            return "status"
        return "order"
    if phase == "limit":
        return None
    for field, kind in (("id", "order"), ("tool", "tool"), ("revision", "revision")):
        if before[field] != after[field]:
            return kind
    if phase == "failed":
        old_error, new_error = before["error"], after["error"]
        if old_error["type"] != new_error["type"] or not _same_payload(old_error["message"], new_error["message"]):
            return "error"
        return None
    field = "arguments" if phase == "start" else "result"
    return None if _same_payload(before[field], after[field]) else field


def _same_call(before: dict[str, JsonValue], after: dict[str, JsonValue]) -> bool:
    return before["tool"] == after["tool"] and before["revision"] == after["revision"]


def _same_payload(before: dict[str, JsonValue], after: dict[str, JsonValue]) -> bool:
    if before["sha256"] != after["sha256"] or before["size_bytes"] != after["size_bytes"]:
        return False
    if "value" in before and "value" in after:
        return _compact_json(before["value"]) == _compact_json(after["value"])
    return True


def _compact_json(value: JsonValue) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
