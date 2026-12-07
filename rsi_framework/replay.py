"""Frozen worker calls and strict playback of recorded history replies."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol

from .core import JsonValue
from .tool_evidence import ToolReplayDifference


@dataclass(frozen=True, slots=True)
class WorkerCall:
    call_id: str
    attempt_id: str
    execution_id: str | None
    phase: str
    version_id: str
    commit: str
    image_id: str
    profile: str
    timeout_seconds: float | None
    max_output_bytes: int
    request_json: str
    status: str
    started_at: str
    finished_at: str | None
    response_json: str | None
    error_type: str | None
    error_message: str | None
    duration_ms: int | None = None


@dataclass(frozen=True, slots=True)
class ReplayComparison:
    call_id: str
    matches: bool
    status: str
    output: JsonValue
    error_type: str | None
    error_message: str | None
    history_replies: int
    trace_matches: bool | None = None
    patch_matches: bool | None = None
    tool_matches: bool | None = None
    tool_difference: ToolReplayDifference | None = None


class HistoryChannel(Protocol):
    def reply(self, request: dict[str, JsonValue]) -> bytes: ...


class ReplayDivergence(ValueError):
    """The rerun diverged from its frozen interaction transcript."""


class RecordedExchange(Protocol):
    @property
    def sequence(self) -> int: ...

    @property
    def request(self) -> dict[str, JsonValue]: ...

    @property
    def response(self) -> dict[str, JsonValue]: ...


class FrozenHistory:
    def __init__(self, exchanges: tuple[RecordedExchange, ...]) -> None:
        self._exchanges = exchanges
        self._consumed = 0
        self.replies = 0

    def reply(self, request: dict[str, JsonValue]) -> bytes:
        number = self._consumed + 1
        if self._consumed == len(self._exchanges):
            raise ReplayDivergence(f"History query {number} was not in the recorded transcript.")
        expected = self._exchanges[self._consumed]
        if expected.sequence != number or _compare_json(expected.request) != _compare_json(request):
            raise ReplayDivergence(f"History query {number} differs from the recorded request.")
        self._consumed += 1
        response = expected.response
        if response.get("type") == "history_rejection":
            raise ValueError(response["error"])
        if response.get("type") == "model_pending":
            raise ReplayDivergence(f"Model request {number} has no saved reply.")
        self.replies += 1
        return ordered_json(response).encode("utf-8") + b"\n"

    def check_complete(self) -> None:
        if self._consumed != len(self._exchanges):
            raise ReplayDivergence(
                f"The worker used {self._consumed} of {len(self._exchanges)} recorded history exchanges."
            )


def ordered_json(value: JsonValue) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _compare_json(value: JsonValue) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)
