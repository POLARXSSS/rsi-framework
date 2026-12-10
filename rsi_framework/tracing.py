"""Report optional step observations from inside a strategy."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter_ns

from .core import JsonValue

_MAX_FRAME_BYTES = 8192
_MAX_STEPS = 32
_MAX_NAME_LENGTH = 128


class _TraceWriter:
    """Keep each step within the worker's trace limits."""

    def __init__(self, write_frame: Callable[[bytes], None]) -> None:
        self.write_frame = write_frame
        self.steps = 0

    def start(self, name: str, details: JsonValue) -> int | None:
        if self.steps >= _MAX_STEPS:
            return None
        self.steps += 1
        self.emit(self.steps, name, "start", details)
        return self.steps

    def emit(
        self,
        step: int,
        name: str,
        phase: str,
        data: JsonValue,
        duration_ms: int | None = None,
    ) -> None:
        frame: dict[str, JsonValue] = {
            "type": "trace_event",
            "id": step,
            "name": name,
            "phase": phase,
            "data": data,
        }
        if duration_ms is not None:
            frame["duration_ms"] = duration_ms
        try:
            line = _encode(frame)
        except Exception:
            # A strategy can provide a custom mapping with failing JSON serialization.
            frame["data"] = {"data_omitted": "invalid_json"}
            line = _encode(frame)
        if len(line) > _MAX_FRAME_BYTES:
            frame["data"] = {"data_omitted": "frame_limit"}
            line = _encode(frame)
        try:
            self.write_frame(line)
        except OSError:
            # The caller's step or exception does not depend on trace delivery.
            pass


_trace_writer: ContextVar[_TraceWriter | None] = ContextVar("rsi_trace_writer", default=None)


@contextmanager
def _capture_steps(write_frame: Callable[[bytes], None] | None) -> Iterator[None]:
    token = _trace_writer.set(_TraceWriter(write_frame) if write_frame is not None else None)
    try:
        yield
    finally:
        _trace_writer.reset(token)


@contextmanager
def trace_step(name: str, details: JsonValue = None) -> Iterator[dict[str, JsonValue]]:
    """Report a named step and yield a dictionary for its optional outputs."""
    tracer = _trace_writer.get()
    output: dict[str, JsonValue] = {}
    if tracer is None or not isinstance(name, str) or not name.strip() or len(name) > _MAX_NAME_LENGTH:
        yield output
        return
    step = tracer.start(name, details)
    if step is None:
        yield output
        return

    started = perf_counter_ns()
    try:
        yield output
    except BaseException as exc:
        duration = (perf_counter_ns() - started) // 1_000_000
        tracer.emit(step, name, "error", {"error_type": type(exc).__name__, "output": output}, duration)
        raise
    else:
        duration = (perf_counter_ns() - started) // 1_000_000
        tracer.emit(step, name, "end", output, duration)


def _encode(frame: dict[str, JsonValue]) -> bytes:
    return json.dumps(frame, allow_nan=False, ensure_ascii=True).encode("utf-8") + b"\n"
