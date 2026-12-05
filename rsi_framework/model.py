"""Use the experiment's pinned model from an isolated strategy worker."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from .core import JsonValue

_Chat = Callable[[list[dict[str, JsonValue]], list[dict[str, JsonValue]] | None], JsonValue]
_chat: ContextVar[_Chat | None] = ContextVar("rsi_model_chat", default=None)


def chat(
    messages: list[dict[str, JsonValue]], *, tools: list[dict[str, JsonValue]] | None = None,
) -> JsonValue:
    """Return a recorded chat completion. The host controls the model and budget."""
    callback = _chat.get()
    if callback is None:
        raise RuntimeError("This strategy run has no model connection.")
    return callback(messages, tools)


@contextmanager
def _install_model(callback: _Chat | None) -> Iterator[None]:
    token = _chat.set(callback)
    try:
        yield
    finally:
        _chat.reset(token)
