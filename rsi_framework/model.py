"""Use the experiment's pinned model from an isolated strategy worker."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal, Protocol

from .core import JsonValue, ModelContextBudgetError as ModelContextBudgetError


class _Chat(Protocol):
    def __call__(
        self, messages: list[dict[str, JsonValue]], tools: list[dict[str, JsonValue]] | None, *,
        max_tokens: int | None = None, tool_choice: Literal["required"] | None = None,
    ) -> JsonValue: ...


_chat: ContextVar[_Chat | None] = ContextVar("rsi_model_chat", default=None)


def chat(
    messages: list[dict[str, JsonValue]], *, tools: list[dict[str, JsonValue]] | None = None,
    max_tokens: int | None = None, tool_choice: Literal["required"] | None = None,
) -> JsonValue:
    """Return a recorded completion, optionally requiring a call to one of the tools."""
    callback = _chat.get()
    if callback is None:
        raise RuntimeError("This strategy run has no model connection.")
    options = {}
    if max_tokens is not None:
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer.")
        options["max_tokens"] = max_tokens
    if tool_choice is not None:
        if tool_choice != "required" or not tools:
            raise ValueError('tool_choice must be "required" with a nonempty tool list.')
        options["tool_choice"] = tool_choice
    return callback(messages, tools, **options)


@contextmanager
def _install_model(callback: _Chat | None) -> Iterator[None]:
    token = _chat.set(callback)
    try:
        yield
    finally:
        _chat.reset(token)
