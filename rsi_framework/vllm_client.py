"""A host-side client for an explicitly configured local vLLM server."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from http.client import HTTPException
from ipaddress import ip_address
import json
import math
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .core import JsonValue


class VLLMError(RuntimeError):
    """A vLLM request failed or produced an invalid response."""


class VLLMContextBudgetError(VLLMError):
    """The prompt leaves insufficient room for the required generation."""

    def __init__(self, prompt_tokens: int, context_window: int, min_completion_tokens: int,
                 context_margin: int) -> None:
        self.prompt_tokens = prompt_tokens
        self.context_window = context_window
        self.min_completion_tokens = min_completion_tokens
        self.context_margin = context_margin
        self.available_completion_tokens = context_window - prompt_tokens - context_margin
        self.context_budget = {
            "prompt_tokens": prompt_tokens,
            "context_window": context_window,
            "min_completion_tokens": min_completion_tokens,
            "context_margin": context_margin,
            "available_completion_tokens": self.available_completion_tokens,
        }
        input_budget = context_window - min_completion_tokens - context_margin
        super().__init__(
            f"vLLM prompt has {prompt_tokens} tokens. Reduce it to {input_budget} tokens or fewer "
            f"to reserve {min_completion_tokens} output tokens and a {context_margin}-token margin."
        )


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _local_base_url(url: str) -> str:
    if not isinstance(url, str) or any(character.isspace() or ord(character) < 32 for character in url):
        raise ValueError("vLLM base URL must be a numeric loopback HTTP address ending in /v1.")
    try:
        parts = urlsplit(url)
        host = ip_address(parts.hostname or "")
        port = parts.port
    except ValueError:
        raise ValueError("vLLM base URL must be a numeric loopback HTTP address with an explicit port.") from None
    if (
        parts.scheme != "http" or not host.is_loopback or not port or parts.path not in ("/v1", "/v1/")
        or parts.username is not None or parts.password is not None or "?" in url or "#" in url
        or "%" in parts.netloc
    ):
        raise ValueError("vLLM base URL must be a numeric loopback HTTP address ending in /v1.")
    address = f"[{host}]" if host.version == 6 else str(host)
    return f"http://{address}:{port}/v1"


class VLLMClient:
    """Call the OpenAI-compatible, non-streaming vLLM endpoints on this host."""

    _response_limit = 4 * 1024 * 1024

    def __init__(
        self, base_url: str, model: str, *, timeout_seconds: float | None = 60, max_tokens: int = 2048,
        temperature: float = 0.0, top_p: float | None = None, seed: int | None = None,
        chat_template_kwargs: dict[str, JsonValue] | None = None, api_key: str | None = None,
        model_revision: str | None = None, context_window: int | None = None,
        min_completion_tokens: int = 4096, context_margin: int = 256,
    ) -> None:
        self.base_url = _local_base_url(base_url)
        if not isinstance(model, str) or not model.strip() or model != model.strip():
            raise ValueError("An explicit served vLLM model ID is required.")
        if timeout_seconds is not None:
            if type(timeout_seconds) not in (int, float) or not 0 < timeout_seconds < math.inf:
                raise ValueError("Set a positive finite vLLM timeout_seconds or None.")
            try:
                timeout_seconds = float(timeout_seconds)
            except OverflowError:
                raise ValueError("Set a positive finite vLLM timeout_seconds or None.") from None
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("Set positive vLLM max_tokens.")
        if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
            raise ValueError("vLLM temperature must be between 0 and 2.")
        if top_p is not None and (type(top_p) not in (int, float) or not 0 < top_p <= 1):
            raise ValueError("vLLM top_p must be greater than 0 and at most 1.")
        if seed is not None and (type(seed) is not int or not -(2**63) <= seed < 2**63):
            raise ValueError("vLLM seed must be a signed 64-bit integer.")
        if chat_template_kwargs is not None and not isinstance(chat_template_kwargs, dict):
            raise ValueError("vLLM chat_template_kwargs must be a JSON object.")
        if api_key is not None and (
            not isinstance(api_key, str) or not api_key or any(not 33 <= ord(character) <= 126 for character in api_key)
        ):
            raise ValueError("Invalid vLLM bearer token.")
        self.model = model
        if model_revision is not None and (not isinstance(model_revision, str) or not model_revision.strip()):
            raise ValueError("The model revision must be nonempty text.")
        self.model_revision = model_revision
        if context_window is not None and (type(context_window) is not int or context_window < 1):
            raise ValueError("Set a positive vLLM context_window.")
        if type(min_completion_tokens) is not int or min_completion_tokens < 1:
            raise ValueError("Set positive vLLM min_completion_tokens.")
        if type(context_margin) is not int or context_margin < 0:
            raise ValueError("Set a nonnegative vLLM context_margin.")
        if context_window is not None and context_margin + min(min_completion_tokens, max_tokens) >= context_window:
            raise ValueError("The vLLM window must leave room for the prompt, output reserve and margin.")
        self.timeout_seconds = timeout_seconds
        self.max_tokens = max_tokens
        self.context_window = context_window
        self.min_completion_tokens = min_completion_tokens
        self.context_margin = context_margin
        self._api_key = api_key
        self._sampling: dict[str, JsonValue] = {"max_tokens": max_tokens, "temperature": temperature}
        for name, value in (("top_p", top_p), ("seed", seed), ("chat_template_kwargs", chat_template_kwargs)):
            if value is not None:
                self._sampling[name] = deepcopy(value)
        self._opener = build_opener(ProxyHandler({}), _NoRedirect())

    def config(self) -> dict[str, JsonValue]:
        """Return public request settings for the run record."""
        result = {"base_url": self.base_url, "model": self.model, "timeout_seconds": self.timeout_seconds,
                  **deepcopy(self._sampling)}
        if self.model_revision is not None:
            result["model_revision"] = self.model_revision
        if self.context_window is not None:
            result.update(context_window=self.context_window, min_completion_tokens=self.min_completion_tokens,
                          context_margin=self.context_margin)
        return result

    def list_models(self) -> tuple[str, ...]:
        response = self._request("models")
        data = response.get("data")
        if not isinstance(data, list) or any(
            not isinstance(model, dict) or not isinstance(model.get("id"), str) or not model["id"] for model in data
        ):
            raise VLLMError("vLLM returned an invalid model list.")
        return tuple(model["id"] for model in data)

    def check_model(self) -> None:
        if self.model not in self.list_models():
            raise VLLMError("The configured model is not served by the vLLM endpoint.")

    def chat(self, messages: Sequence[dict[str, JsonValue]], *,
             tools: Sequence[dict[str, JsonValue]] | None = None,
             max_tokens: int | None = None, tool_choice: Literal["required"] | None = None) -> dict[str, JsonValue]:
        if not messages or any(not isinstance(message, dict) for message in messages):
            raise ValueError("Supply a nonempty list of chat message objects.")
        if tool_choice is not None and (tool_choice != "required" or not tools):
            raise ValueError("Only tool_choice='required' with a nonempty tool list is supported.")
        if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 1):
            raise ValueError("Set positive vLLM max_tokens for a chat request.")
        requested = self.max_tokens if max_tokens is None else min(max_tokens, self.max_tokens)
        request: dict[str, JsonValue] = {
            "model": self.model, "messages": list(messages), "stream": False, "n": 1, **self._sampling,
            "max_tokens": requested,
        }
        if tools:
            request.update(tools=list(tools), tool_choice=tool_choice or "auto")
        budget = None
        if self.context_window is not None:
            reserve = min(self.min_completion_tokens, requested) if max_tokens is None else requested
            budget = self._context_budget(request, self.context_window, requested, reserve)
            request["max_tokens"] = budget["effective_max_tokens"]
        response = self._request("chat/completions", request)
        choices = response.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise VLLMError("vLLM returned an invalid chat choice.")
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise VLLMError("vLLM returned an invalid assistant message.")
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise VLLMError("vLLM returned non-text assistant content.")
        result: dict[str, JsonValue] = {"role": "assistant", "content": content}
        reasoning = message.get("reasoning")
        if reasoning is None:
            reasoning = message.get("reasoning_content")
        if reasoning is not None:
            if not isinstance(reasoning, str):
                raise VLLMError("vLLM returned non-text assistant reasoning.")
            result["reasoning"] = reasoning
        tool_calls = message.get("tool_calls")
        if tool_calls is not None:
            if not isinstance(tool_calls, list) or any(not isinstance(call, dict) for call in tool_calls):
                raise VLLMError("vLLM returned invalid tool calls.")
            if tool_calls:
                result["tool_calls"] = tool_calls
        completion = {"message": result, "finish_reason": choice.get("finish_reason"), "usage": response.get("usage"),
                      "id": response.get("id"), "model": response.get("model")}
        if budget is not None:
            completion["context_budget"] = budget
        return completion

    def _context_budget(
        self, request: dict[str, JsonValue], window: int, requested: int, reserve: int,
    ) -> dict[str, int]:
        # Tokenize the exact chat input, including tools and the configured template options.
        # /tokenize accepts the tool definitions, but not the generation-only tool choice.
        tokenize_request = {key: request[key] for key in ("model", "messages", "tools", "chat_template_kwargs")
                            if key in request}
        tokenize_request["add_generation_prompt"] = True
        response = self._request("tokenize", tokenize_request, at_origin=True)
        count = response.get("count")
        served_window = response.get("max_model_len")
        if type(count) is not int or count < 0:
            raise VLLMError("vLLM /tokenize did not return a valid prompt token count.")
        if type(served_window) is not int or served_window < 1:
            raise VLLMError("vLLM /tokenize did not return a valid context window.")
        window = min(window, served_window)
        available = window - count - self.context_margin
        if available < reserve:
            raise VLLMContextBudgetError(count, window, reserve, self.context_margin)
        return {
            "prompt_tokens": count,
            "context_window": window,
            "min_completion_tokens": reserve,
            "context_margin": self.context_margin,
            "available_completion_tokens": available,
            "requested_max_tokens": requested,
            "effective_max_tokens": min(requested, available),
        }

    def _request(
        self, route: str, payload: dict[str, JsonValue] | None = None, *, at_origin: bool = False,
    ) -> dict[str, JsonValue]:
        headers = {"Accept": "application/json"}
        body = None
        if payload is not None:
            try:
                body = json.dumps(payload, allow_nan=False, ensure_ascii=False).encode("utf-8")
            except (ValueError, TypeError, UnicodeError, RecursionError):
                raise ValueError("vLLM request contains values outside JSON.") from None
            headers["Content-Type"] = "application/json"
        if self._api_key is not None:
            headers["Authorization"] = f"Bearer {self._api_key}"
        base_url = self.base_url.removesuffix("/v1") if at_origin else self.base_url
        request = Request(f"{base_url}/{route}", data=body, headers=headers)
        try:
            with self._opener.open(request, timeout=self.timeout_seconds) as response:
                raw = response.read(self._response_limit + 1)
        except HTTPError as exc:
            with exc:
                raise VLLMError(f"vLLM {route} returned HTTP {exc.code}.") from None
        except TimeoutError:
            raise VLLMError(f"vLLM {route} timed out.") from None
        except URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise VLLMError(f"vLLM {route} timed out.") from None
            raise VLLMError(f"Could not reach the vLLM {route} endpoint.") from None
        except (OSError, HTTPException):
            raise VLLMError(f"Could not read the vLLM {route} response.") from None
        if len(raw) > self._response_limit:
            raise VLLMError("vLLM response exceeds the size limit.")
        try:
            decoded = json.loads(raw, parse_constant=_reject_constant, parse_float=_finite_float)
        except (ValueError, RecursionError):
            raise VLLMError("vLLM response is not valid JSON.") from None
        if not isinstance(decoded, dict):
            raise VLLMError("vLLM response must be a JSON object.")
        return decoded


def _reject_constant(_: str) -> None:
    raise ValueError("Non-finite JSON value.")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON value.")
    return number
