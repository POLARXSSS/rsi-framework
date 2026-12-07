"""Exercise host token checks and ensure chat requests fit the served window."""

import io
import json
import unittest
from unittest.mock import Mock

from rsi_framework.vllm_client import VLLMClient, VLLMContextBudgetError, VLLMError


_MESSAGES = [{"role": "user", "content": "keep this source intact"}]
_TOOLS = [{"type": "function", "function": {"name": "editor", "parameters": {"type": "object"}}}]
_COMPLETION = {"choices": [{"message": {"role": "assistant", "content": "reply"}}]}


def _client(*responses, **options):
    client = VLLMClient("http://127.0.0.1:8000/v1", "fixture", max_tokens=16384, **options)
    client._opener = Mock()
    client._opener.open.side_effect = [io.BytesIO(json.dumps(r).encode()) for r in responses]
    return client


class VLLMContextBudgetTests(unittest.TestCase):
    def test_counts_rendered_input_and_respects_server_window(self):
        client = _client(
            {"count": 20480, "max_model_len": 32768}, _COMPLETION,
            context_window=65536, chat_template_kwargs={"enable_thinking": False},
        )

        result = client.chat(_MESSAGES, tools=_TOOLS)

        token_call, chat_call = [entry.args[0] for entry in client._opener.open.call_args_list]
        self.assertEqual(token_call.full_url, "http://127.0.0.1:8000/tokenize")
        self.assertEqual(json.loads(token_call.data), {
            "model": "fixture", "messages": _MESSAGES, "tools": _TOOLS,
            "chat_template_kwargs": {"enable_thinking": False}, "add_generation_prompt": True,
        })
        self.assertEqual(chat_call.full_url, "http://127.0.0.1:8000/v1/chat/completions")
        self.assertEqual(json.loads(chat_call.data)["messages"], _MESSAGES)
        self.assertEqual(json.loads(chat_call.data)["tool_choice"], "auto")
        self.assertEqual(json.loads(chat_call.data)["max_tokens"], 12032)
        self.assertEqual(result["context_budget"], {
            "prompt_tokens": 20480, "context_window": 32768, "min_completion_tokens": 4096,
            "context_margin": 256, "available_completion_tokens": 12032,
            "requested_max_tokens": 16384, "effective_max_tokens": 12032,
        })

    def test_refuses_a_request_below_the_required_output_reserve(self):
        with self.subTest("default reserve"):
            client = _client({"count": 28417, "max_model_len": 32768}, context_window=32768)
            with self.assertRaises(VLLMContextBudgetError) as caught:
                client.chat(_MESSAGES)
            self.assertEqual(caught.exception.context_budget["available_completion_tokens"], 4095)
            self.assertEqual(caught.exception.min_completion_tokens, 4096)
            self.assertIn("28416 tokens or fewer", str(caught.exception))
            self.assertEqual(client._opener.open.call_count, 1)

        with self.subTest("explicit larger reserve"):
            client = _client({"count": 25000, "max_model_len": 32768}, context_window=32768)
            with self.assertRaises(VLLMContextBudgetError) as caught:
                client.chat(_MESSAGES, max_tokens=8192)
            self.assertEqual(caught.exception.min_completion_tokens, 8192)
            self.assertEqual(client._opener.open.call_count, 1)

    def test_invalid_token_count_never_dispatches_completion(self):
        client = _client({"count": True, "max_model_len": 32768}, context_window=32768)
        with self.assertRaisesRegex(VLLMError, "valid prompt token count"):
            client.chat(_MESSAGES)
        self.assertEqual(client._opener.open.call_count, 1)

    def test_unconfigured_client_keeps_original_request_and_response(self):
        client = _client(_COMPLETION)

        result = client.chat(_MESSAGES)

        client._opener.open.assert_called_once()
        request = client._opener.open.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:8000/v1/chat/completions")
        self.assertEqual(json.loads(request.data)["max_tokens"], 16384)
        self.assertNotIn("context_budget", result)
        self.assertNotIn("context_window", client.config())


class VLLMToolCallingTests(unittest.TestCase):
    def test_required_tools_cross_both_chat_turns_intact(self):
        replacement = "def solve():\n    return '完成'\n" + "# keep all source\n" * 450
        tool_call = {
            "id": "call_editor",
            "type": "function",
            "function": {
                "name": "editor",
                "arguments": json.dumps({
                    "command": "replace_symbol",
                    "path": "task.py",
                    "symbol": "solve",
                    "new_str": replacement,
                }, ensure_ascii=False),
            },
        }
        assistant = {"role": "assistant", "content": None, "tool_calls": [tool_call]}
        completion = {"choices": [{"message": assistant, "finish_reason": "tool_calls"}]}
        tokenize = {"count": 20480, "max_model_len": 32768}
        client = _client(tokenize, completion, tokenize, _COMPLETION, context_window=32768)

        reply = client.chat(_MESSAGES, tools=_TOOLS, tool_choice="required")
        self.assertEqual(reply["message"], assistant)
        self.assertEqual(reply["finish_reason"], "tool_calls")
        self.assertEqual(
            json.loads(reply["message"]["tool_calls"][0]["function"]["arguments"])["new_str"],
            replacement,
        )
        messages = [*_MESSAGES, reply["message"], {
            "role": "tool",
            "tool_call_id": "call_editor",
            "content": json.dumps({"status": "updated", "source": replacement}, ensure_ascii=False),
        }]
        client.chat(messages, tools=_TOOLS, tool_choice="required")

        first_tokenize, first_chat, second_tokenize, second_chat = [
            json.loads(entry.args[0].data) for entry in client._opener.open.call_args_list
        ]
        for request, expected_messages in ((first_tokenize, _MESSAGES), (second_tokenize, messages)):
            self.assertNotIn("tool_choice", request)
            self.assertEqual(request["tools"], _TOOLS)
            self.assertEqual(request["messages"], expected_messages)
        for request, expected_messages in ((first_chat, _MESSAGES), (second_chat, messages)):
            self.assertEqual(request["tool_choice"], "required")
            self.assertEqual(request["tools"], _TOOLS)
            self.assertEqual(request["messages"], expected_messages)
            self.assertEqual(request["max_tokens"], 12032)

    def test_missing_tools_is_rejected_before_tokenizing(self):
        client = _client(context_window=32768)

        for tools in (None, []):
            with self.subTest(tools=tools), self.assertRaisesRegex(ValueError, "nonempty tool list"):
                client.chat(_MESSAGES, tools=tools, tool_choice="required")
        client._opener.open.assert_not_called()

    def test_length_limited_tool_turn_preserves_reply_metadata(self):
        completion = {"choices": [{"message": {"role": "assistant", "content": None},
                                   "finish_reason": "length"}],
                      "usage": {"completion_tokens": 16384}}
        client = _client(completion)

        reply = client.chat(_MESSAGES, tools=_TOOLS, tool_choice="required")

        self.assertEqual(reply["message"], {"role": "assistant", "content": None})
        self.assertEqual(reply["finish_reason"], "length")
        self.assertEqual(reply["usage"], {"completion_tokens": 16384})


class VLLMTimeoutTests(unittest.TestCase):
    def test_explicit_no_timeout_is_used_and_recorded(self):
        client = _client(
            {"data": [{"id": "fixture"}]}, {"count": 20480, "max_model_len": 32768}, _COMPLETION,
            context_window=32768, timeout_seconds=None,
        )

        client.check_model()
        client.chat(_MESSAGES)

        self.assertEqual(
            [request.kwargs["timeout"] for request in client._opener.open.call_args_list],
            [None, None, None],
        )
        self.assertIsNone(json.loads(json.dumps(client.config()))["timeout_seconds"])

    def test_default_and_configured_finite_timeouts_are_used_and_recorded(self):
        for options, expected in [({}, 60.0), ({"timeout_seconds": 1.5}, 1.5)]:
            with self.subTest(options=options):
                client = _client(_COMPLETION, **options)

                client.chat(_MESSAGES)

                self.assertEqual(client._opener.open.call_args.kwargs["timeout"], expected)
                self.assertEqual(client.config()["timeout_seconds"], expected)
