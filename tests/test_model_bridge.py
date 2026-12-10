"""Verify that model replies are saved and replayed without a second model call."""

import json
import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from threading import Event
from unittest.mock import Mock

from rsi_framework._docker_worker import _write_json
from rsi_framework.attempt_log import AttemptLog
from rsi_framework.core import TaskRequest
from rsi_framework.docker_runtime import DockerStrategyRuntime
from rsi_framework.git_store import GitVersionStore, StrategySource
from rsi_framework.vllm_client import VLLMClient


_IMAGE = os.environ.get("RSI_TEST_WORKER_IMAGE")


class _Model:
    def __init__(self, log):
        self.calls = []
        self.log = log
        self.pending = None

    def config(self):
        return {"model": "fixture"}

    def chat(self, messages, *, tools=None):
        with self.log._connection() as connection:
            run_id = connection.execute("SELECT run_id FROM task_runs").fetchone()["run_id"]
        (self.pending,) = self.log.task_history_exchanges(run_id)
        self.calls.append((messages, tools))
        return {"message": {"role": "assistant", "content": "fixture reply"}, "usage": {"total_tokens": 7}}


class ModelBridgeFrameTests(unittest.TestCase):
    def test_worker_writes_entire_frame_after_short_write(self):
        class ShortWriter(BytesIO):
            def write(self, data):
                return super().write(data[:65536])

        frame = {"type": "history_query", "method": "model_chat", "params": {"content": "题" * 24_000}}
        stream = ShortWriter()
        _write_json(stream, frame)
        self.assertEqual(stream.getvalue(), json.dumps(frame, ensure_ascii=False).encode() + b"\n")

    def test_worker_fails_when_protocol_write_makes_no_progress(self):
        for count in (0, None):
            with self.subTest(count=count):
                stream = Mock()
                stream.write.return_value = count
                with self.assertRaisesRegex(OSError, "made no progress"):
                    _write_json(stream, {"type": "result", "value": None})
                stream.flush.assert_not_called()

    def test_large_frame_allowance_is_reserved_for_long_model_requests(self):
        runtime = DockerStrategyRuntime(Mock())
        payload = "x" * (1024 * 1024)
        oversized = "x" * (4 * 1024 * 1024)
        for window, frame in (
            (32768, {"type": "history_query", "method": "model_chat", "params": {"content": payload}}),
            (262144, {"type": "history_query", "method": "model_chat", "params": {"content": oversized}}),
            (262144, {"type": "history_query", "method": "read_task_run", "params": {"content": payload}}),
            (262144, {"type": "result", "value": payload}),
        ):
            with self.subTest(window=window, frame_type=frame["type"], method=frame.get("method")):
                history = Mock()
                request = json.dumps({"model": {"context_window": window, "max_calls": None}}).encode()
                reader = BytesIO(json.dumps(frame).encode() + b"\n")
                with self.assertRaisesRegex(ValueError, "exceeded"):
                    runtime._exchange_frames(BytesIO(), reader, request, bytearray(), history, None, None, Event())
                history.reply.assert_not_called()


@unittest.skipUnless(_IMAGE, "Set RSI_TEST_WORKER_IMAGE to the model-enabled Docker worker.")
class ModelBridgeTests(unittest.TestCase):
    def test_records_prompt_and_usage_and_replays_without_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            store = GitVersionStore.initialize(directory / "versions.git")
            task = StrategySource("solver", """
from rsi_framework.model import chat

def solve(value):
    return chat([{"role": "user", "content": value}])["message"]["content"]
""")
            improvement = StrategySource("improver", "def propose(context): return None\n")
            root = store.create_root(task, improvement)
            log = AttemptLog(directory / "attempts.sqlite3")
            model = _Model(log)
            runtime = DockerStrategyRuntime(store, image=_IMAGE, model=model, max_model_calls=1)
            prompt = "prompt " * 10_000
            run = runtime.run_task(root.version, TaskRequest("fixture", "Echo a model reply", prompt), log)
            self.assertEqual(run.observation.output, "fixture reply", run.observation.error)
            (exchange,) = log.task_history_exchanges(run.run_id)
            self.assertEqual(exchange.request["method"], "model_chat")
            self.assertEqual(exchange.request["params"]["messages"][0]["content"], prompt)
            self.assertEqual(model.pending.request, exchange.request)
            self.assertEqual(model.pending.response["type"], "model_pending")
            self.assertEqual(exchange.response["started_at"], model.pending.response["started_at"])
            self.assertEqual(exchange.response["value"]["usage"]["total_tokens"], 7)
            self.assertIn("latency_ms", exchange.response["value"])
            self.assertTrue(runtime.replay_task_run(log, run.run_id).matches)
            self.assertEqual(len(model.calls), 1)


    def test_records_required_tool_calls_and_replays_without_model(self):
        definition = {"type": "function", "function": {
            "name": "read_symbol", "parameters": {"type": "object", "properties": {"symbol": {"type": "string"}}},
        }}
        call = {"id": "call_solver", "type": "function",
                "function": {"name": "read_symbol", "arguments": '{"symbol":"solve"}'}}

        class ToolCallingModel(VLLMClient):
            def __init__(self):
                super().__init__(
                    "http://127.0.0.1:8000/v1", "fixture", max_tokens=256, context_window=512,
                    min_completion_tokens=128, context_margin=16,
                )
                self.requests = []

            def _request(self, route, payload=None, **options):
                self.requests.append((route, payload))
                if route == "tokenize":
                    return {"count": 260, "max_model_len": 512}
                return {"choices": [{"finish_reason": "tool_calls",
                                     "message": {"role": "assistant", "content": None, "tool_calls": [call]}}]}

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            store = GitVersionStore.initialize(directory / "versions.git")
            strategy = StrategySource("solver", f"""
from rsi_framework.model import chat

def solve(question):
    return chat([{{"role": "user", "content": question}}],
                tools=[{definition!r}], max_tokens=192, tool_choice="required")["message"]
""")
            root = store.create_root(strategy, StrategySource("improver", "def propose(context): return None\n"))
            log = AttemptLog(directory / "attempts.sqlite3")
            model = ToolCallingModel()
            runtime = DockerStrategyRuntime(store, image=_IMAGE, model=model, max_model_calls=1)
            run = runtime.run_task(root.version, TaskRequest("fixture", "Read the solver symbol", "prompt"), log)
            self.assertEqual(run.observation.output, {"role": "assistant", "content": None, "tool_calls": [call]},
                             run.observation.error)

            (exchange,) = log.task_history_exchanges(run.run_id)
            self.assertEqual(exchange.request["params"], {
                "messages": [{"role": "user", "content": "prompt"}],
                "tools": [definition], "max_tokens": 192, "tool_choice": "required",
            })
            self.assertEqual(exchange.response["value"]["message"]["tool_calls"], [call])
            self.assertEqual(exchange.response["value"]["context_budget"]["prompt_tokens"], 260)
            self.assertTrue(runtime.replay_task_run(log, run.run_id).matches)
            self.assertEqual([route for route, _ in model.requests], ["tokenize", "chat/completions"])
            self.assertEqual(model.requests[0][1]["tools"], [definition])
            self.assertEqual(model.requests[1][1]["tool_choice"], "required")
            self.assertEqual(model.requests[1][1]["max_tokens"], 192)


    def test_records_budget_refusal_and_replays_the_smaller_retry(self):
        class BudgetedModel(VLLMClient):
            def __init__(self):
                super().__init__(
                    "http://127.0.0.1:8000/v1", "fixture", max_tokens=256, context_window=512,
                    min_completion_tokens=128, context_margin=16,
                )
                self.routes = []

            def _request(self, route, payload=None, **options):
                method = route.rsplit("/", 1)[-1]
                self.routes.append(method)
                if method == "tokenize":
                    tokens = {"over budget": 400, "smaller prompt": 260}
                    return {"count": tokens[payload["messages"][0]["content"]], "max_model_len": 512}
                assert method == "completions" and payload["max_tokens"] == 192
                return {"choices": [{"message": {"role": "assistant", "content": "fit"}}]}

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            store = GitVersionStore.initialize(directory / "versions.git")
            task = StrategySource("solver", """
from rsi_framework.model import ModelContextBudgetError, chat

def solve(value):
    try:
        chat([{"role": "user", "content": "over budget"}])
    except ModelContextBudgetError:
        return chat([{"role": "user", "content": "smaller prompt"}], max_tokens=192)["message"]["content"]
""")
            root = store.create_root(task, StrategySource("improver", "def propose(context): return None\n"))
            log = AttemptLog(directory / "attempts.sqlite3")
            model = BudgetedModel()
            runtime = DockerStrategyRuntime(store, image=_IMAGE, model=model, max_model_calls=None)

            run = runtime.run_task(root.version, TaskRequest("fixture", "Check model budget", "prompt"), log)

            self.assertEqual(run.observation.output, "fit", run.observation.error)
            refused, retried = log.task_history_exchanges(run.run_id)
            self.assertEqual(refused.response["error_kind"], "model_context_budget_error")
            self.assertEqual(refused.response["context_budget"]["prompt_tokens"], 400)
            self.assertEqual(retried.response["value"]["context_budget"]["effective_max_tokens"], 192)
            self.assertEqual(refused.request["params"]["messages"][0]["content"], "over budget")
            self.assertEqual(retried.request["params"]["max_tokens"], 192)
            self.assertEqual(model.routes, ["tokenize", "tokenize", "completions"])
            self.assertTrue(runtime.replay_task_run(log, run.run_id).matches)
            self.assertEqual(model.routes, ["tokenize", "tokenize", "completions"])


    def test_native_context_prompt_over_one_mib_crosses_worker_and_replays(self):
        class NativeContextModel(VLLMClient):
            def __init__(self):
                super().__init__("http://127.0.0.1:8000/v1", "fixture", max_tokens=256,
                                 context_window=262144, min_completion_tokens=128)
                self.routes = []

            def _request(self, route, payload=None, **options):
                self.routes.append(route)
                if route == "tokenize":
                    return {"count": 250000, "max_model_len": 262144}
                return {"choices": [{"message": {"role": "assistant", "content": "fit"}}]}

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            store = GitVersionStore.initialize(directory / "versions.git")
            solver = StrategySource("solver", """
from rsi_framework.model import chat

def solve(size):
    return chat([{"role": "user", "content": "x" * size}])["message"]["content"]
""")
            root = store.create_root(solver, StrategySource("improver", "def propose(context): return None\n"))
            log = AttemptLog(directory / "attempts.sqlite3")
            model = NativeContextModel()
            runtime = DockerStrategyRuntime(store, image=_IMAGE, model=model, max_model_calls=None)
            size = 1024 * 1024 + 64

            run = runtime.run_task(root.version, TaskRequest("fixture", "Cross the old frame limit", size), log)

            self.assertEqual(run.observation.output, "fit", run.observation.error)
            (exchange,) = log.task_history_exchanges(run.run_id)
            self.assertEqual(len(exchange.request["params"]["messages"][0]["content"]), size)
            self.assertTrue(runtime.replay_task_run(log, run.run_id).matches)
            self.assertEqual(model.routes, ["tokenize", "chat/completions"])
