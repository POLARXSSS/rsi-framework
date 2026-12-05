"""Verify that model replies are saved and replayed without a second model call."""

import os
import tempfile
import unittest
from pathlib import Path

from rsi_framework.attempt_log import AttemptLog
from rsi_framework.core import TaskRequest
from rsi_framework.docker_runtime import DockerStrategyRuntime
from rsi_framework.git_store import GitVersionStore, StrategySource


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
            run = runtime.run_task(root.version, TaskRequest("fixture", "Echo a model reply", "prompt"), log)
            self.assertEqual(run.observation.output, "fixture reply", run.observation.error)
            (exchange,) = log.task_history_exchanges(run.run_id)
            self.assertEqual(exchange.request["method"], "model_chat")
            self.assertEqual(exchange.request["params"]["messages"][0]["content"], "prompt")
            self.assertEqual(model.pending.request, exchange.request)
            self.assertEqual(model.pending.response["type"], "model_pending")
            self.assertEqual(exchange.response["started_at"], model.pending.response["started_at"])
            self.assertEqual(exchange.response["value"]["usage"]["total_tokens"], 7)
            self.assertIn("latency_ms", exchange.response["value"])
            self.assertTrue(runtime.replay_task_run(log, run.run_id).matches)
            self.assertEqual(len(model.calls), 1)
