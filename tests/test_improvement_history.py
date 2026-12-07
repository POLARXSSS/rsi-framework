"""Verify that later improvers can investigate earlier proposal failures."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
import unittest
from unittest.mock import Mock

from rsi_framework.attempt_log import AttemptLog, AttemptStatus
from rsi_framework.core import TaskRequest
from rsi_framework.docker_runtime import DockerStrategyRuntime
from rsi_framework.git_store import GitVersionStore, StrategySource
from rsi_framework.history_service import HistoryService
from rsi_framework.polyglot_strategies import polyglot_strategies
from rsi_framework.starter_tools import starter_tools
from test_polyglot_source_access import _native_reply


_IMAGE = os.environ.get("RSI_TEST_WORKER_IMAGE")
_BAD_REPLY = "not a valid proposal 雪"
_FILE_CONTENT = "begin\n" + "x" * 6396 + "\nend"
_CHECK_READER = dedent('''\

    starter_propose = propose


    def propose(context):
        order = context.work_order
        if order.previous_improvements:
            prior = order.previous_improvements[0]
            assert "read_attempt_evidence" in {tool["name"] for tool in order.tools}
            attempt_id = prior["attempt_id"]

            def read(field, limit):
                page = context.history.read_attempt_evidence(attempt_id, field=field, limit=limit)
                assert page["offset"] == 0 and page["next_offset"] == limit
                rest = context.history.read_attempt_evidence(attempt_id, field=field, offset=limit)
                assert rest["next_offset"] is None
                return json.loads(page["text"] + rest["text"])

            model_calls = read("model", 37)
            assert len(model_calls) == 2
            assert model_calls[-1]["response"]["value"]["message"]["content"] == "not a valid proposal 雪"
            started, succeeded = read("tools", 512)
            assert started["arguments"]["value"]["path"] == "environment/large.txt"
            assert succeeded["result"]["value"]["content"] == "begin\\n" + "x" * 6396 + "\\nend"

        return starter_propose(context)
    ''')


class _Model:
    def __init__(self):
        self.calls = []

    def config(self):
        return {"model": "diagnostic-fixture"}

    def chat(self, messages, *, tools=None, tool_choice=None):
        self.calls.append(messages)
        replies = (
            _native_reply({"action": "editor", "arguments": {"command": "view", "path": "environment/large.txt"}},
                          "view"),
            {"message": {"role": "assistant", "content": _BAD_REPLY}, "finish_reason": "stop"},
            _native_reply({"action": "skip"}, "skip"),
        )
        return {**replies[len(self.calls) - 1], "usage": {"completion_tokens": 7}}



@unittest.skipUnless(_IMAGE, "Set RSI_TEST_WORKER_IMAGE to the model-enabled Docker worker image.")
class ImprovementHistoryWorkerTests(unittest.TestCase):
    def test_unlimited_improver_can_send_conversation_beyond_the_worker_output_budget(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            store = GitVersionStore.initialize(directory / "versions.git")
            _, improver = polyglot_strategies(improve_calls=None)
            pages = (_FILE_CONTENT + "\n") * 9
            root = store.create_root(StrategySource("task", "def solve(value): return value\n"), improver,
                                     tools=starter_tools(), environment={"large.txt": pages.encode("utf-8")})
            log = AttemptLog(directory / "attempts.sqlite3")
            model = Mock()
            model.config.return_value = {"model": "unlimited-fixture"}
            views = [
                _native_reply({"action": "editor", "arguments": {
                    "command": "view", "path": "environment/large.txt", "view_range": [start, start + 2],
                }}, f"read_{index}")
                for index, start in enumerate(range(1, 28, 3))
            ]
            model.chat.side_effect = [*views, _native_reply({"action": "skip"}, "skip")]
            runtime = DockerStrategyRuntime(store, image=_IMAGE, timeout_seconds=30, model=model, max_model_calls=None)
            run = runtime.run_task(root.version, TaskRequest("fixture", "Echo the input", 1), log)

            attempt = runtime.improve_task(log, run.run_id)
            self.assertEqual(attempt.status, AttemptStatus.NO_PROPOSAL, attempt.error_message)
            (call,) = log.worker_calls(attempt.attempt_id)
            exchanges = log.worker_history_exchanges(call.call_id)
            self.assertEqual(len(exchanges), 10)
            self.assertGreater(sum(len(json.dumps(exchange.request).encode("utf-8")) for exchange in exchanges),
                               128 * 1024)
            self.assertIsNone(json.loads(call.request_json)["model"]["max_calls"])
            self.assertTrue(runtime.replay_worker_call(log, call.call_id).matches)
            self.assertEqual(model.chat.call_count, 10)

    def test_later_improver_reads_the_failed_proposal_and_replays_without_the_model(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            store = GitVersionStore.initialize(directory / "versions.git")
            _, starter = polyglot_strategies(improve_calls=2)
            root = store.create_root(
                StrategySource("task", "def solve(value): return value\n"),
                StrategySource(starter.name, starter.source + _CHECK_READER),
                tools=starter_tools(),
                environment={"large.txt": _FILE_CONTENT.encode("utf-8")},
            )
            log = AttemptLog(directory / "attempts.sqlite3")
            model = _Model()
            runtime = DockerStrategyRuntime(store, image=_IMAGE, model=model, max_model_calls=2)
            source_run = runtime.run_task(
                root.version, TaskRequest("fixture", "Echo the input", 1), log, experiment_id="dev",
            )

            first = runtime.improve_task(log, source_run.run_id)
            self.assertEqual(first.status, AttemptStatus.NO_PROPOSAL, first.error_message)
            second = runtime.improve_task(log, source_run.run_id)
            self.assertEqual(second.status, AttemptStatus.NO_PROPOSAL, second.error_message)
            self.assertEqual(len(model.calls), 3)

            prompt = json.loads(model.calls[2][1]["content"])
            (prior,) = prompt["previous_improvements"]
            self.assertEqual(prior["attempt_id"], first.attempt_id)
            self.assertEqual(prior["status"], "no_proposal")
            diagnostics = prior["diagnostics"]
            self.assertEqual(diagnostics["read_with"], "history.read_attempt_evidence")
            reply = diagnostics["latest_model_reply"]
            self.assertEqual(reply["finish_reason"], "stop")
            self.assertEqual(reply["completion_tokens"], 7)
            self.assertEqual(reply["content_tail"], _BAD_REPLY)
            self.assertEqual(diagnostics["latest_tool_event"]["tool"], "editor")
            self.assertEqual(diagnostics["latest_tool_event"]["phase"], "succeeded")

            (call,) = log.worker_calls(second.attempt_id)
            replay = runtime.replay_worker_call(log, call.call_id)
            self.assertTrue(replay.matches, replay)
            self.assertEqual(replay.history_replies, 5)
            self.assertEqual(len(model.calls), 3)


class ImprovementHistoryScopeTests(unittest.TestCase):
    def test_history_hides_other_experiments_and_attempts_running_at_snapshot(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            log = AttemptLog(directory / "attempts.sqlite3")
            version_id = "a" * 64
            other = log.begin(version_id, experiment_id="other")
            log.finish(other, AttemptStatus.NO_PROPOSAL, duration_ms=0)
            pending = log.begin(version_id, experiment_id="dev")
            current = log.begin(version_id, experiment_id="dev")
            frozen = log.snapshot(directory / "frozen.sqlite3")
            log.finish(pending, AttemptStatus.NO_PROPOSAL, duration_ms=0)
            service = HistoryService(log, current, read_log=frozen)

            for sequence, attempt_id in enumerate((other, pending), start=1):
                with self.subTest(attempt_id=attempt_id):
                    response = json.loads(service.reply(_evidence_query(sequence, attempt_id)))
                    self.assertIn("value", response)
                    self.assertIsNone(response["value"])

            run_id = log.begin_task_run(
                TaskRequest("fixture", "Read a task", None), experiment_id="dev", version_id=version_id,
                commit="b" * 40, image_id="sha256:" + "c" * 64, profile="fixture", timeout_seconds=1,
                max_output_bytes=1024, request_json="{}", assessor_id=None, candidate_attempt_id=None,
                baseline_run_id=None,
            )
            task_service = HistoryService(log, None, task_run_id=run_id, read_log=frozen)
            denied = json.loads(task_service.reply(_evidence_query(1, pending)))
            self.assertIn("task role", denied["error"])


def _evidence_query(sequence, attempt_id):
    return {
        "type": "history_query",
        "id": sequence,
        "method": "read_attempt_evidence",
        "params": {"attempt_id": attempt_id, "field": "model"},
    }
