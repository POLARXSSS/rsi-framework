"""Exercise one solver's revisions and the improver's durable task history."""

import base64
import json
import os
from pathlib import Path
from shlex import quote
from tempfile import TemporaryDirectory
import unittest

from rsi_framework.attempt_log import AttemptLog, AttemptStatus
from rsi_framework.core import TaskRequest
from rsi_framework.docker_runtime import DockerStrategyRuntime
from rsi_framework.effect_evidence import EffectVerdict, TaskAssessment
from rsi_framework.git_store import GitVersionStore
from rsi_framework.polyglot_strategies import polyglot_strategies
from rsi_framework.starter_tools import starter_tools


_IMAGE = os.environ.get("RSI_TEST_WORKER_IMAGE")
_PATH = "answer.py"
_DRAFT = "def answer():\n    return 6\n"
_REPAIRED = "def answer():\n    return 7\n"
_CHECK_OUTPUT = b"x" * 36_000 + b"follow-up evidence after 32 KiB\n"
_LONG_REPLY_FIELD = "r" * 150_000
_HIDDEN_RESULT = "An independent fixture still rejects the answer."
_CHECK = "python -c " + quote(
    "from answer import answer; print('x' * 36000 + 'follow-up evidence after 32 KiB'); assert answer() == 7"
)


def _reply(name, arguments, call_id):
    return {
        "message": {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "type": "function",
                "id": call_id,
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }],
        },
        "finish_reason": "tool_calls",
    }


def _tool_result(request):
    messages, _tools = request
    return json.loads(messages[-1]["content"])


class _Model:
    def __init__(self, test):
        self.test = test
        self.calls = 0
        self.script = self._actions()
        next(self.script)

    def config(self):
        return {"model": "task-trajectory-fixture"}

    def chat(self, messages, *, tools=None, tool_choice=None, max_tokens=None):
        self.calls += 1
        name, arguments = self.script.send((messages, tools))
        self.test.assertIn(name, {definition["function"]["name"] for definition in tools})
        reply = _reply(name, arguments, f"call-{self.calls}")
        if self.calls == 1:
            reply["fixture_output"] = _LONG_REPLY_FIELD
        return reply

    def _actions(self):
        request = yield
        self.test.assertNotIn(_HIDDEN_RESULT, json.dumps(request[0]))
        yield "task_write", {"path": _PATH, "content": _DRAFT}
        failed = _tool_result((yield "task_check", {"command": _CHECK}))
        self.test.assertEqual(failed["exit_code"], 1)
        self.test.assertEqual(failed["stdout_bytes"], len(_CHECK_OUTPUT))
        self.test.assertNotIn("follow-up evidence", failed["stdout"])

        yield "task_write", {"path": _PATH, "content": _REPAIRED}
        passed = _tool_result((yield "task_check", {"command": _CHECK}))
        self.test.assertEqual(passed["exit_code"], 0)
        self.test.assertNotEqual(passed["check_id"], failed["check_id"])
        messages, _tools = yield "task_submit", {}

        feedback = json.loads(messages[1]["content"])["feedback"]
        self.test.assertEqual(feedback["verdict"], "not_met")
        self.test.assertEqual(feedback["observation"], _HIDDEN_RESULT)
        run_id = feedback["run_id"]
        timeline = yield from self._read(run_id, "trajectory", page_size=200)
        kinds = [event["kind"] for event in timeline]
        self.test.assertEqual([kind for kind in kinds if kind not in ("model", "check_output")], [
            "workspace_started", "file_written", "check_started", "check_finished",
            "file_written", "check_started", "check_finished", "submission",
        ])
        ids = [event["event_id"] for event in timeline]
        self.test.assertEqual(ids, sorted(set(ids)))
        self.test.assertGreaterEqual(kinds.count("model"), 5)

        writes = []
        stdout_chunks = {}
        for item in timeline:
            if item["kind"] not in {"file_written", "check_output"}:
                continue
            event = yield from self._read(run_id, "event", event_id=item["event_id"])
            payload = event["payload"]
            if event["kind"] == "file_written":
                self.test.assertEqual(payload["path"], _PATH)
                writes.append(payload["content"])
            elif payload["check_id"] == failed["check_id"] and payload["field"] == "stdout":
                stdout_chunks[payload["offset"]] = base64.b64decode(payload["text_base64"], validate=True)

        self.test.assertEqual(writes, [_DRAFT, _REPAIRED])
        original = bytearray()
        for offset, chunk in sorted(stdout_chunks.items()):
            self.test.assertEqual(offset, len(original))
            original.extend(chunk)
        self.test.assertEqual(bytes(original), _CHECK_OUTPUT)
        yield "rsi_skip", {}

    @staticmethod
    def _read(run_id, field, *, event_id=None, page_size=8_192):
        arguments = {"run_id": run_id, "field": field, "limit": page_size}
        if event_id is not None:
            arguments["event_id"] = event_id
        parts = []
        while True:
            page = _tool_result((yield "read_task_run", arguments))
            parts.append(page["text"])
            offset = page["next_offset"]
            if offset is None:
                return json.loads("".join(parts))
            arguments = {**arguments, "offset": offset, "limit": 32_768}


@unittest.skipUnless(_IMAGE, "Set RSI_TEST_WORKER_IMAGE to the task-workspace Docker worker.")
class PolyglotTaskTrajectoryTests(unittest.TestCase):
    def test_completed_wrong_answer_remains_available_to_the_improver(self):
        verdicts = []
        task = TaskRequest(
            "polyglot:python__trajectory_fixture", "Implement answer().",
            {"instance_id": "python__trajectory_fixture", "language": "python", "files": {
                _PATH: "def answer():\n    pass\n",
            }},
        )

        def assess(current_task, observation):
            self.assertEqual(current_task, task)
            self.assertIsNone(observation.error)
            self.assertEqual(observation.output, {"files": {_PATH: _REPAIRED}})
            verdicts.append(observation.output)
            return TaskAssessment(EffectVerdict.NOT_MET, _HIDDEN_RESULT)

        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            store = GitVersionStore.initialize(directory / "versions.git")
            solver, improver = polyglot_strategies(improve_calls=None)
            root = store.create_root(solver, improver, tools=starter_tools())
            log = AttemptLog(directory / "attempts.sqlite3")
            model = _Model(self)
            runtime = DockerStrategyRuntime(
                store, image=_IMAGE, model=model, timeout_seconds=60, max_model_calls=None,
            )

            run = runtime.run_task(
                root.version, task, log, assess=assess, assessor_id="independent-fixture", experiment_id="dev",
            )
            self.assertIsNotNone(run.finished_at)
            self.assertIsNone(run.observation.error)
            self.assertIsNone(run.assessor_error)
            self.assertIs(run.assessment.verdict, EffectVerdict.NOT_MET)
            self.assertEqual(len(verdicts), 1)
            first_exchange = log.task_history_exchanges(run.run_id)[0]
            self.assertTrue(first_exchange.response["value"]["fixture_output"] == _LONG_REPLY_FIELD)

            attempt = runtime.improve_task(log, run.run_id)
            self.assertIs(attempt.status, AttemptStatus.NO_PROPOSAL, attempt.error_message)
            self.assertIsNone(attempt.child_version_id)
            self.assertEqual(attempt.task_run_id, run.run_id)
            calls = model.calls
            replay = runtime.replay_task_run(log, run.run_id)
            self.assertTrue(replay.matches, replay)
            self.assertEqual(model.calls, calls)
            self.assertEqual(len(verdicts), 1)
