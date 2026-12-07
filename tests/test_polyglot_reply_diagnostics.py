"""Keep first-reply diagnostics visible when a later answer passes."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsi_framework.attempt_log import AttemptLog, AttemptStatus
from rsi_framework.core import TaskRequest
from rsi_framework.docker_runtime import DockerStrategyRuntime, _WorkerImage
from rsi_framework.effect_evidence import EffectVerdict, TaskAssessment
from rsi_framework.git_store import GitVersionStore
from rsi_framework.polyglot_strategies import polyglot_strategies
from rsi_framework.tools import ToolRegistry
from test_polyglot_source_access import _native_reply
from test_work_orders import LocalWorkerRuntime


class _Model:
    def __init__(self, replies):
        self.calls = []
        self.replies = iter(replies)

    def config(self):
        return {"model": "fixture"}

    def chat(self, messages, *, tools=None, tool_choice=None):
        self.calls.append(messages)
        reply = next(self.replies)
        if tools is None:
            reply = {"message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}
        return {**reply, "id": f"reply-{len(self.calls)}", "usage": {"completion_tokens": 17}}


class PolyglotReplyDiagnosticsTests(unittest.TestCase):
    def test_a_successful_retry_preserves_error_details_for_the_improver(self):
        invalid = '{"files":{"answer.py":"' + "x" * 4_500 + '"}'
        solution = {"files": {"answer.py": "answer = 7"}}
        model = _Model((invalid, json.dumps(solution), _native_reply({"action": "skip"}, "skip")))
        with self.assertRaises(json.JSONDecodeError) as parse_failure:
            json.loads(invalid)
        error = parse_failure.exception
        with TemporaryDirectory() as directory:
            path = Path(directory)
            store = GitVersionStore.initialize(path / "versions.git")
            solver, improver = polyglot_strategies()
            editor = ToolRegistry.from_files(
                json.dumps({"tools": [{
                    "name": "editor", "description": "Unused tool fixture.", "roles": ["improvement"],
                    "parameters": {"type": "object"},
                }]}),
                {"editor": "def run(arguments): return {}\n"},
            )
            root = store.create_root(solver, improver, tools=editor)
            log = AttemptLog(path / "runs.sqlite3")
            image = _WorkerImage("sha256:" + "a" * 64, True, True, True, True, work_order=True, model=True)
            runtime = DockerStrategyRuntime(store, model=model)
            task = TaskRequest("answer", "Set the answer.", {"files": {"answer.py": "answer = None"}})

            def assess(task, observation):
                self.assertEqual(observation.output, solution)
                return TaskAssessment(EffectVerdict.MET, "The final answer passed.")

            with (patch.object(DockerStrategyRuntime, "_inspect_worker_image", return_value=image),
                  patch.object(DockerStrategyRuntime, "_execute_request", LocalWorkerRuntime._execute_request)):
                run = runtime.run_task(root.version, task, log, assess=assess, experiment_id="development")
                self.assertIs(run.assessment.verdict, EffectVerdict.MET)
                recorded = log.task_history_exchanges(run.run_id)
                self.assertEqual([call.response["value"]["message"]["content"] for call in recorded],
                                 [invalid, json.dumps(solution)])
                self.assertEqual(model.calls[1][-2]["content"], invalid[:4_000])

                attempt = runtime.improve_task(log, run.run_id)
                self.assertIs(attempt.status, AttemptStatus.NO_PROPOSAL, attempt.error_message)
                feedback = json.loads(model.calls[2][1]["content"])["feedback"]
                first, second = feedback["reply_diagnostics"]
                self.assertEqual(feedback["verdict"], "met")
                self.assertEqual(first, {
                    "attempt": 1, "response_id": "reply-1", "finish_reason": "stop", "completion_tokens": 17,
                    "status": "parse_error", "accepted": False, "reply_tail": invalid[-240:],
                    "error": {"type": "JSONDecodeError", "message": error.msg, "line": error.lineno,
                              "column": error.colno, "offset": error.pos},
                })
                self.assertEqual(second, {
                    "attempt": 2, "response_id": "reply-2", "finish_reason": "stop", "completion_tokens": 17,
                    "status": "parsed", "accepted": True,
                })
                replay = runtime.replay_task_run(log, run.run_id)
                self.assertTrue(replay.matches, replay)
                self.assertTrue(replay.trace_matches, replay)
                (proposal_call,) = log.worker_calls(attempt.attempt_id)
                self.assertTrue(runtime.replay_worker_call(log, proposal_call.call_id).matches)
                self.assertEqual(len(model.calls), 3)
