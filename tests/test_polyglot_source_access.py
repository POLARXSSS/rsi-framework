"""Exercise the initial improver's source and tool workflow in Docker."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from rsi_framework.attempt_log import AttemptLog, AttemptStatus
from rsi_framework.core import EDITABLE_AREAS, TaskRequest
from rsi_framework.docker_runtime import DockerStrategyRuntime
from rsi_framework.git_store import GitVersionStore, StrategySource
from rsi_framework.polyglot_pilot import _framework_environment
from rsi_framework.polyglot_strategies import polyglot_strategies
from rsi_framework.starter_tools import starter_tools


_IMAGE = os.environ.get("RSI_TEST_WORKER_IMAGE")
_GUIDE = "rsi_framework/editing_guide.md"
_FRAMEWORK_FILE = "rsi_framework/core.py"
_SOURCE_MARKER = "# Edited in the candidate's versioned source tree.\n"
_TOOL_NAME = "describe_snapshot"
_EDIT_DRAFT = "python - <<'PY'\n" + dedent(r'''
    import json
    from pathlib import Path

    source = Path("environment/rsi_framework/core.py")
    source.write_bytes(source.read_bytes() + b"\n# Edited in the candidate's versioned source tree.\n")
    manifest = Path("tools.json")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["tools"].append({
        "name": "describe_snapshot", "description": "Return the supplied snapshot label.",
        "roles": ["improvement"], "parameters": {
            "type": "object", "properties": {"label": {"type": "string"}},
            "required": ["label"], "additionalProperties": False,
        },
    })
    manifest.write_text(json.dumps(data), encoding="utf-8")
    Path("tools/describe_snapshot.py").write_text(
        'def run(arguments):\n    return {"snapshot": arguments["label"]}\n', encoding="utf-8",
    )
    ''') + "PY"


def _view(path):
    return {"action": "editor", "arguments": {"command": "view", "path": path, "view_range": [1, 8]}}


class _Model:
    def __init__(self):
        self.requests = []
        self.actions = iter((
            _view("environment/" + _GUIDE),
            _view("environment/" + _FRAMEWORK_FILE),
            {"action": "bash", "arguments": {"command": _EDIT_DRAFT}},
            {"action": "submit", "goal": "Expose a description of the snapshot",
             "rationale": "Version a source change and register a diagnostic tool.",
             "targets": ["host", "tools"]},
            {"action": "call_tool", "tool": _TOOL_NAME, "arguments": {"label": "child"}},
            {"action": "skip"},
        ))

    def config(self):
        return {"model": "source-access-fixture"}

    def chat(self, messages, *, tools=None):
        self.requests.append(messages)
        return {"message": {"role": "assistant", "content": json.dumps(next(self.actions))},
                "finish_reason": "stop"}


class PolyglotSubmitTests(unittest.TestCase):
    def test_bad_syntax_is_reported_to_the_model_before_retrying_submit(self):
        submit = {"action": "submit", "goal": "Change the improver", "rationale": "Repair a function.",
                  "targets": ["improvement_strategy"]}
        actions = iter(({"action": "editor", "arguments": {"replacement": "    a = 1\n"}}, submit,
                        {"action": "editor", "arguments": {"replacement": "a = 1\n"}}, submit))
        requests = []

        def chat(messages):
            requests.append(list(messages))
            return {"message": {"content": json.dumps(next(actions))}}

        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "task.py").write_text("def solve(data): return data\n", encoding="utf-8")

            def edit(tool, arguments):
                (directory / "improvement.py").write_text(arguments["replacement"], encoding="utf-8")
                return {"changed": True}

            _, improver = polyglot_strategies(improve_calls=4)
            namespace = {}
            exec(improver.source, namespace)
            namespace.update(chat=chat, call_tool=edit, workspace_path=lambda path: directory / path,
                             workspace_patch=lambda: "test patch")
            order = SimpleNamespace(
                feedback={}, tools=[{"name": "editor", "roles": ["improvement"]}], editable_areas=EDITABLE_AREAS,
                task=SimpleNamespace(goal="Test syntax feedback."), previous_improvements=[],
            )
            context = SimpleNamespace(work_order=order, sources=SimpleNamespace(task="", improvement=""),
                                      parent=SimpleNamespace(version_id="root"))
            proposal = namespace["propose"](context)
            self.assertIn("unexpected indent (improvement.py, line 1)", requests[2][-1]["content"])
            self.assertEqual(len(requests), 4)
            self.assertEqual(proposal.patch, "test patch")


@unittest.skipUnless(_IMAGE, "Set RSI_TEST_WORKER_IMAGE to the model-enabled Docker worker image.")
class PolyglotSourceAccessTests(unittest.TestCase):
    def test_improver_receives_the_complete_requested_source_range(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            store = GitVersionStore.initialize(directory / "versions.git")
            _, improver = polyglot_strategies(improve_calls=None)
            root = store.create_root(
                StrategySource("echo", "def solve(value): return value\n"), improver, tools=starter_tools(),
            )
            log = AttemptLog(directory / "attempts.sqlite3")
            model = Mock()
            model.config.return_value = {"model": "source-access-fixture"}
            view = {"action": "editor",
                    "arguments": {"command": "view", "path": "improvement.py", "view_range": [100, 150]}}
            model.chat.side_effect = [
                {"message": {"content": json.dumps(view)}},
                {"message": {"content": '{"action":"skip"}'}},
            ]
            runtime = DockerStrategyRuntime(store, image=_IMAGE, model=model, max_model_calls=None)
            run = runtime.run_task(root.version, TaskRequest("fixture", "Echo the input", 1), log)

            attempt = runtime.improve_task(log, run.run_id)

            self.assertEqual(attempt.status, AttemptStatus.NO_PROPOSAL, attempt.error_message)
            (call,) = log.worker_calls(attempt.attempt_id)
            _, succeeded = log.tool_events(call.call_id)
            response = succeeded["result"]["value"]
            content = response["content"]
            self.assertGreater(len(content), 2200)
            self.assertEqual(content, "".join(improver.source.splitlines(keepends=True)[99:150]))
            self.assertIn("action, text = _reply(messages)", content)
            self.assertFalse(response["truncated"])
            messages = model.chat.call_args.args[0]
            self.assertEqual(messages[-1]["content"], "editor result: " + json.dumps(response, ensure_ascii=False))

    def test_improver_reads_and_edits_versioned_source_and_child_uses_registered_tool(self):
        environment = _framework_environment()
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            store = GitVersionStore.initialize(directory / "versions.git")
            _, improver = polyglot_strategies()
            root = store.create_root(
                StrategySource("echo", "def solve(value): return value\n"), improver,
                tools=starter_tools(), environment=environment,
            )
            log = AttemptLog(directory / "attempts.sqlite3")
            model = _Model()
            runtime = DockerStrategyRuntime(store, image=_IMAGE, model=model, max_model_calls=4)
            task = TaskRequest("fixture", "Echo the input", 1)

            root_run = runtime.run_task(root.version, task, log, experiment_id="dev")
            attempt = runtime.improve_task(log, root_run.run_id)
            self.assertEqual(attempt.status, AttemptStatus.ARCHIVED, attempt.error_message)
            prompt = json.loads(model.requests[0][1]["content"])
            self.assertEqual(prompt["source_locations"]["guide"], "environment/" + _GUIDE)
            self.assertEqual(prompt["source_locations"]["framework"], "environment/rsi_framework/")
            self.assertCountEqual(prompt["tools"], ("bash", "editor"))

            (root_call,) = log.worker_calls(attempt.attempt_id)
            end_events = [event for event in log.tool_events(root_call.call_id) if event["phase"] == "succeeded"]
            self.assertEqual([event["tool"] for event in end_events], ["editor", "editor", "bash"])
            for event, path in zip(end_events[:2], (_GUIDE, _FRAMEWORK_FILE), strict=True):
                content = "".join(environment[path].decode("utf-8").splitlines(keepends=True)[:8])
                self.assertEqual(event["result"]["value"]["content"], content)
            self.assertEqual(end_events[2]["result"]["value"]["exit_code"], 0)

            child = store.load(attempt.child_version_id)
            self.assertEqual(child.version.parent_id, root.version.version_id)
            self.assertEqual(child.environment[_FRAMEWORK_FILE], environment[_FRAMEWORK_FILE] + b"\n"
                             + _SOURCE_MARKER.encode("utf-8"))
            self.assertEqual(store.load(root.version.version_id).environment[_FRAMEWORK_FILE], environment[_FRAMEWORK_FILE])
            self.assertIn(_TOOL_NAME, child.tools.sources)

            child_run = runtime.run_task(child.version, task, log, experiment_id="dev")
            second = runtime.improve_task(log, child_run.run_id)
            self.assertEqual(second.status, AttemptStatus.NO_PROPOSAL, second.error_message)
            child_prompt = json.loads(model.requests[4][1]["content"])
            self.assertCountEqual(child_prompt["tools"], ("bash", "editor", _TOOL_NAME))
            self.assertIn('"snapshot": "child"', model.requests[5][-1]["content"])

            (child_call,) = log.worker_calls(second.attempt_id)
            started, succeeded = log.tool_events(child_call.call_id)
            self.assertEqual(started["tool"], _TOOL_NAME)
            self.assertEqual(succeeded["phase"], "succeeded")
            self.assertEqual(succeeded["result"]["value"], {"snapshot": "child"})
            for call in (root_call, child_call):
                replay = runtime.replay_worker_call(log, call.call_id)
                self.assertTrue(replay.matches, replay)
                self.assertTrue(replay.tool_matches, replay)
            self.assertEqual(len(model.requests), 6)
