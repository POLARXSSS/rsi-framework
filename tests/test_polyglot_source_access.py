"""Exercise the initial improver's source and tool workflow in Docker."""

import json
import os
from pathlib import Path
from shlex import quote
from tempfile import TemporaryDirectory
from textwrap import dedent
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from rsi_framework.attempt_log import AttemptLog, AttemptStatus
from rsi_framework.core import EDITABLE_AREAS, ImproverStalledNoNewEvidence, TaskRequest
from rsi_framework.docker_runtime import DockerStrategyRuntime
from rsi_framework.effect_evidence import EffectVerdict, TaskAssessment
from rsi_framework.git_store import GitVersionStore, StrategySource
from rsi_framework.model import ModelContextBudgetError
from rsi_framework.polyglot_pilot import _framework_environment
from rsi_framework.polyglot_strategies import polyglot_strategies
from rsi_framework.search import VersionTreeSearch
from rsi_framework.search_round import SearchRoundRunner
from rsi_framework.starter_tools import starter_tools
from rsi_framework.vllm_client import VLLMContextBudgetError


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


def _tool_call(name, arguments, call_id):
    return {"id": call_id, "type": "function", "function": {
        "name": name, "arguments": json.dumps(arguments, ensure_ascii=False),
    }}


def _native_reply(action, call_id):
    name = action["action"]
    if name == "call_tool":
        name = action["tool"]
    if name in ("submit", "skip"):
        name = f"rsi_{name}"
    arguments = action.get("arguments", {k: v for k, v in action.items() if k != "action"})
    return {"message": {"role": "assistant", "content": None, "tool_calls": [
        _tool_call(name, arguments, call_id),
    ]}, "finish_reason": "tool_calls"}


class _Model:
    def __init__(self):
        self.requests = []
        self.definitions = []
        self.actions = iter((
            _view("environment/" + _GUIDE),
            _view("environment/" + _FRAMEWORK_FILE),
            (
                {"action": "bash", "arguments": {"command": _EDIT_DRAFT}},
                {"action": "editor", "arguments": {
                    "command": "replace_symbol", "path": "task.py", "symbol": "solve",
                    "new_str": "def solve(value):\n    return value + 1\n",
                }},
            ),
            {"action": "submit", "goal": "Expose a description of the snapshot",
             "rationale": "Version a source change and register a diagnostic tool.",
             "targets": ["host", "tools"]},
            {"action": "call_tool", "tool": _TOOL_NAME, "arguments": {"label": "child"}},
            {"action": "skip"},
        ))

    def config(self):
        return {"model": "source-access-fixture"}

    def chat(self, messages, *, tools=None, tool_choice=None):
        self.requests.append(messages)
        self.definitions.append(tools)
        assert tool_choice == "required"
        action = next(self.actions)
        call_id = f"call_{len(self.requests)}"
        if isinstance(action, tuple):
            calls = [_native_reply(item, f"{call_id}_{index}")["message"]["tool_calls"][0]
                     for index, item in enumerate(action)]
            return {"message": {"role": "assistant", "content": None, "tool_calls": calls},
                    "finish_reason": "tool_calls"}
        return _native_reply(action, call_id)


class PolyglotSubmitTests(unittest.TestCase):
    def test_bad_syntax_is_reported_to_the_model_before_retrying_submit(self):
        submit = {"action": "submit", "goal": "Change the improver", "rationale": "Repair a function.",
                  "targets": ["improvement_strategy"]}
        actions = iter(({"action": "editor", "arguments": {"replacement": "    a = 1\n"}}, submit,
                        {"action": "editor", "arguments": {"replacement": "a = 1\n"}}, submit))
        requests = []
        definitions = []

        def chat(messages, *, tools, tool_choice):
            requests.append(list(messages))
            definitions.append({item["function"]["name"] for item in tools})
            return _native_reply(next(actions), f"call_{len(requests)}")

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
                feedback={}, tools=[{**tool, "workspace": False} for tool in starter_tools().catalog("improvement")], editable_areas=EDITABLE_AREAS,
                task=SimpleNamespace(goal="Test syntax feedback."), previous_improvements=[],
            )
            context = SimpleNamespace(work_order=order, sources=SimpleNamespace(task="", improvement=""),
                                      parent=SimpleNamespace(version_id="root"))
            proposal = namespace["propose"](context)
            self.assertIn("unexpected indent (improvement.py, line 1)", requests[2][-1]["content"])
            self.assertIn("2 model replies remain.", requests[2][0]["content"])
            self.assertIn("This is the final model reply.", requests[3][0]["content"])
            self.assertIn("editor", definitions[2])
            self.assertEqual(definitions[3], {"rsi_submit", "rsi_skip"})
            self.assertEqual(len(requests), 4)
            self.assertEqual(proposal.patch, "test patch")


class PolyglotContextTests(unittest.TestCase):
    @staticmethod
    def _improver(chat, call_tool, *, improve_calls=None):
        _, strategy = polyglot_strategies(improve_calls=improve_calls)
        namespace = {}
        exec(strategy.source, namespace)
        namespace.update(chat=chat, call_tool=call_tool, workspace_patch=lambda: "")
        order = SimpleNamespace(
            feedback={}, tools=[{**tool, "workspace": False} for tool in starter_tools().catalog("improvement")], editable_areas=EDITABLE_AREAS,
            task=SimpleNamespace(goal="Keep the relevant source available."), previous_improvements=[],
        )
        context = SimpleNamespace(work_order=order, sources=SimpleNamespace(task="", improvement=""),
                                  parent=SimpleNamespace(version_id="root-strategy"))
        return namespace, context

    def test_final_call_with_empty_patch_only_offers_skip_and_rejects_bash(self):
        action = {"action": "bash", "arguments": {"command": "ls"}}
        definitions = []

        def chat(messages, *, tools, tool_choice):
            definitions.append({item["function"]["name"] for item in tools})
            if len(definitions) == 2:
                self.assertIn("The versioned workspace has no changes.", messages[0]["content"])
            return _native_reply(action, f"bash_{len(definitions)}")

        execute = Mock(return_value={"exit_code": 0, "stdout": "", "stderr": ""})
        namespace, context = self._improver(chat, execute, improve_calls=2)
        self.assertIsNone(namespace["propose"](context))
        self.assertIn("bash", definitions[0])
        self.assertEqual(definitions[1], {"rsi_skip"})
        execute.assert_called_once_with("bash", action["arguments"])

    def test_single_call_budget_allows_edit_and_submit_in_the_same_reply(self):
        goal = {"goal": "Refine the solver", "rationale": "Adjust its strategy.", "targets": ["task_strategy"]}
        edit = {"command": "insert", "path": "task.py", "insert_line": 0, "new_str": "# Refine the solver\n"}

        def chat(messages, *, tools, tool_choice):
            self.assertTrue({"editor", "rsi_submit"} <= {tool["function"]["name"] for tool in tools})
            return {
                "message": {"role": "assistant", "tool_calls": [
                    _tool_call("editor", edit, "edit"), _tool_call("rsi_submit", goal, "submit"),
                ]},
                "finish_reason": "tool_calls",
            }

        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for path in ("task.py", "improvement.py"):
                (directory / path).write_text("pass\n", encoding="utf-8")
            execute = Mock(return_value={"changed": True})
            namespace, context = self._improver(chat, execute, improve_calls=1)
            namespace.update(workspace_path=lambda name: directory / name, workspace_patch=lambda: "delta")
            self.assertEqual(namespace["propose"](context).patch, "delta")
            execute.assert_called_once_with("editor", edit)

    def test_renamed_scratch_loop_restricts_bash_and_allows_editing_and_submit(self):
        def scratch(index):
            path = f"/tmp/exercise_{index}.py"
            command = f"cat > {path} <<'PY'\nprint(37)\nPY\npython {path}"
            return {"action": "bash", "arguments": {"command": command}}

        edit = {"action": "editor", "arguments": {"command": "insert", "path": "task.py",
                                                 "insert_line": 1, "new_str": "# Refine the solver\n"}}
        submit = {"action": "submit", "goal": "Refine the solver", "rationale": "Update its strategy.",
                  "targets": ["task_strategy"]}
        actions = iter((scratch(1), scratch(2), scratch(3), edit, submit))
        definitions = []
        dispatched = []

        def chat(messages, *, tools, tool_choice):
            definitions.append({item["function"]["name"] for item in tools})
            return _native_reply(next(actions), f"cycle_{len(definitions)}")

        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            original = "pass\n"
            for name in ("task.py", "improvement.py"):
                (directory / name).write_text(original, encoding="utf-8")

            def execute(name, arguments):
                dispatched.append((name, arguments))
                if name == "editor":
                    (directory / "task.py").write_text(arguments["new_str"] + original, encoding="utf-8")
                    return {"changed": True}
                return {"exit_code": 0, "stdout": "37\n", "stderr": ""}

            def patch():
                return "test patch" if (directory / "task.py").read_text(encoding="utf-8") != original else ""

            namespace, context = self._improver(chat, execute, improve_calls=5)
            namespace.update(workspace_path=lambda name: directory / name, workspace_patch=patch)
            proposal = namespace["propose"](context)

        self.assertEqual(proposal.patch, "test patch")
        self.assertEqual([name for name, _ in dispatched], ["bash", "bash", "bash", "editor"])
        self.assertTrue(all("bash" in catalog for catalog in definitions[:3]))
        self.assertNotIn("bash", definitions[3])
        self.assertIn("editor", definitions[3])
        self.assertEqual(definitions[4], {"rsi_submit", "rsi_skip"})

    def test_editing_phase_reserves_replies_without_bash_even_for_distinct_commands(self):
        definitions = []

        def chat(messages, *, tools, tool_choice):
            definitions.append({item["function"]["name"] for item in tools})
            number = len(definitions)
            if number == 5:
                self.assertIn("_solve_workspace_task", messages[0]["content"])
            if number == 6:
                self.assertIn("Use only tools supplied for this stage.", messages[-1]["content"])
                return _native_reply({"action": "skip"}, "skip")
            action = {"action": "bash", "arguments": {"command": f"echo {number}"}}
            return _native_reply(action, f"command_{number}")

        execute = Mock(return_value={"exit_code": 0, "stdout": "", "stderr": ""})
        namespace, context = self._improver(chat, execute, improve_calls=8)
        self.assertIsNone(namespace["propose"](context))
        self.assertEqual(execute.call_count, 4)
        self.assertTrue(all("bash" in catalog for catalog in definitions[:4]))
        self.assertTrue(all("editor" in catalog and "bash" not in catalog for catalog in definitions[4:]))

    def test_failed_budget_submission_can_select_and_submit_a_solver_tail_policy(self):
        source = dedent('''\
            def _solve_workspace_task(public, tools, limits):
                calls = limits["max_model_calls"]
                definitions = tools
                submit = "task_submit"
                messages = []
                for index in range(calls):
                    try:
                        chat([], tools=definitions)
                    except ValueError:
                        pass
                return public
            ''')
        policy = {"action": "rsi_propose_solver_policy", "goal": "Improve draft selection",
                  "rationale": "Inspect the available draft.", "repair_calls": 1, "validation_focus": "boundaries"}
        requests = []

        def chat(messages, *, tools, tool_choice):
            requests.append(messages)
            number = len(requests)
            if number <= 3:
                action = {"action": "bash", "arguments": {"command": f"echo {number}"}}
            elif number == 4:
                catalog = {tool["function"]["name"]: tool["function"] for tool in tools}
                self.assertEqual(set(catalog), {"rsi_propose_solver_policy", "rsi_skip"})
                self.assertEqual(catalog["rsi_propose_solver_policy"]["parameters"]["properties"]["repair_calls"]["enum"],
                                 [0, 1, 2])
                self.assertIn(f"```python\n{source.rstrip()}\n```", messages[1]["content"])
                self.assertEqual(len(messages), 2)
                action = {**policy, "repair_calls": 3}
            else:
                self.assertIn("Choose 0, 1, or 2 repair calls", messages[-1]["content"])
                action = policy
            return _native_reply(action, f"focus_{number}")

        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "task.py").write_text(source, encoding="utf-8")
            (directory / "improvement.py").write_text("pass\n", encoding="utf-8")

            def execute(name, args):
                if name == "editor":
                    self.assertEqual((args["command"], args["path"], args["insert_line"]), ("insert", "task.py", 6))
                    lines = source.splitlines(keepends=True)
                    lines.insert(args["insert_line"], args["new_str"])
                    (directory / "task.py").write_text("".join(lines), encoding="utf-8")
                    return {"changed": True}
                return {"exit_code": 0, "stdout": "", "stderr": ""}

            namespace, context = self._improver(chat, execute, improve_calls=8)
            context.work_order.feedback = {
                "assessment": {"verdict": "not_met", "evidence": {"test_counts": {"failed": 2}}},
                "trajectory": {"recent": [{"kind": "submission", "reason": "model_call_budget"}]},
            }
            context.sources.task = source
            namespace.update(workspace_path=lambda name: directory / name, workspace_patch=Mock(side_effect=["", "delta"]))
            proposal = namespace["propose"](context)
            candidate = (directory / "task.py").read_text(encoding="utf-8")
            self.assertEqual(proposal.patch, "delta")
            self.assertEqual(proposal.decision.targets, ("task_strategy",))
            self.assertIn("Repair calls: 1.", proposal.rationale)
            self.assertIn("Validation focus: boundaries.", proposal.rationale)
            self.assertEqual(len(requests), 5)

            replacements = []
            follow_up = []

            def revise(messages, *, tools, tool_choice):
                follow_up.append(messages)
                count = len(follow_up)
                if count <= 3:
                    action = {"action": "bash", "arguments": {"command": f"echo {count}"}}
                elif count == 4:
                    self.assertIn("rsi_propose_solver_policy", {item["function"]["name"] for item in tools})
                    self.assertIn("submitted", messages[1]["content"])
                    action = policy
                elif count == 5:
                    action = {**policy, "repair_calls": 0}
                else:
                    action = {**policy, "repair_calls": 0, "validation_focus": "examples"}
                return _native_reply(action, f"replace_policy_{count}")

            def replace_policy(name, args):
                if name == "editor":
                    self.assertEqual((args["command"], args["path"]), ("str_replace", "task.py"))
                    self.assertEqual(candidate.count(args["old_str"]), 1)
                    replacements.append(args)
                    (directory / "task.py").write_text(
                        candidate.replace(args["old_str"], args["new_str"], 1), encoding="utf-8",
                    )
                    return {"changed": True}
                return {"exit_code": 0, "stdout": "", "stderr": ""}

            namespace, context = self._improver(revise, replace_policy, improve_calls=8)
            context.work_order.feedback = {
                "assessment": {"verdict": "not_met", "evidence": {"status": "fail", "test_counts": {"failed": 1}}},
                "trajectory": {"recent": [{"kind": "submission", "reason": "submitted"}]},
            }
            context.sources.task = candidate
            siblings = Mock(return_value=[{
                "child_version_id": "another-child",
                "rationale": "Validation focus: boundaries. Repair calls: 0. Use a direct boundary check.",
            }])
            context.history = SimpleNamespace(list_attempts=siblings)
            namespace.update(workspace_path=lambda name: directory / name, workspace_patch=Mock(side_effect=["", "delta"]))
            revised = namespace["propose"](context)
            siblings.assert_called_once_with(parent_version_id=context.parent.version_id, status="archived", limit=20)
            self.assertEqual(len(follow_up), 6)
            self.assertEqual(len(replacements), 1)
            self.assertIn("Repair calls: 0.", revised.rationale)
            self.assertIn("Validation focus: examples.", revised.rationale)
            revised_source = (directory / "task.py").read_text(encoding="utf-8")
        selected_tools = []
        executable = {"chat": lambda messages, *, tools: selected_tools.append(
            tuple(tool["function"]["name"] for tool in tools)
        )}
        exec(candidate, executable)
        full = ("task_write", "task_check", "task_submit")
        definitions = [{"function": {"name": name}} for name in full]
        executable["_solve_workspace_task"]({}, definitions, {"max_model_calls": 4})
        self.assertEqual(selected_tools, [full, full, ("task_write", "task_submit"), ("task_submit",)])
        selected_tools.clear()
        executable["_solve_workspace_task"]({}, definitions, {"max_model_calls": 1})
        self.assertEqual(selected_tools, [full])
        selected_tools.clear()
        exec(revised_source, executable)
        executable["_solve_workspace_task"]({}, definitions, {"max_model_calls": 4})
        self.assertEqual(selected_tools, [full, full, full, ("task_submit",)])

    def test_virtual_reads_offer_the_correct_tool_for_each_id(self):
        run_id = "a" * 32
        requests = []
        actions = iter((
            {"action": "rsi_read_evidence_2", "id": run_id},
            {"action": "read_task_run_2", "run_id": "E1", "field": "assessment"},
            {"action": "read_task_run_2", "run_id": run_id, "field": "assessment"},
            {"action": "skip", "reason": "optional-looking extra"},
            {"action": "skip"},
        ))

        def chat(messages, *, tools, tool_choice):
            requests.append(messages)
            catalog = {item["function"]["name"]: item["function"] for item in tools}
            task_run = catalog["read_task_run_2"]["parameters"]["properties"]
            evidence = catalog["rsi_read_evidence_2"]["parameters"]["properties"]
            self.assertEqual(task_run["field"]["type"], "string")
            self.assertEqual(task_run["offset"]["minimum"], 0)
            self.assertEqual(evidence["limit"]["maximum"], 4096)
            return _native_reply(next(actions), f"action_{len(requests)}")

        execute = Mock()
        namespace, context = self._improver(chat, execute)
        order = context.work_order
        order.tools += [
            {**order.tools[0], "name": "read_task_run"},
            {**order.tools[0], "name": "rsi_read_evidence"},
            {"name": "read_task_run", "interface": "history"},
        ]
        context.history = Mock()
        context.history.read_task_run.return_value = {"text": "recorded"}
        self.assertIsNone(namespace["propose"](context))
        self.assertIn("Use read_task_run_2", json.loads(requests[1][-1]["content"])["error"])
        self.assertIn("Use rsi_read_evidence_2", requests[2][-1]["content"])
        self.assertEqual(json.loads(requests[3][-1]["content"])["text"], "recorded")
        self.assertIn("with an empty JSON object", requests[4][-1]["content"])
        context.history.read_task_run.assert_called_once_with(run_id, field="assessment", offset=0, limit=4096)
        execute.assert_not_called()

    def test_submit_reports_invalid_arguments_before_exporting_candidate(self):
        requests = []
        valid = {"action": "submit", "goal": "Change the solver", "rationale": "Fix empty input.",
                 "targets": ["task_strategy"]}
        actions = iter((
            {**valid, "targets": []},
            {**valid, "rationale": "  "},
            {**valid, "extra": True},
            valid,
            {"action": "skip"},
        ))

        def chat(messages, *, tools, tool_choice):
            requests.append(messages)
            submit = next(item["function"] for item in tools if item["function"]["name"] == "rsi_submit")
            self.assertEqual(submit["parameters"]["properties"]["targets"]["minItems"], 1)
            return _native_reply(next(actions), f"submit_{len(requests)}")

        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for name in ("task.py", "improvement.py"):
                (directory / name).write_text("pass\n", encoding="utf-8")
            namespace, context = self._improver(chat, Mock())
            export = Mock(return_value="")
            namespace.update(workspace_path=lambda name: directory / name, workspace_patch=export)
            self.assertIsNone(namespace["propose"](context))
            export.assert_called_once_with()

        messages = [request[-1]["content"] for request in requests[1:]]
        for actual, expected in zip(messages, ("at least one target", "nonblank", "only the required",
                                                "before submitting"), strict=True):
            self.assertIn(expected, actual)

    def test_bad_tool_arguments_are_auditable_and_repeat_without_progress_stops(self):
        bad_arguments = '{"command":"replace_symbol","path":"task.py" "symbol":"solve"}'
        requests = []

        def chat(messages, *, tools, tool_choice):
            self.assertEqual(tool_choice, "required")
            requests.append(messages)
            call = _tool_call("editor", {}, f"call_{len(requests)}")
            call["function"]["arguments"] = bad_arguments
            return {"message": {"role": "assistant", "content": None, "tool_calls": [call]}}

        execute = Mock()
        namespace, context = self._improver(chat, execute)
        with self.assertRaisesRegex(ImproverStalledNoNewEvidence, "repeated.*without progress"):
            namespace["propose"](context)
        self.assertEqual(len(requests), 3)
        self.assertEqual(sum("Invalid tool-call batch" in msg["content"] for msg in requests[-1]), 1)
        self.assertIn("Choose a different action", requests[-1][-1]["content"])
        self.assertTrue(all(bad_arguments not in msg["content"] for msg in requests[-1]))
        execute.assert_not_called()

    def test_identical_bash_observation_on_unchanged_workspace_warns_and_stops(self):
        command = 'grep -n "def _compact_exchanges" improvement.py'
        action = {"action": "bash", "arguments": {"command": command}}
        result = {"exit_code": 0, "stdout": "334:def _compact_exchanges(exchanges, archived):\n", "stderr": ""}
        requests = []

        def chat(messages, *, tools, tool_choice):
            requests.append(messages)
            self.assertLessEqual(len(requests), 4, "The unchanged Bash command should stop repeating.")
            return _native_reply(action, f"grep_{len(requests)}")

        execute = Mock(return_value=result)
        namespace, context = self._improver(chat, execute)
        with self.assertRaisesRegex(ImproverStalledNoNewEvidence, "repeated.*without progress"):
            namespace["propose"](context)

        self.assertEqual(len(requests), 4)
        self.assertEqual(execute.call_count, 4)
        self.assertIn("Choose a different action", requests[3][-1]["content"])
        self.assertEqual([item["content"] for item in requests[3] if item["role"] == "tool"],
                         ["bash result: " + json.dumps(result)] * 3)

    def test_reading_already_delivered_evidence_does_not_reset_repeated_bash(self):
        find = {"action": "bash", "arguments": {
            "command": 'find / -name "robot_name_test.py" 2>/dev/null',
        }}
        result = {
            "exit_code": 1, "stdout": "", "stderr": "", "timed_out": False,
            "stdout_truncated": False, "stderr_truncated": False,
        }
        for field in (None, "result", "stdout"):
            with self.subTest(field=field):
                arguments = {"id": "E1"}
                if field is not None:
                    arguments["field"] = field
                lookup = {"action": "rsi_read_evidence", "arguments": arguments}
                actions = iter((find, find, find, lookup) * 2 + (find,))
                requests = []

                def chat(messages, *, tools, tool_choice):
                    requests.append(messages)
                    action = next(actions, None)
                    self.assertIsNotNone(action, "Rereading the same evidence must not sustain the Bash loop.")
                    return _native_reply(action, f"loop_{len(requests)}")

                execute = Mock(return_value=result)
                namespace, context = self._improver(chat, execute)
                with self.assertRaises(ImproverStalledNoNewEvidence):
                    namespace["propose"](context)

                self.assertGreaterEqual(execute.call_count, 4)
                self.assertLessEqual(execute.call_count, 7)
                pages = [item for request in requests for item in request if item.get("tool_call_id") == "loop_4"]
                page = json.loads(pages[-1]["content"])
                self.assertEqual((page["id"], page["field"], page["next_offset"]), ("E1", field or "result", None))
                if field == "stdout":
                    self.assertEqual(page["text"], "")
                else:
                    self.assertEqual(json.loads(page["text"]), result)

    def test_repeated_evidence_reads_without_other_actions_still_stop(self):
        observe = {"action": "bash", "arguments": {"command": "printf 'old evidence'"}}
        lookup = {"action": "rsi_read_evidence", "arguments": {"id": "E1", "field": "stdout"}}
        requests = []

        def chat(messages, *, tools, tool_choice):
            requests.append(messages)
            self.assertLessEqual(len(requests), 6, "A loop that requests the same page must still stop.")
            return _native_reply(observe if len(requests) == 1 else lookup, f"read_{len(requests)}")

        execute = Mock(return_value={"exit_code": 0, "stdout": "old evidence", "stderr": ""})
        namespace, context = self._improver(chat, execute)
        with self.assertRaises(RuntimeError):
            namespace["propose"](context)

        execute.assert_called_once_with("bash", observe["arguments"])

    def test_genuinely_new_evidence_pages_reset_repeated_bash_progress(self):
        source = "a" * 8192 + "new lines after the second page"
        read_source = _native_reply({"action": "bash", "arguments": {"command": "cat long.py"}}, "source")
        find = {"action": "bash", "arguments": {"command": "find . -name missing.py"}}

        def read(offset):
            return {"action": "rsi_read_evidence", "arguments": {
                "id": "E1", "field": "stdout", "offset": offset, "limit": 4096,
            }}

        actions = iter((find, find, find, read(4096), find, find, find, read(8192), find, find, find,
                        {"action": "skip"}))
        requests = []

        def chat(messages, *, tools, tool_choice):
            requests.append(messages)
            if len(requests) == 1:
                return read_source
            return _native_reply(next(actions), f"probe_{len(requests)}")

        result = {"exit_code": 0, "stdout": source[:4096], "stderr": "", "output_pages": {"stdout": {
            "total_chars": len(source), "total_bytes": len(source), "next_offset": 4096, "sha256": "fixture-digest",
        }}}
        execute = Mock(side_effect=[result] + [{"exit_code": 1, "stdout": "", "stderr": ""}] * 9)
        namespace, context = self._improver(chat, execute)

        def read_output(sha256, offset, limit):
            self.assertEqual(sha256, "fixture-digest")
            end = min(offset + limit, len(source))
            return {"text": source[offset:end], "total_chars": len(source),
                    "next_offset": end if end < len(source) else None}

        namespace["read_tool_output"] = read_output
        self.assertIsNone(namespace["propose"](context))
        pages = [json.loads(request[-1]["content"]) for request in requests
                 if request[-1].get("tool_call_id") in ("probe_5", "probe_9")]
        self.assertEqual([page["offset"] for page in pages], [4096, 8192])
        self.assertEqual([page["text"] for page in pages], [source[4096:8192], source[8192:]])
        self.assertEqual(execute.call_count, 10)

    def test_genuinely_new_task_history_pages_reset_repeated_bash_progress(self):
        run_id = "a" * 32
        find = {"action": "bash", "arguments": {"command": "find . -name missing.py"}}

        def read(offset):
            return {"action": "read_task_run", "arguments": {
                "run_id": run_id, "field": "assessment", "offset": offset, "limit": 8,
            }}

        actions = iter((find, find, find, read(0), find, find, find, read(8), find, find, find,
                        {"action": "skip"}))
        requests = []

        def chat(messages, *, tools, tool_choice):
            requests.append(messages)
            return _native_reply(next(actions), f"history_{len(requests)}")

        execute = Mock(return_value={"exit_code": 1, "stdout": "", "stderr": ""})
        namespace, context = self._improver(chat, execute)
        context.work_order.tools.append({"name": "read_task_run", "interface": "history"})
        context.history = Mock()
        context.history.read_task_run.side_effect = [
            {"offset": 0, "text": "evidence", "total_chars": 15, "next_offset": 8},
            {"offset": 8, "text": " detail", "total_chars": 15, "next_offset": None},
        ]

        self.assertIsNone(namespace["propose"](context))
        pages = [json.loads(request[-1]["content"]) for request in requests
                 if request[-1].get("tool_call_id") in ("history_4", "history_8")]
        self.assertEqual([page["text"] for page in pages], ["evidence", " detail"])
        self.assertEqual(execute.call_count, 9)

    def test_repeated_bash_edits_with_identical_output_can_keep_making_progress(self):
        command = "printf '# marker\\n' >> task.py"
        edit = {"action": "bash", "arguments": {"command": command}}
        result = {"exit_code": 0, "stdout": "", "stderr": ""}
        actions = iter([edit] * 5 + [{"action": "skip"}])
        requests = []

        def chat(messages, *, tools, tool_choice):
            requests.append(messages)
            return _native_reply(next(actions), f"edit_{len(requests)}")

        with TemporaryDirectory() as directory:
            source = Path(directory) / "task.py"
            source.write_text("def solve(task): pass\n")

            def execute(name, arguments):
                self.assertEqual((name, arguments), ("bash", edit["arguments"]))
                with source.open("a") as file:
                    file.write("# marker\n")
                return result

            namespace, context = self._improver(chat, execute)
            namespace["workspace_patch"] = source.read_text
            self.assertIsNone(namespace["propose"](context))
            self.assertEqual(source.read_text().splitlines().count("# marker"), 5)

        self.assertEqual(len(requests), 6)
        self.assertFalse(any("Choose a different action" in item["content"] for item in requests[-1]))

    def test_new_source_pages_and_file_versions_reset_repeated_read_detection(self):
        first = {"path": "task.py", "file_sha256": "first revision", "content": "head of source",
                 "actual_range": [1, 1], "total_lines": 2, "eof": False, "next_line": 2}
        second = {**first, "content": "end of source", "actual_range": [2, 2], "eof": True, "next_line": None}
        new_revision = {**second, "file_sha256": "second revision"}
        execute = Mock(side_effect=[first, first, second, second, new_revision])
        actions = iter([
            *({"action": "editor", "arguments": {
                "command": "view", "path": "task.py", "view_range": [line, line],
            }} for line in (1, 1, 2, 2, 2)),
            {"action": "rsi_read_evidence", "arguments": {"id": "E1", "view": 2}},
            {"action": "rsi_read_evidence", "arguments": {"id": "E1"}},
            {"action": "rsi_read_evidence", "arguments": {"id": "index"}},
            {"action": "skip"},
        ])
        requests = []

        def chat(messages, *, tools, tool_choice):
            requests.append(messages)
            return _native_reply(next(actions), f"read_{len(requests)}")

        namespace, context = self._improver(chat, execute)
        self.assertIsNone(namespace["propose"](context))
        self.assertEqual(len(requests), 9)
        observations = [request[-1]["content"] for request in requests[1:]]
        for index, (identifier, view) in enumerate((
            ("E1", 1), ("E1", 1), ("E1", 2), ("E1", 2), ("E2", 1),
        )):
            result = json.loads(observations[index].removeprefix("editor result: "))
            self.assertEqual((result["evidence_id"], result["evidence_view"]), (identifier, view))
            if index in (1, 3):
                self.assertEqual(result["new_lines"], 0)
        self.assertIn("second revision", observations[4])
        self.assertEqual(json.loads(observations[5])["text"], "end of source")
        self.assertEqual(json.loads(observations[6])["text"], "head of source")
        index = json.loads(observations[7])["text"]
        self.assertIn('E1 view 2 editor', index)
        self.assertIn('E2 view 1 editor', index)


    def test_multiple_native_actions_remain_paired_and_keep_complete_results(self):
        requests = []
        complete = {"content": "keep this complete source line\n" * 300}

        def chat(messages, *, tools, tool_choice):
            requests.append(messages)
            if len(requests) > 1:
                return _native_reply({"action": "skip"}, "end")
            return {"message": {"role": "assistant", "content": None, "tool_calls": [
                _tool_call("editor", _view("task.py")["arguments"], "read_task"),
                _tool_call("editor", _view("improvement.py")["arguments"], "read_improver"),
            ]}}

        namespace, context = self._improver(chat, lambda *_: complete)
        self.assertIsNone(namespace["propose"](context))
        assistant, *tool_results = requests[-1][-3:]
        self.assertEqual([call["id"] for call in assistant["tool_calls"]], ["read_task", "read_improver"])
        self.assertEqual(tool_results, [
            {"role": "tool", "tool_call_id": call_id, "content": "editor result: " + json.dumps(complete)}
            for call_id in ("read_task", "read_improver")
        ])

    def test_budget_recovery_moves_out_whole_old_reads(self):
        old_view = _view("environment/older.py")
        active_view = _view("task.py")
        edit = {"action": "editor", "arguments": {"command": "insert", "path": "task.py", "insert_line": 1,
                                                "new_str": "# replacement\n" * 400}}
        actions = iter((old_view, active_view, edit, {"action": "skip"}))
        old_result = {"content": "old source\n" * 700}
        active_result = {"content": "complete active source\n" * 300}
        observations = iter((old_result, active_result, {"changed": True}))
        requests = []

        def chat(messages, *, tools, tool_choice):
            requests.append(messages)
            if len(requests) == 4:
                raise ModelContextBudgetError("Fixture context limit reached.")
            return _native_reply(next(actions), f"call_{len(requests)}")

        namespace, context = self._improver(chat, lambda *_: next(observations))
        self.assertIsNone(namespace["propose"](context))
        self.assertEqual(len(requests), 5)
        original = [message["content"] for message in requests[3]]
        resumed = [message["content"] for message in requests[4]]
        self.assertEqual(original[:2], resumed[:2])
        self.assertIn("editor result: " + json.dumps(old_result, ensure_ascii=False), original)
        self.assertNotIn("editor result: " + json.dumps(old_result, ensure_ascii=False), resumed)
        self.assertIn("environment/older.py", resumed[2])
        self.assertIn('"view_range": [1, 8]', resumed[2])
        self.assertIn("root-strategy", resumed[2])
        self.assertIn("editor result: " + json.dumps(active_result, ensure_ascii=False), resumed)
        self.assertIn('editor result: {"changed": true}', resumed)
        self.assertEqual([msg["tool_call_id"] for msg in requests[3] if msg["role"] == "tool"],
                         ["call_1", "call_2", "call_3"])
        self.assertEqual([msg["tool_call_id"] for msg in requests[4] if msg["role"] == "tool"],
                         ["call_2", "call_3"])

    def test_compacted_bash_source_is_recoverable_in_pages_without_rerunning_bash(self):
        command = "cat environment/" + _FRAMEWORK_FILE
        raw_only_marker = "# " + "old source " * 20
        source = (raw_only_marker + "\n") * 60 + "class PatchProposal:\n    label = '\u96ea'\n"
        result = {"exit_code": 0, "stdout": source, "stderr": ""}
        read = _view("task.py")
        edit = {"action": "editor", "arguments": {"command": "insert", "path": "task.py",
                                                "insert_line": 1, "new_str": "# change\n"}}
        execute = Mock(side_effect=(result, {"content": "def solve(task): pass\n"}, {"changed": True}))
        actions = (
            {"action": "bash", "arguments": {"command": command}},
            read,
            edit,
        )
        first_offset = source.index("class PatchProposal")
        limit = len(source) - first_offset - 2
        requests = []

        def read_evidence(offset, call_id):
            return _native_reply({"action": "rsi_read_evidence", "arguments": {
                "id": "E1", "field": "stdout", "offset": offset, "limit": limit,
            }}, call_id)

        def chat(messages, *, tools, tool_choice):
            requests.append(messages)
            call_number = len(requests)
            if call_number <= len(actions):
                return _native_reply(actions[call_number - 1], f"call_{call_number}")
            if call_number == 4:
                self.assertIn("bash result: " + json.dumps(result, ensure_ascii=False),
                              [message["content"] for message in messages])
                raise ModelContextBudgetError("Fixture context limit reached.")
            if call_number == 5:
                self.assertIn("rsi_read_evidence", {item["function"]["name"] for item in tools})
                self.assertEqual([call["id"] for message in messages if message["role"] == "assistant"
                                  for call in message.get("tool_calls", [])], ["call_2", "call_3"])
                self.assertEqual([message["tool_call_id"] for message in messages if message["role"] == "tool"],
                                 ["call_2", "call_3"])
                compacted = "\n".join(message["content"] for message in messages[2:] if message["content"])
                self.assertNotIn(raw_only_marker, compacted)
                for marker in ("E1", command, "PatchProposal"):
                    self.assertIn(marker, compacted)
                return read_evidence(first_offset, "page_one")
            page_call_id = "page_one" if call_number == 6 else "page_two"
            assistant, reply = messages[-2:]
            self.assertEqual([call["id"] for call in assistant["tool_calls"]], [page_call_id])
            self.assertEqual(reply["tool_call_id"], page_call_id)
            page = json.loads(reply["content"])
            self.assertEqual(page["id"], "E1")
            self.assertEqual(page["field"], "stdout")
            self.assertEqual(page["total_chars"], len(source))
            if call_number == 6:
                self.assertEqual(page["offset"], first_offset)
                self.assertEqual(page["next_offset"], first_offset + limit)
                self.assertEqual(page["text"], source[first_offset:first_offset + limit])
                return read_evidence(page["next_offset"], "page_two")
            self.assertEqual(page["offset"], first_offset + limit)
            self.assertIsNone(page["next_offset"])
            self.assertEqual(page["text"], source[first_offset + limit:])
            return _native_reply({"action": "skip"}, "end")

        namespace, context = self._improver(chat, execute)
        self.assertIsNone(namespace["propose"](context))
        self.assertEqual(len(requests), 7)
        self.assertEqual([call.args for call in execute.call_args_list],
                         [(action["action"], action["arguments"]) for action in actions])

    def test_recent_oversize_result_becomes_a_saved_reference(self):
        requests = []
        output = {"stdout": "long tool output\n" * 500, "stderr": "", "exit_code": 0}

        def chat(messages, *, tools, tool_choice):
            requests.append(messages)
            if len(requests) == 1:
                return _native_reply({"action": "bash", "arguments": {"command": "cat core.py"}}, "core")
            if len(requests) == 2:
                raise ModelContextBudgetError("Fixture context limit reached.")
            return _native_reply({"action": "skip"}, "skip")

        execute = Mock(return_value=output)
        namespace, context = self._improver(chat, execute)
        self.assertIsNone(namespace["propose"](context))
        self.assertIn("long tool output", requests[1][-1]["content"])
        compacted = "\n".join(item["content"] for item in requests[2])
        self.assertIn("E1 bash", compacted)
        self.assertNotIn("long tool output" * 2, compacted)
        self.assertFalse(any(item.get("tool_call_id") == "core" for item in requests[2]))
        execute.assert_called_once_with("bash", {"command": "cat core.py"})

    def test_evidence_id_tracks_result_and_source_snapshot(self):
        namespace, _ = self._improver(Mock(), Mock())
        archive = namespace["_AttemptEvidence"]()
        arguments = {"command": "view", "path": "task.py"}
        source = 'note = "first\u2028second"\r\nclass PatchProposal:\r\n    pass\r\n'
        original = {"content": source, "file_sha256": "abc", "start_line": 1}
        self.assertEqual(archive.record("editor", arguments, original), "E1")
        self.assertEqual(archive.record("editor", arguments, dict(original)), "E1")
        self.assertEqual(archive.record("editor", arguments, {**original, "file_sha256": "def"}), "E2")

        self.assertIn(f"PatchProposal@{source.index('class ')}", archive.compact_index({"E1": None}))
        self.assertEqual(json.loads(archive.read({"id": "E1"}))["text"], source)
        index = json.loads(archive.read({"id": "index"}))
        self.assertEqual(index["text"].count("E1 editor"), 1)
        self.assertIn("E2 editor", index["text"])
        self.assertIn("error", json.loads(archive.read({"id": "E1", "offset": len(source) + 1})))
        invalid_index = json.loads(archive.read({"id": "index", "view": []}))
        self.assertIn("Omit view", invalid_index["error"])

    def test_new_file_ranges_append_to_the_existing_evidence_index(self):
        namespace, _ = self._improver(Mock(), Mock())
        archive = namespace["_AttemptEvidence"]()
        arguments = {"command": "view", "path": "task.py"}
        first = {"path": "task.py", "file_sha256": "version", "content": "first",
                 "actual_range": [1, 1], "total_lines": 2, "eof": False}
        second = {**first, "content": "second", "actual_range": [2, 2], "eof": True}
        self.assertEqual(archive.record_source_read("editor", arguments, first, first), ("E1", 1, False))
        self.assertEqual(archive.record("bash", {"command": "pwd"}, {"stdout": "/workspace"}), "E2")
        before = json.loads(archive.read({"id": "index"}))
        self.assertEqual(archive.record_source_read("editor", arguments, second, second), ("E1", 2, False))
        suffix = json.loads(archive.read({"id": "index", "offset": before["total_chars"]}))
        self.assertTrue(suffix["text"].startswith("\nE1 view 2 editor"))
        self.assertEqual(json.loads(archive.read({"id": "E1", "view": 2}))["text"], "second")

    def test_budget_error_propagates_if_only_protected_messages_remain(self):
        chat = Mock(side_effect=ModelContextBudgetError("Fixture context limit reached."))
        call_tool = Mock()
        namespace, context = self._improver(chat, call_tool)
        with self.assertRaisesRegex(ModelContextBudgetError, "Fixture context limit reached."):
            namespace["propose"](context)
        self.assertEqual(chat.call_count, 1)
        call_tool.assert_not_called()


@unittest.skipUnless(_IMAGE, "Set RSI_TEST_WORKER_IMAGE to the model-enabled Docker worker image.")
class PolyglotSourceAccessTests(unittest.TestCase):
    def test_sed_eof_stall_is_logged_replayable_and_search_continues(self):
        source = b"".join(f"# fixture line {line}\n".encode() for line in range(1, 505))
        ends = (504, 505, 506)
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            store = GitVersionStore.initialize(directory / "versions.git")
            _, improver = polyglot_strategies(improve_calls=None)
            root = store.create_root(
                StrategySource("echo", "def solve(value): return value\n"), improver, tools=starter_tools(),
                environment={"reference.py": source},
            )
            log = AttemptLog(directory / "attempts.sqlite3")
            model = Mock()
            model.config.return_value = {"model": "source-eof-fixture"}
            model.chat.side_effect = [
                *(_native_reply({"action": "bash", "arguments": {
                    "command": f"sed -n '500,{end}p' environment/reference.py",
                }}, f"read_{end}") for end in ends),
                _native_reply({"action": "skip"}, "skip"),
            ]
            runtime = DockerStrategyRuntime(store, image=_IMAGE, model=model, max_model_calls=None)
            search = VersionTreeSearch.create(store, directory / "search.sqlite3", root.version.version_id)
            task = TaskRequest("fixture", "Echo the input", 1)
            runner = SearchRoundRunner(
                search, runtime, log, experiment_id="dev", scoring_cases=(task,),
                assess=lambda *_: TaskAssessment(EffectVerdict.NOT_MET, "Fixture feedback."),
                assessor_id="source-eof-fixture",
            )

            stalled = runner.run_next(task)
            record = log.get(stalled.attempt_id)
            self.assertEqual(record.status, AttemptStatus.EXECUTION_FAILED)
            self.assertEqual(record.error_type, "ImproverStalledNoNewEvidence")
            self.assertIn("E1", record.error_message)
            self.assertEqual(model.chat.call_count, 3)
            initial_feedback = model.chat.call_args_list[1].args[0][-1]["content"]
            self.assertIn('"actual_range": [500, 504]', initial_feedback)
            repeated = json.loads(model.chat.call_args_list[2].args[0][-1]["content"])
            self.assertEqual(repeated["actual_range"], [500, 504])
            self.assertEqual(repeated["evidence_id"], "E1")
            self.assertEqual(repeated["new_lines"], 0)
            self.assertNotIn("# fixture line", repeated["message"])

            proposal, = log.worker_calls(stalled.attempt_id)
            results = [event for event in log.tool_events(proposal.call_id) if event["phase"] == "succeeded"]
            self.assertEqual(len(results), len(ends))
            self.assertTrue(all(event["result"]["value"]["file_read"]["eof"] for event in results))
            replay = runtime.replay_worker_call(log, proposal.call_id)
            self.assertTrue(replay.matches, replay)
            self.assertEqual(replay.error_type, record.error_type)

            next_round = runner.run_next(task)
            self.assertEqual(log.get(next_round.attempt_id).status, AttemptStatus.NO_PROPOSAL)


    def test_improver_receives_structured_feedback_and_reads_scoped_evidence_pages(self):
        recorded_error = "ValueError: invalid input at the failing assertion"
        evidence = {
            "status": "fail",
            "test_counts": {"passed": 11, "failed": 1},
            "failed_tests": [{"status": "failed", "id": "test_fixture.py::test_empty_input"}],
            "stdout": "." * 600 + "\n" + recorded_error,
            "exit_code": 1,
        }

        def assess(_task, _observation):
            return TaskAssessment(EffectVerdict.NOT_MET, "The fixture failed its tests.", evidence=evidence)

        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            store = GitVersionStore.initialize(directory / "versions.git")
            _, improver = polyglot_strategies()
            root = store.create_root(
                StrategySource("echo", "def solve(value): return value\n"), improver, tools=starter_tools(),
            )
            log = AttemptLog(directory / "attempts.sqlite3")
            model = Mock()
            model.config.return_value = {"model": "feedback-fixture"}
            runtime = DockerStrategyRuntime(store, image=_IMAGE, model=model)
            task = TaskRequest("fixture", "Echo the input", 1)
            current = runtime.run_task(root.version, task, log, experiment_id="dev", assess=assess,
                                       assessor_id="feedback-fixture")
            other = runtime.run_task(root.version, task, log, experiment_id="other", assess=assess,
                                     assessor_id="feedback-fixture")

            def chat(messages, *, tools, tool_choice):
                if model.chat.call_count == 1:
                    feedback = json.loads(messages[1]["content"])["feedback"]
                    self.assertEqual(feedback["run_id"], current.run_id)
                    self.assertEqual(feedback["test_counts"], evidence["test_counts"])
                    self.assertEqual(feedback["failed_tests"], evidence["failed_tests"])
                    self.assertEqual(feedback["test_exit_code"], 1)
                    self.assertIn("read_task_run", {item["function"]["name"] for item in tools})
                    return {"message": {"role": "assistant", "content": None, "tool_calls": [
                        _tool_call("read_task_run", {"run_id": other.run_id, "field": "assessment"}, "other"),
                        _tool_call("read_task_run",
                                   {"run_id": current.run_id, "field": "assessment", "limit": 512}, "page_one"),
                    ]}}
                if model.chat.call_count == 2:
                    self.assertEqual(messages[-2]["tool_call_id"], "other")
                    self.assertIn("No visible task run", messages[-2]["content"])
                    self.assertEqual(messages[-1]["tool_call_id"], "page_one")
                    first = json.loads(messages[-1]["content"])
                    self.assertEqual(first["next_offset"], 512)
                    self.assertNotIn(recorded_error, first["text"])
                    return _native_reply({"action": "read_task_run", "arguments": {
                        "run_id": current.run_id, "field": "assessment", "offset": first["next_offset"],
                    }}, "page_two")
                second = json.loads(messages[-1]["content"])
                self.assertEqual(second["offset"], 512)
                self.assertIn(recorded_error, second["text"])
                self.assertIsNone(second["next_offset"])
                return _native_reply({"action": "skip"}, "end")

            model.chat.side_effect = chat
            attempt = runtime.improve_task(log, current.run_id)

            self.assertEqual(attempt.status, AttemptStatus.NO_PROPOSAL, attempt.error_message)
            self.assertEqual(model.chat.call_count, 3)

    def test_improver_initial_feedback_includes_missing_attribute_diagnostic(self):
        test_id = "robot_name_test.py::RobotNameTest::test_reset_name"
        failure = {
            "test_id": test_id, "exception_type": "AttributeError",
            "object_type": "Robot", "missing_attribute": "reset",
        }
        evidence = {
            "status": "fail", "test_counts": {"passed": 3, "failed": 1},
            "failed_tests": [{"status": "failed", "id": test_id}],
            "failure_details": [failure],
        }

        def assess(_task, _observation):
            return TaskAssessment(EffectVerdict.NOT_MET, "The fixture failed its tests.", evidence=evidence)

        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            store = GitVersionStore.initialize(directory / "versions.git")
            _, improver = polyglot_strategies()
            root = store.create_root(
                StrategySource("echo", "def solve(value): return value\n"), improver, tools=starter_tools(),
            )
            log = AttemptLog(directory / "attempts.sqlite3")
            model = Mock()
            model.config.return_value = {"model": "missing-attribute-fixture"}
            model.chat.return_value = _native_reply({"action": "skip"}, "end")
            runtime = DockerStrategyRuntime(store, image=_IMAGE, model=model)
            task = TaskRequest("fixture", "Echo the input", 1)

            task_run = runtime.run_task(root.version, task, log, experiment_id="dev", assess=assess,
                                        assessor_id="missing-attribute-fixture")
            attempt = runtime.improve_task(log, task_run.run_id)

            self.assertEqual(attempt.status, AttemptStatus.NO_PROPOSAL, attempt.error_message)
            model.chat.assert_called_once()
            feedback = json.loads(model.chat.call_args.args[0][1]["content"])["feedback"]
            self.assertEqual(feedback["run_id"], task_run.run_id)
            self.assertEqual(feedback["failure_details"], [failure])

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
                _native_reply(view, "view"),
                _native_reply({"action": "rsi_read_evidence", "arguments": {
                    "id": "E1", "offset": 12, "limit": 128,
                }}, "evidence"),
                _native_reply({"action": "skip"}, "skip"),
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
            self.assertFalse(response["truncated"])
            self.assertEqual(model.chat.call_count, 3)
            messages = model.chat.call_args_list[1].args[0]
            self.assertEqual(messages[-1]["content"], "editor result: " + json.dumps(
                {**response, "evidence_id": "E1", "evidence_view": 1}, ensure_ascii=False,
            ))
            evidence_reply = model.chat.call_args.args[0][-1]
            self.assertEqual(evidence_reply["tool_call_id"], "evidence")
            page = json.loads(evidence_reply["content"])
            self.assertEqual(page["id"], "E1")
            self.assertEqual(page["field"], "content")
            self.assertEqual(page["text"], content[12:140])
            self.assertEqual(page["next_offset"], 140)

    def test_bash_streams_over_32_kib_are_retrievable_after_context_compaction(self):
        out_unit, err_unit = "雪\r\nAB", "🧪\n"
        records = {"stdout": out_unit * 10000 + "stdout-end", "stderr": err_unit * 9000 + "stderr-end"}
        script = (
            f"import sys; sys.stdout.buffer.write(({out_unit!r}*10000+'stdout-end').encode()); "
            f"sys.stderr.buffer.write(({err_unit!r}*9000+'stderr-end').encode())"
        )
        received = {}
        stream = "stdout"
        next_offset = None
        requested_compaction = False

        def read_page(field, offset):
            return _native_reply({"action": "rsi_read_evidence", "arguments": {
                "id": "E1", "field": field, "offset": offset, "limit": 4096,
            }}, f"{field}_{offset}")

        def chat(messages, *, tools=None, tool_choice=None):
            nonlocal stream, next_offset, requested_compaction
            if len(messages) == 2:
                return _native_reply({"action": "bash", "arguments": {
                    "command": "python -c " + quote(script),
                }}, "bash")
            reply = messages[-1]
            if reply.get("tool_call_id") == "bash":
                first = json.loads(reply["content"].removeprefix("bash result: "))
                self.assertEqual(first["evidence_id"], "E1")
                self.assertEqual(first["read_tool"], "rsi_read_evidence")
                self.assertEqual(first["exit_code"], 0)
                for name, expected in records.items():
                    self.assertGreater(len(expected.encode()), 32 * 1024)
                    self.assertEqual(first[name], expected[:4096])
                    self.assertFalse(first[f"{name}_truncated"])
                    self.assertEqual(first["output_pages"][name]["total_bytes"], len(expected.encode()))
                    self.assertEqual(first["output_pages"][name]["total_chars"], len(expected))
                    self.assertEqual(first["output_pages"][name]["next_offset"], 4096)
                    received[name] = [first[name]]
                next_offset = 4096
                requested_compaction = True
                raise VLLMContextBudgetError(32760, 32768, 4096, 256)
            if reply["role"] == "user":
                self.assertTrue(requested_compaction)
                self.assertIn("E1 bash", reply["content"])
                self.assertIn("saved streams available by page", reply["content"])
                return read_page(stream, next_offset)
            page = json.loads(reply["content"])
            self.assertEqual((page["id"], page["field"], page["offset"]), ("E1", stream, next_offset))
            self.assertEqual(page["text"], records[stream][next_offset:next_offset + 4096])
            received[stream].append(page["text"])
            next_offset = page["next_offset"]
            if next_offset is not None:
                return read_page(stream, next_offset)
            if stream == "stdout":
                stream, next_offset = "stderr", 4096
                return read_page(stream, next_offset)
            return _native_reply({"action": "skip"}, "end")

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
            model.chat.side_effect = chat
            runtime = DockerStrategyRuntime(store, image=_IMAGE, model=model, max_model_calls=None)
            run = runtime.run_task(root.version, TaskRequest("fixture", "Echo the input", 1), log)

            attempt = runtime.improve_task(log, run.run_id)

            self.assertEqual(attempt.status, AttemptStatus.NO_PROPOSAL, attempt.error_message)
            self.assertEqual({name: "".join(parts) for name, parts in received.items()}, records)
            (call,) = log.worker_calls(attempt.attempt_id)
            starts = [event["tool"] for event in log.tool_events(call.call_id) if event["phase"] == "start"]
            self.assertEqual(starts, ["bash"])

    def test_repeated_paged_file_read_keeps_full_source_evidence(self):
        source = "".join(f"# 雪 line {line:03d} " + "fixture " * 9 + "\n" for line in range(1, 701))
        self.assertGreater(len(source.encode()), 32 * 1024)
        source_path = "environment/large-source.py"
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            store = GitVersionStore.initialize(directory / "versions.git")
            _, improver = polyglot_strategies(improve_calls=None)
            root = store.create_root(
                StrategySource("echo", "def solve(value): return value\n"), improver,
                tools=starter_tools(), environment={"large-source.py": source.encode()},
            )
            log = AttemptLog(directory / "attempts.sqlite3")
            model = Mock()
            model.config.return_value = {"model": "source-eof-paging-fixture"}
            model.chat.side_effect = [
                _native_reply({"action": "bash", "arguments": {
                    "command": f"cat {source_path} 2>/dev/null | tail -750",
                }}, "first"),
                _native_reply({"action": "bash", "arguments": {
                    "command": f"cat {source_path} 2>/dev/null | tail -800",
                }}, "duplicate"),
                _native_reply({"action": "rsi_read_evidence", "arguments": {
                    "id": "E1", "field": "stdout", "offset": 4096, "limit": 128,
                }}, "page"),
                _native_reply({"action": "skip"}, "end"),
            ]
            runtime = DockerStrategyRuntime(store, image=_IMAGE, model=model, max_model_calls=None)
            run = runtime.run_task(root.version, TaskRequest("fixture", "Echo the input", 1), log)
            attempt = runtime.improve_task(log, run.run_id)

            self.assertEqual(attempt.status, AttemptStatus.NO_PROPOSAL, attempt.error_message)
            self.assertEqual(model.chat.call_count, 4)
            first, repeated, page = (request.args[0][-1]["content"] for request in model.chat.call_args_list[1:])
            preview = json.loads(first.removeprefix("bash result: "))
            self.assertEqual(preview["file_read"]["actual_range"], [1, 700])
            self.assertEqual(preview["file_read"]["total_lines"], 700)
            self.assertTrue(preview["file_read"]["eof"])
            self.assertEqual(preview["evidence_id"], "E1")
            self.assertEqual(preview["stdout"], source[:4096])
            self.assertEqual(preview["output_pages"]["stdout"]["next_offset"], 4096)
            notice = json.loads(repeated)
            self.assertEqual(notice["evidence_id"], "E1")
            self.assertEqual(notice["actual_range"], [1, 700])
            self.assertEqual(notice["new_lines"], 0)
            self.assertNotIn("stdout", notice)
            evidence = json.loads(page)
            self.assertEqual(evidence["id"], "E1")
            self.assertEqual(evidence["offset"], 4096)
            self.assertEqual(evidence["text"], source[4096:4224])
            self.assertEqual(evidence["next_offset"], 4224)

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
            self.assertCountEqual((item["function"]["name"] for item in model.definitions[0]),
                                  ("bash", "editor", "rsi_submit", "rsi_skip", "rsi_read_evidence", "read_task_run"))

            (root_call,) = log.worker_calls(attempt.attempt_id)
            end_events = [event for event in log.tool_events(root_call.call_id) if event["phase"] == "succeeded"]
            self.assertEqual([event["tool"] for event in end_events], ["editor", "editor", "bash", "editor"])
            for event, path in zip(end_events[:2], (_GUIDE, _FRAMEWORK_FILE), strict=True):
                content = "".join(environment[path].decode("utf-8").splitlines(keepends=True)[:8])
                self.assertEqual(event["result"]["value"]["content"], content)
            self.assertEqual(end_events[2]["result"]["value"]["exit_code"], 0)
            self.assertTrue(end_events[3]["result"]["value"]["changed"])
            self.assertEqual(end_events[3]["result"]["value"]["symbol"], "solve")

            child = store.load(attempt.child_version_id)
            self.assertEqual(child.version.parent_id, root.version.version_id)
            self.assertEqual(child.environment[_FRAMEWORK_FILE], environment[_FRAMEWORK_FILE] + b"\n"
                             + _SOURCE_MARKER.encode("utf-8"))
            self.assertEqual(store.load(root.version.version_id).environment[_FRAMEWORK_FILE], environment[_FRAMEWORK_FILE])
            self.assertIn(_TOOL_NAME, child.tools.sources)

            child_run = runtime.run_task(child.version, task, log, experiment_id="dev")
            self.assertEqual(child_run.observation.output, 2)
            second = runtime.improve_task(log, child_run.run_id)
            self.assertEqual(second.status, AttemptStatus.NO_PROPOSAL, second.error_message)
            child_prompt = json.loads(model.requests[4][1]["content"])
            self.assertCountEqual(child_prompt["tools"], ("bash", "editor", _TOOL_NAME))
            self.assertIn(_TOOL_NAME, {item["function"]["name"] for item in model.definitions[4]})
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
