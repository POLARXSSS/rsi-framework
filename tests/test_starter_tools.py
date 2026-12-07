"""Check the tool manifest and the editor/Bash workspace with a real worker image."""

from hashlib import sha256
import os
from pathlib import Path
from shlex import quote
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent
import unittest
from unittest.mock import patch

from rsi_framework import _starter_bash, _starter_editor

from rsi_framework.attempt_log import AttemptLog, AttemptStatus
from rsi_framework.core import AgentVersion, ImprovementContext
from rsi_framework.docker_runtime import DockerStrategyRuntime
from rsi_framework.git_store import GitVersionStore, StrategySource
from rsi_framework.starter_tools import starter_tools
from rsi_framework.tool_output import _install_tool_outputs, read_tool_output


_WORKER_IMAGE = os.environ.get("RSI_TEST_WORKER_IMAGE")
_TASK = StrategySource("task", "def solve(value):\n    return value + 1\n")
_IMPROVER = StrategySource("improver", "def propose(context):\n    return None\n")
_EDITING_IMPROVER = StrategySource("improver", dedent('''\
    from rsi_framework.core import PatchProposal
    from rsi_framework.tools import call_tool
    from rsi_framework.workspace import workspace_patch

    def propose(context):
        def edit(command, path, **arguments):
            return call_tool("editor", {"command": command, "path": path, **arguments})

        try:
            edit("view", "task.py", view_range=[])
        except ValueError as error:
            assert "Omit view_range" in str(error), str(error)
        else:
            raise AssertionError("Editor accepted an empty view range")
        before = edit("view", "task.py", view_range=[2, 2])
        assert before["content"] == "    return value + 1\\n", before
        edit("str_replace", "task.py", old_str="+ 1", new_str="+ 99")
        edit("undo_edit", "task.py")
        edit("create", "environment/transient.txt", file_text="discard this draft\\n")
        edit("undo_edit", "environment/transient.txt")
        edit("insert", "task.py", insert_line=0, new_str="# Checked in the candidate workspace")
        entry_point = edit("view_symbol", "task.py", symbol="solve")
        assert entry_point["content"] == "def solve(value):\\n    return value + 1\\n", entry_point
        edit("replace_symbol", "task.py", symbol="solve", new_str="def solve(value):\\n    return value + 2")
        check = call_tool("bash", {"command": (
            "python -c 'import task; assert task.solve(5) == 7' && "
            "test ! -e environment/transient.txt && "
            "printf 'from Bash\\\\n' > environment/bash-note.txt && "
            "printf '\\\\000\\\\377' > environment/executable.bin && chmod +x environment/executable.bin && "
            "git add task.py && git -c user.name=Test -c user.email=test@localhost commit -qm draft && "
            "printf checked"
        )})
        assert check["exit_code"] == 0 and check["stdout"] == "checked", check
        note = edit("view", "environment/bash-note.txt")
        assert note["content"] == "from Bash\\n", note
        return PatchProposal(context.parent.version_id, "Use editor and Bash in one draft", workspace_patch())
    '''))


@unittest.skipUnless(os.name == "posix" and Path("/bin/bash").is_file(), "Bash worker tests require POSIX Bash.")
class StarterBashCaptureTests(unittest.TestCase):
    def test_stdout_and_stderr_keep_metadata_for_full_capture_beyond_32_kib(self):
        stdout = "甲🙂\n" * 13000
        stderr = "尾\r\n" * 11000
        program = (
            "import sys; "
            "sys.stdout.buffer.write((chr(0x7532) + chr(0x1f642) + chr(10)).encode() * 13000); "
            "sys.stderr.buffer.write((chr(0x5c3e) + chr(13) + chr(10)).encode() * 11000)"
        )
        command = f"{quote(sys.executable)} -c {quote(program)}"
        with (TemporaryDirectory() as directory, _install_tool_outputs(),
              patch.object(_starter_bash, "workspace_root", return_value=directory)):
            result = _starter_bash.run({"command": command})
            self.assertEqual(result["exit_code"], 0)
            self.assertFalse(result["timed_out"])
            for name, expected in {"stdout": stdout, "stderr": stderr}.items():
                with self.subTest(stream=name):
                    self.assertFalse(result[f"{name}_truncated"])
                    self.assertEqual(result[name], expected[:4096])
                    data = expected.encode()
                    digest = sha256(data).hexdigest()
                    self.assertEqual(result["output_pages"][name], {
                        "sha256": digest, "total_bytes": len(data),
                        "total_chars": len(expected), "next_offset": 4096,
                    })
                    parts = [result[name]]
                    offset = result["output_pages"][name]["next_offset"]
                    while offset is not None:
                        page = read_tool_output(digest, offset, 4096)
                        parts.append(page["text"])
                        offset = page["next_offset"]
                    self.assertEqual("".join(parts), expected)

    def test_timeout_preserves_output_from_before_termination(self):
        with (TemporaryDirectory() as directory, _install_tool_outputs(),
              patch.object(_starter_bash, "_TIMEOUT_SECONDS", 0.5),
              patch.object(_starter_bash, "workspace_root", return_value=directory)):
            result = _starter_bash.run({"command": "printf started; printf warning >&2; exec sleep 5"})

        self.assertEqual(result, {
            "exit_code": None, "timed_out": True,
            "stdout": "started", "stderr": "warning",
            "stdout_truncated": False, "stderr_truncated": False,
        })

    def test_capture_fails_explicitly_if_worker_storage_is_full(self):
        with (TemporaryDirectory() as directory, _install_tool_outputs(),
              patch.object(_starter_bash, "workspace_root", return_value=directory),
              patch.object(_starter_bash.ToolOutput, "write", side_effect=OSError("No space left on device"))):
            with self.assertRaisesRegex(RuntimeError, "retain complete Bash stdout.*No space left"):
                _starter_bash.run({"command": "printf started; exec sleep 5"})


class StarterToolRegistryTests(unittest.TestCase):
    def test_root_tool_seed_is_versioned_and_the_existing_default_stays_empty(self):
        with TemporaryDirectory() as directory:
            store = GitVersionStore.initialize(Path(directory) / "versions.git")
            default_root = store.create_root(_TASK, _IMPROVER)
            registry = starter_tools()
            seeded = store.create_root(_TASK, _IMPROVER, tools=registry, environment={"settings.txt": b"seed\n"})
            restored = store.load(seeded.version.version_id)

            self.assertEqual(default_root.version, AgentVersion(_TASK.reference, _IMPROVER.reference))
            self.assertEqual(default_root.tools.catalog("improvement"), [])
            self.assertIsNone(restored.version.parent_id)
            self.assertEqual(restored.version.tools_revision, registry.revision)
            self.assertEqual(restored.environment["settings.txt"], b"seed\n")
            self.assertEqual(set(restored.tools.sources), {"editor", "bash"})
            self.assertEqual({item["name"] for item in restored.tools.catalog("improvement")}, {"editor", "bash"})
            self.assertEqual(restored.tools.catalog("task"), [])
            declarations = {tool["name"]: tool["parameters"] for tool in restored.tools.catalog("improvement")}
            editor = declarations["editor"]
            view_range = editor["properties"]["view_range"]
            self.assertNotIn("view_range", editor["required"])
            self.assertEqual(view_range["items"], {"type": "integer"})
            self.assertEqual((view_range["minItems"], view_range["maxItems"]), (2, 2))
            self.assertIn("[next_line,-1]", view_range["description"])
            self.assertEqual(declarations["bash"]["properties"]["command"]["minLength"], 1)

    def test_editor_uses_omission_for_first_page_and_next_line_for_continuation(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "large.txt"
            lines = [f"{number:03} sample line\n" for number in range(2000)]
            path.write_text("".join(lines), encoding="utf-8", newline="\n")
            first = _starter_editor._view(path, "large.txt", None)
            self.assertTrue(first["truncated"])
            next_line = first["next_line"]
            continued = _starter_editor._view(path, "large.txt", [next_line, -1])
            self.assertEqual(first["content"] + continued["content"],
                             "".join(lines[:continued["next_line"] - 1]))
            self.assertEqual(continued["start_line"], next_line)
            self.assertEqual(continued["file_sha256"], first["file_sha256"])
            with self.assertRaisesRegex(ValueError, "Omit view_range"):
                _starter_editor._view(path, "large.txt", [])


class SourceReadMetadataTests(unittest.TestCase):
    def test_editor_distinguishes_a_page_from_the_end_of_the_file(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "task.py"
            path.write_text("first\nsecond\nthird\n", encoding="utf-8", newline="\n")
            with patch.object(_starter_editor, "_VIEW_LIMIT", 9):
                first = _starter_editor._view(path, "task.py", None)
                second = _starter_editor._view(path, "task.py", [first["next_line"], 3])
                final = _starter_editor._view(path, "task.py", [second["next_line"], 500])
            empty = _starter_editor._view(path, "task.py", [4, 500])

        self.assertEqual(first["actual_range"], [1, 1])
        self.assertEqual(second["actual_range"], [2, 2])
        self.assertEqual(final["actual_range"], [3, 3])
        self.assertEqual(final["total_lines"], 3)
        self.assertEqual(final["content_sha256"], sha256(b"third\n").hexdigest())
        self.assertFalse(first["eof"])
        self.assertTrue(final["eof"])
        self.assertIsNone(empty["actual_range"])
        self.assertTrue(empty["eof"])

    @unittest.skipUnless(os.name == "posix" and Path("/bin/bash").is_file(), "Bash worker tests require POSIX Bash.")
    def test_bash_checks_the_actual_lines_and_file_version_for_known_reads(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "task.py"
            path.write_bytes(b"first\r\nsecond\r\nthird")
            with (patch.object(_starter_bash, "workspace_root", lambda: root),
                  patch.object(_starter_bash, "workspace_path", lambda name: root / name)):
                first = _starter_bash.run({"command": "sed -n '2,3p' task.py"})
                repeated = _starter_bash.run({"command": "sed -n '2,500p' task.py"})
                tail = _starter_bash.run({"command": "cat task.py 2>/dev/null | tail -2"})
                whole = _starter_bash.run({"command": "tail -n 50 task.py"})
                path.write_bytes(b"FIRST\r\nsecond\r\nthird")
                changed = _starter_bash.run({"command": "sed -n '2,500p' task.py"})
                computed = _starter_bash.run({"command": "sed -n '2,500p' task.py | cat"})

        reading = first["file_read"]
        self.assertEqual(first["stdout"], "second\r\nthird")
        self.assertEqual(reading["content_sha256"], sha256(b"second\r\nthird").hexdigest())
        self.assertEqual(reading["actual_range"], [2, 3])
        self.assertTrue(reading["eof"])
        self.assertEqual(repeated["file_read"], reading)
        self.assertEqual(tail["file_read"], reading)
        self.assertEqual(whole["file_read"]["actual_range"], [1, 3])
        self.assertEqual(changed["stdout"], first["stdout"])
        self.assertNotEqual(changed["file_read"]["file_sha256"], reading["file_sha256"])
        self.assertNotIn("file_read", computed)

    @unittest.skipUnless(os.name == "posix" and Path("/bin/bash").is_file(), "Bash worker tests require POSIX Bash.")
    def test_bash_file_provenance_checks_raw_bytes_beyond_the_first_page(self):
        content = b"header\r\n" + b"raw \xff tail\r\n" * 6000
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "task.py").write_bytes(content)
            with (_install_tool_outputs(),
                  patch.object(_starter_bash, "workspace_root", lambda: root),
                  patch.object(_starter_bash, "workspace_path", lambda name: root / name)):
                result = _starter_bash.run({"command": "cat task.py"})
                page = result["output_pages"]["stdout"]
                last = read_tool_output(page["sha256"], page["total_chars"] - 10, 10)

        raw_sha = sha256(content).hexdigest()
        self.assertEqual(result["stdout"], content.decode("utf-8", errors="replace")[:4096])
        self.assertFalse(result["stdout_truncated"])
        self.assertEqual(page["total_bytes"], len(content))
        self.assertEqual(last["text"], content.decode("utf-8", errors="replace")[-10:])
        self.assertEqual(result["file_read"], {
            "path": "task.py",
            "file_sha256": raw_sha,
            "content_sha256": raw_sha,
            "actual_range": [1, 6001],
            "total_lines": 6001,
            "eof": True,
        })
        self.assertEqual(page["sha256"], raw_sha)


class PythonSymbolEditorTests(unittest.TestCase):
    def test_replaces_a_decorated_method_with_a_whole_definition_and_preserves_literals(self):
        source = (
            "class Strategy:\r\n"
            "    @(\r\n"
            "        property\r\n"
            "    )\r\n"
            "    def prompt(self):\r\n"
            "        return 'old'\r\n"
            "\r\n"
            "    def keep(self):\r\n"
            "        return 4"
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "task.py"
            path.write_bytes(source.encode())
            editor = _starter_editor._symbol_operation
            arguments = {"symbol": "Strategy.prompt"}

            viewed = editor("view_symbol", path, "task.py", arguments)
            self.assertEqual(viewed["start_line"], 2)
            self.assertEqual(viewed["end_line"], 6)
            self.assertEqual(viewed["content"], "".join(source.splitlines(keepends=True)[1:6]))

            new_source = "@property\ndef prompt(self):\n    return '''first\nsecond'''"
            with patch.object(_starter_editor, "remember_edit") as remember_edit:
                edited = editor("replace_symbol", path, "task.py", {**arguments, "new_str": new_source})
                self.assertTrue(edited["changed"])
                remember_edit.assert_called_once()
            updated = path.read_bytes()
            self.assertIn(b"    @property\r\n    def prompt(self):\r\n        return '''first\r\nsecond'''", updated)
            self.assertTrue(updated.endswith(b"    def keep(self):\r\n        return 4"))
            namespace = {}
            exec(compile(updated, "test-editor", "exec"), namespace)
            strategy = namespace["Strategy"]()
            self.assertEqual(strategy.prompt, "first\nsecond")
            self.assertEqual(strategy.keep(), 4)

    def test_invalid_or_ambiguous_symbol_replacement_does_not_write(self):
        source = (
            b"class Strategy:\n"
            b"    def solve(self): return 1\n"
            b"    def solve(self): return 2\n"
            b"def keep(): return 3"
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "task.py"
            path.write_bytes(source)
            editor = _starter_editor._symbol_operation
            cases = (
                ("Strategy.solve", "def solve(self): return 4", "More than one Python definition"),
                ("Strategy.missing", "def missing(self): return 4", "No Python definition named"),
                ("keep", "def different(): return 4", "definition named 'keep'"),
                ("keep", "def keep(): return 4\nvalue = 1", "definition named 'keep'"),
                ("keep", "def keep(): nonlocal missing", "would make task.py invalid"),
            )
            with patch.object(_starter_editor, "remember_edit") as remember_edit:
                for symbol, new_source, message in cases:
                    with self.subTest(symbol=symbol, new_source=new_source):
                        with self.assertRaisesRegex(ValueError, message):
                            editor("replace_symbol", path, "task.py", {"symbol": symbol, "new_str": new_source})
                        self.assertEqual(path.read_bytes(), source)
                remember_edit.assert_not_called()


@unittest.skipUnless(_WORKER_IMAGE, "Set RSI_TEST_WORKER_IMAGE to the workspace-enabled Docker worker image.")
class StarterToolWorkerTests(unittest.TestCase):
    def test_editor_and_bash_share_an_isolated_draft_and_replay(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            store = GitVersionStore.initialize(directory / "versions.git")
            root = store.create_root(
                _TASK, _EDITING_IMPROVER, tools=starter_tools(),
                environment={".gitattributes": b"*.txt text eol=lf\n", "settings.txt": b"seed\r\n"},
            )
            log = AttemptLog(directory / "attempts.sqlite3")
            runtime = DockerStrategyRuntime(store, image=_WORKER_IMAGE)

            result = runtime.attempt_improvement(ImprovementContext(root.version), log)
            self.assertEqual(result.status, AttemptStatus.ARCHIVED, result.error_message)
            child = store.load(result.child_version_id)
            self.assertEqual(child.version.parent_id, root.version.version_id)
            self.assertEqual(child.tools.revision, root.tools.revision)
            self.assertEqual(child.environment["bash-note.txt"], b"from Bash\n")
            self.assertEqual(child.environment["settings.txt"], b"seed\r\n")
            self.assertEqual(child.environment["executable.bin"], b"\x00\xff")
            self.assertIn("executable.bin", child.environment_executable)
            self.assertNotIn("transient.txt", child.environment)
            self.assertIn("# Checked in the candidate workspace", child.task_source.source)
            self.assertEqual(runtime.solve(root.version, 5), 6)
            self.assertEqual(runtime.solve(child.version, 5), 7)
            self.assertEqual(store.load(root.version.version_id), root)

            proposal, = log.worker_calls(result.attempt_id)
            events = log.tool_events(proposal.call_id)
            starts = [event["tool"] for event in events if event["phase"] == "start"]
            self.assertEqual(starts, ["editor"] * 9 + ["bash", "editor"])
            replay = runtime.replay_worker_call(log, proposal.call_id)
            self.assertTrue(replay.matches, replay)
            self.assertTrue(replay.tool_matches, replay)
            self.assertCountEqual(store.list_version_ids(), (root.version.version_id, child.version.version_id))


if __name__ == "__main__":
    unittest.main()
