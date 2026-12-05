"""Check the tool manifest and the editor/Bash workspace with a real worker image."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
import unittest

from rsi_framework.attempt_log import AttemptLog, AttemptStatus
from rsi_framework.core import AgentVersion, ImprovementContext
from rsi_framework.docker_runtime import DockerStrategyRuntime
from rsi_framework.git_store import GitVersionStore, StrategySource
from rsi_framework.starter_tools import starter_tools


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

        before = edit("view", "task.py", view_range=[2, 2])
        assert before["content"] == "    return value + 1\\n", before
        edit("str_replace", "task.py", old_str="+ 1", new_str="+ 99")
        edit("undo_edit", "task.py")
        edit("create", "environment/transient.txt", file_text="discard this draft\\n")
        edit("undo_edit", "environment/transient.txt")
        edit("insert", "task.py", insert_line=0, new_str="# Checked in the candidate workspace")
        edit("str_replace", "task.py", old_str="+ 1", new_str="+ 2")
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
            self.assertEqual(starts, ["editor"] * 7 + ["bash", "editor"])
            replay = runtime.replay_worker_call(log, proposal.call_id)
            self.assertTrue(replay.matches, replay)
            self.assertTrue(replay.tool_matches, replay)
            self.assertCountEqual(store.list_version_ids(), (root.version.version_id, child.version.version_id))


if __name__ == "__main__":
    unittest.main()
