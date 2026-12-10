"""Exercise formal checkpoints and resume with real Git and a deterministic worker."""

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent
import unittest
from unittest.mock import patch

from rsi_framework.attempt_log import AttemptLog
from rsi_framework.core import TaskRequest
from rsi_framework.docker_runtime import DockerStrategyRuntime, _WorkerImage
from rsi_framework.effect_evidence import EffectVerdict, TaskAssessment
from rsi_framework.git_store import GitVersionStore, StrategySource
from rsi_framework.polyglot import POLYGLOT_ASSESSOR_ID, POLYGLOT_DEVELOPMENT_ASSESSOR_ID
from rsi_framework.polyglot_formal_search import run_search
from rsi_framework.search import SearchPhase, VersionTreeSearch
from rsi_framework.search_round import SearchRoundRunner


_IMAGE = os.environ.get("RSI_TEST_WORKER_IMAGE")
_DEVELOPMENT = "python__development"
_DEVELOPMENT_BRANCH = "python__development_branch"
_SCORING = "python__scoring"
_TASK = StrategySource("task", "def solve(data):\n    return 0\n")
_IMPROVER = StrategySource("improver", dedent('''\
    from re import search

    from rsi_framework.core import ExpectedEffect, ImprovementDecision, PatchProposal
    from rsi_framework.tools import call_tool
    from rsi_framework.workspace import workspace_patch

    def propose(context):
        old = search(r"return (\\d+)", context.sources.task).group(1)
        increment = 2 if context.work_order.task.task_id == "python__development_branch" else 1
        call_tool("editor", {"path": "task.py", "command": "str_replace",
                             "old_str": "return " + old, "new_str": "return " + str(int(old) + increment)})
        effect = ExpectedEffect("original-case-pass", "task", "original Polyglot development case",
                                "The original development case passes the pinned Polyglot tests.")
        decision = ImprovementDecision("Raise the output",
                                       {area: "Considered." for area in context.work_order.editable_areas},
                                       ("task_strategy",))
        return PatchProposal(context.parent.version_id, "Raise output by one.", workspace_patch(),
                             (effect,), decision=decision)
    '''))


class _Dataset:
    def manifest(self, *, development, scoring, holdout):
        assert development == (_DEVELOPMENT,)
        assert scoring == (_SCORING,)
        assert holdout == ()
        return {"revision": "fixture-revision", "archive_sha256": "fixture-digest"}

    def task(self, case):
        return TaskRequest(case, "Return a positive integer", {"instance_id": case})


class _BranchingDataset(_Dataset):
    def manifest(self, *, development, scoring, holdout):
        assert development == (_DEVELOPMENT, _DEVELOPMENT_BRANCH)
        return super().manifest(development=(_DEVELOPMENT,), scoring=scoring, holdout=holdout)


class _Model:
    def config(self):
        return {"model": "fixture"}


def _assess(task, observation):
    assert type(observation.output) is int, observation.error
    verdict = EffectVerdict.MET if observation.output > 0 else EffectVerdict.NOT_MET
    return TaskAssessment(verdict, "Checked positive output.")


class _DiagnosticAssessor:
    def __init__(self):
        self.development_outputs = []

    def __call__(self, task, observation):
        return _assess(task, observation)

    def assess_development(self, task, observation):
        assert task.task_id == _DEVELOPMENT, task.task_id
        self.development_outputs.append(observation.output)
        return replace(_assess(task, observation), evidence={"development_only": True})


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class PolyglotFractionalSearchTests(unittest.TestCase):
    @staticmethod
    def _run_local_worker(_, request, history, trace, tool_events):
        # Each real worker normally receives its own Docker /tmp mount.
        launcher = dedent("""\
            from pathlib import Path
            import sys
            from rsi_framework import workspace
            from rsi_framework._docker_worker import main

            workspace._ROOT = Path(sys.argv[1])
            main()
            """)
        with TemporaryDirectory() as temporary:
            result = subprocess.run(
                [sys.executable, "-B", "-c", launcher, str(Path(temporary) / "workspace")],
                input=request + b"\n", capture_output=True, timeout=15,
            )
        if result.returncode:
            raise AssertionError(result.stderr.decode("utf-8", errors="replace"))
        return result.stdout.splitlines()[-1]

    def test_fractional_reward_changes_uct_selection_and_checkpoint(self):
        def assess(task, observation):
            if task.task_id != _SCORING:
                return _assess(task, observation)
            self.assertIsNone(observation.error)
            passed = (1, 2, 3, 3)[observation.output]
            return TaskAssessment(EffectVerdict.NOT_MET, "Some tests still fail.", evidence={
                "status": "fail", "exit_code": 1, "test_counts": {"passed": passed, "failed": 4 - passed},
            })

        image = _WorkerImage(
            "sha256:" + "a" * 64, history=True, trace=True, tools=True, environment=True,
            work_order=True, workspace=True, model=True,
        )
        options = {
            "image": image.image_id, "development_schedule": (_DEVELOPMENT, _DEVELOPMENT_BRANCH, _DEVELOPMENT),
            "scoring": (_SCORING,), "max_rounds": 3, "checkpoints": (0, 1, 2, 3), "assessor": assess,
        }
        dense = {"score_mode": "test_pass_fraction", "scoring_test_totals": {_SCORING: 4}}
        fixture_strategies = "rsi_framework.polyglot_formal_search.polyglot_strategies"
        with (TemporaryDirectory() as temporary,
              patch(fixture_strategies, return_value=(_TASK, _IMPROVER)),
              patch.object(DockerStrategyRuntime, "_inspect_worker_image", return_value=image),
              patch.object(DockerStrategyRuntime, "_run_attached", side_effect=self._run_local_worker),
              patch("rsi_framework.docker_runtime._docker", return_value=subprocess.CompletedProcess([], 0))):
            directory = Path(temporary)
            binary = run_search(directory / "binary", _BranchingDataset(), _Model(), **options)
            fractional = run_search(directory / "fractional", _BranchingDataset(), _Model(), **options, **dense)

            def reopen(arm):
                lineage = directory / arm
                return VersionTreeSearch(GitVersionStore(lineage / "versions.git"), lineage / "search.sqlite3")

            binary_history = reopen("binary").history()
            search = reopen("fractional")
            history = search.history()
            self.assertEqual([item.reward for item in binary_history], [0.0, 0.0, 0.0])
            self.assertEqual([item.reward for item in history], [0.5, 0.75, 0.75])
            for arm_history in (binary_history, history):
                self.assertIs(arm_history[2].step.phase, SearchPhase.UCT)
                self.assertNotEqual(arm_history[0].child_version_id, arm_history[1].child_version_id)
            self.assertEqual(binary_history[2].step.parent_version_id, binary_history[0].child_version_id)
            self.assertEqual(history[2].step.parent_version_id, history[1].child_version_id)
            root = search.stats(search.root_version_id)
            self.assertEqual((root.reward, root.samples), (0.25, 3))
            self.assertAlmostEqual(root.mean_reward, 2 / 3)
            expanded = search.stats(history[1].child_version_id)
            self.assertEqual((expanded.samples, expanded.mean_reward), (2, 0.75))
            self.assertEqual([point["search_score"] for point in binary["checkpoints"]], [0.0] * 4)
            self.assertEqual([point["search_score"] for point in fractional["checkpoints"]], [0.25, 0.5, 0.75, 0.75])
            self.assertEqual(fractional["checkpoints"][-1]["version_id"], history[1].child_version_id)
            for changed in ({}, {**dense, "scoring_test_totals": {_SCORING: 5}}):
                with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "original experimental configuration"):
                    run_search(directory / "fractional", _BranchingDataset(), _Model(), **options, **changed)
            self.assertEqual(
                run_search(directory / "fractional", _BranchingDataset(), _Model(), **options, **dense), fractional,
            )


@unittest.skipUnless(_IMAGE, "Set RSI_TEST_WORKER_IMAGE for the formal search integration.")
class PolyglotFormalSearchTests(unittest.TestCase):
    def test_resumes_lineage_and_freezes_first_best_at_each_checkpoint(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            options = {
                "image": _IMAGE, "development_schedule": (_DEVELOPMENT,) * 3, "scoring": (_SCORING,),
                "max_rounds": 3, "checkpoints": (0, 1, 2, 3), "assessor": _assess, "max_model_calls": 16,
            }
            original_run_next = SearchRoundRunner.run_next

            def stop_after_first_round(runner, development_task):
                result = original_run_next(runner, development_task)
                self.assertEqual(result.search_result.step.step_id, 1)
                raise InterruptedError("Interrupted before writing the per-round projection.")

            with (patch("rsi_framework.polyglot_formal_search.polyglot_strategies", return_value=(_TASK, _IMPROVER)) as strategies,
                  patch.object(SearchRoundRunner, "run_next", stop_after_first_round)):
                with self.assertRaises(InterruptedError):
                    run_search(directory, _Dataset(), _Model(), **options)
            strategies.assert_called_once_with(improve_calls=16)
            root_scoring = _read(directory / "root-scoring.json")
            self.assertFalse((directory / "checkpoints.json").exists())

            diagnostic_assessor = _DiagnosticAssessor()
            options["assessor"] = diagnostic_assessor
            final = run_search(directory, _Dataset(), _Model(), **options)
            self.assertEqual(diagnostic_assessor.development_outputs, [])
            self.assertNotIn("development_assessor_id", _read(directory / "search-config.json"))
            self.assertEqual(final["stop_reason"], "max_rounds")
            self.assertEqual(final["rounds_completed"], 3)
            self.assertEqual(_read(directory / "root-scoring.json"), root_scoring)
            first, second, third = _read(directory / "rounds.json")["rounds"]
            child = first["child_version_id"]
            self.assertEqual(second["duplicate_version_id"], child)
            self.assertEqual(third["parent_version_id"], child)
            self.assertEqual(third["child_depth"], 2)
            self.assertEqual(third["parent_child_delta"], 0.0)
            self.assertEqual([row["search_score"] for row in final["checkpoints"]], [0.0, 1.0, 1.0, 1.0])
            self.assertEqual([row["version_id"] for row in final["checkpoints"][1:]], [child, child, child])
            self.assertEqual(run_search(directory, _Dataset(), _Model(), **options), final)
            log = AttemptLog(directory / "attempts.sqlite3")
            self.assertEqual(len(log.list_experiences(experiment_id="poly-formal-dev", kind="success")), 2)

    def test_diagnostics_are_scoped_to_development_and_its_verification(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            assessor = _DiagnosticAssessor()
            with patch("rsi_framework.polyglot_formal_search.polyglot_strategies", return_value=(_TASK, _IMPROVER)):
                final = run_search(
                    directory, _Dataset(), _Model(), image=_IMAGE, development_schedule=(_DEVELOPMENT,),
                    scoring=(_SCORING,), max_rounds=1, checkpoints=(0, 1), assessor=assessor,
                )

            self.assertEqual(assessor.development_outputs, [0, 1])
            self.assertEqual([point["search_score"] for point in final["checkpoints"]], [0.0, 1.0])
            self.assertEqual(_read(directory / "search-config.json")["development_assessor_id"],
                             POLYGLOT_DEVELOPMENT_ASSESSOR_ID)
            log = AttemptLog(directory / "attempts.sqlite3")
            (row,) = _read(directory / "rounds.json")["rounds"]
            for case in (row["developer_case"], *row["verification"]):
                run = log.task_run_with_assessment(case["run_id"])
                self.assertEqual(run.assessor_id, POLYGLOT_DEVELOPMENT_ASSESSOR_ID)
                self.assertEqual(run.assessment.evidence, {"development_only": True})
            for case in (*_read(directory / "root-scoring.json")["cases"], *row["online_scoring"]):
                run = log.task_run_with_assessment(case["run_id"])
                self.assertEqual(run.assessor_id, POLYGLOT_ASSESSOR_ID)
                self.assertIsNone(run.assessment.evidence)
