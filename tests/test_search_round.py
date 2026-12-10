"""Kill a real coordinator process at durable round boundaries, then resume."""

import os
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent
import unittest
from unittest.mock import patch

from rsi_framework.attempt_log import AttemptLog, AttemptStatus
from rsi_framework.core import Proposal, TaskRequest
from rsi_framework.docker_runtime import (
    DockerExecutionError, DockerStrategyRuntime, FatalImproverError, ImproverStalledNoNewEvidence, _WorkerImage,
)
from rsi_framework.effect_evidence import EffectAssessment, EffectVerdict, TaskAssessment
from rsi_framework.git_store import GitVersionStore, StrategySource
from rsi_framework.polyglot_formal_search import _freeze_checkpoints
from rsi_framework.search import SearchPolicy, VersionTreeSearch
from rsi_framework.search_round import SearchRoundRunner
from rsi_framework.starter_tools import starter_tools


_IMAGE = os.environ.get("RSI_TEST_WORKER_IMAGE")
_PROJECT = Path(__file__).resolve().parents[1]
_TASK = StrategySource("count", "def solve(values):\n    return {'count': len(values)}\n")
_IMPROVER = StrategySource("improve", dedent('''\
    from rsi_framework.core import ExpectedEffect, ImprovementDecision, PatchProposal
    from rsi_framework.tools import call_tool
    from rsi_framework.workspace import workspace_patch

    def propose(context):
        order = context.work_order
        assert order.feedback["assessment"]["verdict"] == "not_met"
        call_tool("editor", {"command": "str_replace", "path": "task.py",
                            "old_str": "len(values)", "new_str": "len(set(values))"})
        check = call_tool("bash", {"command": "python -c 'import task; assert task.solve([1, 1]) == dict(count=1)'"})
        assert check["exit_code"] == 0, check
        effect = ExpectedEffect("distinct", "task", "count", "Count each distinct value once.")
        decision = ImprovementDecision("Count distinct values", {area: "Checked." for area in order.editable_areas},
                                       ("task_strategy",))
        return PatchProposal(context.parent.version_id, "Deduplicate before counting.", workspace_patch(),
                             (effect,), decision=decision)
    '''))


def _case(values):
    return TaskRequest("distinct-count", "Count the distinct integers.", values, output_format="count")


_DEVELOPMENT = _case([7, 7])
_SCORING = (_case([1]), _case([2, 2, 3]))


def _assess(task, observation):
    expected = {"count": len(set(task.task_input))}
    assert observation.error is None, observation.error
    verdict = EffectVerdict.MET if observation.output == expected else EffectVerdict.NOT_MET
    return TaskAssessment(verdict, "Compared the distinct count.", expected)


def _assess_effects(effects, candidate, parent):
    assert parent.output == {"count": 2}, parent.output
    verdict = EffectVerdict.MET if candidate.output == {"count": 1} else EffectVerdict.NOT_MET
    return [EffectAssessment(effects[0].effect_id, verdict, "Compared the original case.",
                             {"parent": parent.output, "candidate": candidate.output})]


def _open(directory):
    store = GitVersionStore(directory / "versions.git")
    search = VersionTreeSearch(store, directory / "search.sqlite3")
    runtime = DockerStrategyRuntime(store, image=_IMAGE)
    log = AttemptLog(directory / "attempts.sqlite3")
    runner = SearchRoundRunner(search, runtime, log, experiment_id="development", scoring_cases=_SCORING,
                               assess=_assess, assessor_id="distinct-v1", assess_effects=_assess_effects)
    return store, search, runtime, log, runner


def _crash(directory, boundary):
    _, search, runtime, _, runner = _open(directory)
    if boundary == "archive":
        improve_task = runtime.improve_task

        def stop_after_archive(*args, **kwargs):
            attempt = improve_task(*args, **kwargs)
            assert attempt.status is AttemptStatus.ARCHIVED, attempt.error_message
            os._exit(21)

        with patch.object(runtime, "improve_task", stop_after_archive):
            runner.run_next(_DEVELOPMENT)
    elif boundary == "during-scoring":
        run_task = runtime.run_task

        def stop_after_scoring_case(*args, **kwargs):
            result = run_task(*args, **kwargs)
            if result.experiment_id.startswith("score-"):
                assert result.assessment.verdict is EffectVerdict.MET
                os._exit(24)
            return result

        with patch.object(runtime, "run_task", stop_after_scoring_case):
            runner.resume_pending()
    else:
        finish_step = search.finish_step

        def stop_at_settlement(*args, **kwargs):
            if boundary == "before-settle":
                os._exit(22)
            finish_step(*args, **kwargs)
            os._exit(23)

        with patch.object(search, "finish_step", stop_at_settlement):
            runner.resume_pending()
    raise AssertionError(f"Did not reach crash boundary {boundary!r}.")


def _task_runs(directory):
    with closing(sqlite3.connect(directory / "attempts.sqlite3")) as connection:
        return tuple(connection.execute("SELECT run_id, version_id, experiment_id FROM task_runs ORDER BY rowid"))


class SearchRoundFailureTests(unittest.TestCase):
    @staticmethod
    def _run_local_worker(_, request, history, trace, tool_events):
        result = subprocess.run(
            [sys.executable, "-B", "-m", "rsi_framework._docker_worker"],
            input=request + b"\n", capture_output=True, timeout=10,
        )
        if result.returncode:
            raise DockerExecutionError(result.stderr.decode("utf-8", errors="replace"))
        return result.stdout

    def test_only_fatal_strategy_errors_remove_the_parent(self):
        for source, fatal, error_type in (
            ("def propose(context): return undefined_name\n", True, FatalImproverError),
            ("from rsi_framework.core import HistoryQueryError\n"
             "def propose(context): raise HistoryQueryError('Model service unavailable')\n",
             False, DockerExecutionError),
            ("from rsi_framework.core import ImproverStalledNoNewEvidence\n"
             "def propose(context): raise ImproverStalledNoNewEvidence('Repeated tool call')\n",
             False, ImproverStalledNoNewEvidence),
        ):
            with self.subTest(error=error_type.__name__), TemporaryDirectory() as temporary:
                directory = Path(temporary)
                store = GitVersionStore.initialize(directory / "versions.git")
                root = store.create_root(_TASK, _IMPROVER)
                root_id = root.version.version_id
                improver = StrategySource(_IMPROVER.name, source)
                proposal = Proposal(root_id, "Change the improver.", improvement_strategy=improver.reference)
                child = store.create_child(proposal, improvement_source=improver)
                child_id = child.version.version_id
                search = VersionTreeSearch.create(store, directory / "search.sqlite3", root_id,
                                                  policy=SearchPolicy(exploration_interval=100), root_reward=0.0)
                search.finish_step(search.next_step().step_id, child_version_id=child_id, reward=1.0)
                search.finish_step(search.next_step().step_id)
                runtime = DockerStrategyRuntime(store)
                log = AttemptLog(directory / "attempts.sqlite3")
                runner = SearchRoundRunner(search, runtime, log, experiment_id="development",
                                           scoring_cases=_SCORING, assess=_assess, assessor_id="distinct-v1")
                image = _WorkerImage("sha256:" + "a" * 64, True, True, True, True, True)
                with (patch.object(runtime, "_inspect_worker_image", return_value=image),
                      patch.object(runtime, "_run_attached", side_effect=self._run_local_worker),
                      patch("rsi_framework.docker_runtime._docker", return_value=subprocess.CompletedProcess([], 0))):
                    result = runner.run_next(_DEVELOPMENT)
                self.assertEqual(result.search_result.step.parent_version_id, child_id)
                self.assertEqual(log.get(result.attempt_id).error_type, error_type.__name__)
                self.assertEqual(result.search_result.fatal_parent, fatal)

                reopened = VersionTreeSearch(store, search.path)
                expected = root_id if fatal else child_id
                self.assertEqual(reopened.best_version().version_id, expected)
                self.assertEqual(reopened.next_step().parent_version_id, expected)
                self.assertEqual(store.load(child_id).commit, child.commit)
                checkpoints = _freeze_checkpoints(root, 0.0, [
                    {"round": 1, "child_version_id": child_id, "child_score": 1.0},
                    {"round": 3, "parent_version_id": child_id, "fatal_parent": fatal, "child_score": None},
                ], (1, 3), store.load)
                self.assertEqual([row["version_id"] for row in checkpoints], [child_id, expected])


@unittest.skipUnless(_IMAGE, "Set RSI_TEST_WORKER_IMAGE to the workspace-enabled Docker worker image.")
class SearchRoundCrashTests(unittest.TestCase):
    def crash(self, directory, boundary, exit_code):
        environment = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (
            str(_PROJECT), os.environ.get("PYTHONPATH"),
        )))}
        result = subprocess.run(
            [sys.executable, "-B", str(Path(__file__).resolve()), "--crash", str(directory), boundary],
            env=environment, cwd=_PROJECT, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, exit_code, result.stdout + result.stderr)

    def test_resumes_the_same_round_across_archive_and_both_settlement_boundaries(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            store = GitVersionStore.initialize(directory / "versions.git")
            root = store.create_root(_TASK, _IMPROVER, tools=starter_tools())
            root_id = root.version.version_id
            VersionTreeSearch.create(store, directory / "search.sqlite3", root_id, root_reward=0.5)

            self.crash(directory, "archive", 21)
            store, search, _, log, runner = _open(directory)
            archived, = log.list_attempts(experiment_id="development")
            child_id = archived.child_version_id
            child = store.load(child_id)
            self.assertEqual(child.version.parent_id, root_id)
            self.assertEqual(search.history(), ())
            self.assertEqual(_task_runs(directory), ((archived.task_run_id, root_id, "development"),))
            (proposal_call,) = log.worker_calls(archived.attempt_id)

            self.crash(directory, "during-scoring", 24)
            partial_runs = _task_runs(directory)
            self.assertEqual(len(partial_runs), 3)
            self.assertEqual(search.history(), ())

            self.crash(directory, "before-settle", 22)
            all_runs = _task_runs(directory)
            self.assertEqual(len(all_runs), 4)
            self.assertEqual(all_runs[:3], partial_runs)
            self.assertEqual([run[1] for run in all_runs], [root_id, child_id, child_id, child_id])
            self.assertEqual([run[2] for run in all_runs[:2]], ["development", "development"])
            self.assertNotIn("development", [run[2] for run in all_runs[2:]])
            self.assertEqual(search.history(), ())
            self.assertEqual(log.list_attempts(experiment_id="development"), (archived,))
            self.assertEqual(log.worker_calls(archived.attempt_id), (proposal_call,))
            self.assertEqual(len(log.list_experiences(experiment_id="development", kind="success")), 1)

            self.crash(directory, "after-settle", 23)
            self.assertEqual(_task_runs(directory), all_runs)
            settled, = search.history()
            recovered = runner.resume_pending()
            self.assertEqual(recovered.search_result, settled)
            self.assertEqual(recovered.attempt_id, archived.attempt_id)
            self.assertEqual(recovered.parent_run_id, archived.task_run_id)
            self.assertEqual(recovered.verification_run_ids, (all_runs[1][0],))
            self.assertEqual(recovered.score_run_ids, tuple(run[0] for run in all_runs[2:]))
            self.assertEqual(settled.child_version_id, child_id)
            self.assertEqual(settled.reward, 1.0)
            self.assertEqual(search.stats(root_id).samples, 1)
            self.assertEqual(search.stats(root_id).mean_reward, 1.0)
            self.assertCountEqual(store.list_version_ids(), (root_id, child_id))
            self.assertEqual(_task_runs(directory), all_runs)
            self.assertIsNone(runner.resume_pending())


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--crash":
        _crash(Path(sys.argv[2]), sys.argv[3])
    else:
        unittest.main()
