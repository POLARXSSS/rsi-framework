import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsi_framework.core import Proposal, TaskRequest
from rsi_framework.effect_evidence import EffectVerdict, TaskAssessment, TaskObservation
from rsi_framework.git_store import GitVersionStore, StrategySource
from rsi_framework.polyglot_formal_evaluation import run_holdout
from rsi_framework.vllm_client import VLLMClient


class FormalHoldoutTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        store = GitVersionStore.initialize(self.directory / "versions.git")
        root = store.create_root(
            StrategySource("echo", "def solve(value): return value\n"),
            StrategySource("improve", "def propose(context): return None\n"),
        )
        updated = StrategySource("increment", "def solve(value): return value + 1\n")
        child = store.create_child(
            Proposal(root.version.version_id, "Change the task output.", task_strategy=updated.reference),
            task_source=updated,
        )
        self.root_id, self.child_id = root.version.version_id, child.version.version_id
        self.commits = {self.root_id: root.commit, self.child_id: child.commit}
        self.checkpoints = {
            "checkpoints": [
                {"round": 0, "version_id": self.root_id, "commit": root.commit, "search_score": 0.0},
                {"round": 5, "version_id": self.child_id, "commit": child.commit, "search_score": 0.5},
                {"round": 10, "version_id": self.child_id, "commit": child.commit, "search_score": 0.5},
            ],
            "terminal_checkpoint": {
                "round": 12, "version_id": self.child_id, "commit": child.commit, "search_score": 0.5,
            },
        }
        self._freeze_checkpoints()
        self.holdout = ("python__example-one", "python__example-two")
        self.model = VLLMClient("http://127.0.0.1:9999/v1", "fixture")
        self.image = "sha256:" + "a" * 64
        self.dataset = SimpleNamespace(task=lambda key: TaskRequest(key, "Return an answer.", key))
        self.finished = {}
        self.total_calls = []
        self.abort_on = None

    def _freeze_checkpoints(self):
        (self.directory / "checkpoints.json").write_text(json.dumps(self.checkpoints), encoding="utf-8")

    def _runtime(self, store, **config):
        return SimpleNamespace(
            _inspect_worker_image=lambda: SimpleNamespace(image_id=self.image), run_task=self._run_task,
        )

    def _run_task(self, version, task, log, *, assess, assessor_id, experiment_id, plan_id):
        self.assertEqual(log.path.name, "holdout.sqlite3")
        self.total_calls.append((plan_id, experiment_id, version.version_id, task.task_id))
        if len(self.total_calls) == self.abort_on:
            raise KeyboardInterrupt
        if plan_id in self.finished:
            return self.finished[plan_id]
        root = version.version_id == self.root_id
        assessment = TaskAssessment(
            (
                EffectVerdict.NOT_MET if root else EffectVerdict.MET
            ) if task.task_id == self.holdout[0] else EffectVerdict.INCONCLUSIVE,
            "Fixed test verdict.", evidence={"status": "fixture"},
        )
        result = SimpleNamespace(
            version_id=version.version_id, commit=self.commits[version.version_id], image_id=self.image,
            run_id=plan_id, assessment=assessment, assessor_error=None,
            observation=TaskObservation(version.version_id, 2),
        )
        self.finished[plan_id] = result
        return result

    def _evaluate(self, **settings):
        with patch(
            "rsi_framework.polyglot_formal_evaluation.DockerStrategyRuntime", side_effect=self._runtime,
        ):
            return run_holdout(self.directory, self.dataset, self.model, image=self.image,
                               holdout=self.holdout, **settings)

    def test_reuses_case_plans_and_pairs_results_without_counting_unknown_as_failure(self):
        self.abort_on = 3
        with self.assertRaises(KeyboardInterrupt):
            self._evaluate()
        report_path = self.directory / "holdout.json"
        partial = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertFalse(partial["complete"])
        self.assertEqual(len(partial["evaluations"][self.root_id]["cases"]), 2)

        result = self._evaluate()
        self.assertTrue(result["complete"])
        self.assertEqual(len(self.finished), 4)
        self.assertEqual(len(self.total_calls), 7)
        self.assertEqual(self.total_calls[:3], self.total_calls[3:6])
        by_experiment = {call[1] for call in self.total_calls}
        self.assertEqual(len(by_experiment), 4)
        child = result["evaluations"][self.child_id]
        self.assertEqual((child["passed"], child["unknown"], child["score"]), (1, 1, None))
        self.assertEqual(child["vs_root"]["net_passes"], 1)
        self.assertEqual(child["vs_root"]["new_passes"], [self.holdout[0]])
        self.assertEqual(child["vs_root"]["paired_unknown"], 1)
        self.assertIsNone(child["vs_root"]["paired_score_delta"])
        self.assertEqual(result["terminal_checkpoint"]["round"], 12)
        self.assertEqual(self._evaluate(), result)
        self.assertEqual(len(self.total_calls), 7)
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            self._evaluate(worker_timeout=1200)

    def test_rejects_checkpoint_with_changed_commit_before_model_execution(self):
        self.checkpoints["checkpoints"][1]["commit"] = "0" * 40
        self._freeze_checkpoints()
        with self.assertRaisesRegex(ValueError, "checkpoint commit"):
            self._evaluate()
        self.assertEqual(self.total_calls, [])


if __name__ == "__main__":
    unittest.main()
