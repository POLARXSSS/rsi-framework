"""Checks for pinned Polyglot task inputs and host-side judgment."""

import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from rsi_framework import polyglot
from rsi_framework.effect_evidence import EffectVerdict, TaskObservation


class PolyglotTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp.cleanup)
        self.archive = Path(self._temp.name) / "poly.zip"
        with zipfile.ZipFile(self.archive, "w") as output:
            for language, exercise in (("python", "first"), ("go", "first"), ("python", "second")):
                prefix = f"polyglot-benchmark-{polyglot.POLYGLOT_REVISION}/{language}/exercises/practice/{exercise}"
                files = {"solution": ["answer.py"], "test": ["test_answer.py"], "example": [".meta/example.py"]}
                for name, contents in {
                    ".meta/config.json": json.dumps({"files": files}),
                    ".docs/instructions.md": "Answer the exercise.\n",
                    "answer.py": "raise NotImplementedError\n",
                    "test_answer.py": "# private tests\n",
                    ".meta/example.py": "# private reference\n",
                }.items():
                    output.writestr(f"{prefix}/{name}", contents)
        self.digest = hashlib.sha256(self.archive.read_bytes()).hexdigest()

    def _dataset(self) -> polyglot.PolyglotDataset:
        with patch.object(polyglot, "POLYGLOT_ARCHIVE_SHA256", self.digest):
            return polyglot.PolyglotDataset(self.archive)

    def test_digest_and_task_privacy(self) -> None:
        with self.assertRaises(ValueError):
            polyglot.PolyglotDataset(self.archive)
        dataset = self._dataset()
        task = dataset.task("python__first")
        self.assertEqual(task.goal, "Answer the exercise.")
        self.assertEqual(task.task_input["files"], {"answer.py": "raise NotImplementedError\n"})
        self.assertNotIn("private", json.dumps(task.task_input))

    def test_split_cannot_reuse_translated_exercise(self) -> None:
        dataset = self._dataset()
        with self.assertRaises(ValueError):
            dataset.manifest(development=("go__first",), scoring=("python__first",), holdout=("python__second",))

    def test_judge_accepts_only_solution_paths_and_reports_evidence(self) -> None:
        dataset = self._dataset()
        assessor = polyglot.PolyglotPythonAssessor(dataset)
        task = dataset.task("python__first")
        invalid = TaskObservation("version", 0, {"files": {"test_answer.py": "pass\n"}})
        with patch.object(polyglot, "_run_tests") as run:
            self.assertEqual(assessor(task, invalid).evidence["status"], "invalid")
            run.assert_not_called()

        digest = "sha256:" + "1" * 64
        submission = TaskObservation("version", 0, {"files": {"answer.py": "answer = 1\n"}})
        with (
            patch.object(polyglot.subprocess, "check_output", return_value=digest + "\n"),
            patch.object(polyglot, "_run_tests", return_value=(0, {
                "stdout": "1 passed in 0.01s", "stderr": "", "stdout_truncated": False,
            })),
        ):
            assessment = assessor(task, submission)
        self.assertIs(assessment.verdict, EffectVerdict.MET)
        self.assertEqual(assessment.evidence["image_digest"], digest)
        self.assertIn("test_answer.py", assessment.evidence["test_sha256"])
        self.assertEqual(assessment.evidence["test_counts"], {"passed": 1})


if __name__ == "__main__":
    unittest.main()
