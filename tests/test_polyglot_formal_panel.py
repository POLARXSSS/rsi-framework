import json
from collections import Counter
from dataclasses import asdict
from difflib import unified_diff
from functools import lru_cache, partial
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import formal_polyglot
from rsi_framework.core import ExpectedEffect, ImprovementDecision, PatchProposal, TaskRequest
from rsi_framework.docker_runtime import DockerStrategyRuntime, _WorkerImage
from rsi_framework.effect_evidence import EffectVerdict, TaskAssessment, TaskObservation
from rsi_framework.git_store import GitVersionStore, StrategySource
from rsi_framework.polyglot_formal_panel import PANEL_PROTOCOL, _Panels
from rsi_framework.polyglot_panel_execution import PolyglotPanelExecutor
from rsi_framework.search import SearchPolicy


_SPLITS = {
    name: [f"python__{prefix}{index}" for index in range(size)]
    for name, prefix, size in (("development", "dev", 10), ("scoring", "select", 8), ("holdout", "held", 16))
}
_DEV = _SPLITS["development"]
_IMAGE = "sha256:" + "a" * 64


def _solver(variant):
    return StrategySource("task", f"def solve(task):\n    return {variant!r}\n")


class _Assessor:
    @staticmethod
    def assess_development(task, observation):
        assert task.task_id in _DEV
        return _Assessor()(task, observation)

    def __call__(self, task, observation):
        phase, variant = observation.output
        counts = {
            "dev": (1, 2, 3, 4, 2),
            "selection": (1, 4, 2, 4, 3),
            "holdout": (1, 3, 2, 4, 3),
        }
        passed = counts[phase][variant]
        verdict = EffectVerdict.MET if passed == 4 else EffectVerdict.NOT_MET
        return TaskAssessment(verdict, "Compared pinned tests.", evidence={
            "status": "pass" if passed == 4 else "fail", "exit_code": int(passed != 4),
            "test_counts": {"passed": passed, "failed": 4 - passed},
        })


class _Runtime(DockerStrategyRuntime):
    def __init__(self, store, calls, **config):
        super().__init__(store, **config)
        self.fixture = calls
        self._load_version = lru_cache(maxsize=None)(store.load)

    def _inspect_worker_image(self, image=None):
        return _WorkerImage(_IMAGE, True, True, True, True)

    def run_task(self, version, task, log, *, assess, assessor_id, experiment_id, plan_id, isolate_history):
        assert isolate_history
        try:
            return log.task_run_with_assessment(plan_id)
        except KeyError:
            pass
        phase = experiment_id.split("-", 2)[1]
        expected = {"dev": "development", "selection": "scoring", "holdout": "holdout"}
        assert task.task_id in _SPLITS[expected[phase]]
        assert log.path.name == ("attempts.sqlite3" if phase == "dev" else f"{phase}.sqlite3")
        assert experiment_id == f"panel-{phase}-{plan_id}"
        current = self._load_version(version.version_id)
        variant = int(current.task_source.source.split()[-1])
        with self.fixture.lock:
            if self.fixture.interrupt and (phase, variant, task.task_id) == ("dev", 2, _DEV[0]):
                self.fixture.interrupt = False
                raise InterruptedError("Interrupted while measuring a new child.")
            self.fixture.measured[phase, version.version_id, task.task_id] += 1
        log.begin_task_run(
            task, experiment_id=experiment_id, version_id=version.version_id, commit=current.commit,
            image_id=_IMAGE, profile="fixture", timeout_seconds=None, max_output_bytes=4096,
            request_json="{}", assessor_id=assessor_id, candidate_attempt_id=None, baseline_run_id=None,
            run_id=plan_id,
        )
        result = TaskObservation(version.version_id, duration_ms=1, output=[phase, variant])
        log.record_task_observation(plan_id, result)
        log.record_task_assessment(plan_id, assessment=assess(task, result))
        return log.task_run_with_assessment(plan_id)

    def propose(self, context, *, _history, _capture):
        order = context.work_order
        panel = order.feedback["development_panel"]
        assert [case["case_id"] for case in panel] == _DEV
        assert [bool(case.get("baseline")) for case in panel] == [context.parent.parent_id is not None] * len(_DEV)
        choices = _history._read("list_attempts", {})
        focus = _DEV.index(order.task.task_id)
        assert len(choices) == (0 if focus < 2 else 2)
        with self.fixture.lock:
            self.fixture.proposals.append((focus, context.parent.version_id, tuple(case["run_id"] for case in panel)))
        self.fixture.barriers[focus // 2].wait(timeout=10)
        before = self._store.load(context.parent.version_id).task_source.source
        after = _solver(focus + 1).source
        diff = "".join(unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True),
                                    fromfile="a/task.py", tofile="b/task.py"))
        return PatchProposal(
            context.parent.version_id, f"Fixture variant {focus + 1}.", diff,
            (ExpectedEffect("variant", "task", "solver", "Select a fixture variant."),),
            ImprovementDecision("Try a new variant", {area: "Checked the panel." for area in order.editable_areas},
                                ("task_strategy",)),
        )


class FormalDevelopmentPanelTests(unittest.TestCase):
    def test_only_unmeasured_cases_get_a_new_plan_after_infrastructure_recovers(self):
        fixture = SimpleNamespace(lock=Lock(), measured=Counter(), interrupt=False)
        dataset = SimpleNamespace(task=lambda case: TaskRequest(case, "Solve this example.", {"instance_id": case}))
        endpoint = "http://127.0.0.1:9020/v1"
        cases = tuple(_DEV[:2])

        class IntermittentAssessor(_Assessor):
            failed = 0

            def assess_development(self, task, observation):
                if task.task_id == cases[0] and self.failed < 2:
                    self.failed += 1
                    return TaskAssessment(EffectVerdict.INCONCLUSIVE, "Fixture judge unavailable.")
                return super().assess_development(task, observation)

        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            store = GitVersionStore.initialize(directory / "versions.git")
            archived = store.create_root(_solver(0), StrategySource("improver", "def propose(context): return None\n"))
            version_id = archived.version.version_id
            runtime = _Runtime(store, fixture, image=_IMAGE)
            with PolyglotPanelExecutor([(endpoint, runtime)]) as executor:
                panels = _Panels(directory, store, dataset, IntermittentAssessor(), executor,
                                 {case: 4 for case in cases})
                with self.assertRaisesRegex(RuntimeError, "remain unmeasured"):
                    panels.evaluate("dev", [version_id], cases)
                result = panels.evaluate("dev", [version_id], cases)[version_id]
                self.assertEqual(result["test_pass_fraction"], 0.25)
                self.assertEqual(len(result["cases"][cases[0]]["attempt_run_ids"]), 3)
                self.assertEqual(len(result["cases"][cases[1]]["attempt_run_ids"]), 1)
                self.assertEqual(fixture.measured, Counter({
                    ("dev", version_id, cases[0]): 3, ("dev", version_id, cases[1]): 1,
                }))

    def test_disjoint_panels_resume_and_select_after_search(self):
        self.fixture = SimpleNamespace(
            lock=Lock(), measured=Counter(), proposals=[], barriers=(Barrier(2), Barrier(2)), interrupt=True,
        )
        dataset = SimpleNamespace(task=lambda case: TaskRequest(case, "Solve this example.", {"instance_id": case}))
        endpoints = ("http://127.0.0.1:9011/v1", "http://127.0.0.1:9012/v1")
        clients = [SimpleNamespace(base_url=url, config=lambda url=url: {"endpoint": url}) for url in endpoints]
        config = {
            "protocol": PANEL_PROTOCOL, "benchmark": {"splits": _SPLITS},
            "lineages": {"29": {"development_schedule": _DEV[:4], "endpoints": list(endpoints)}},
            "panel_test_totals": {case: 4 for split in _SPLITS.values() for case in split},
            "case_slots_per_endpoint": 1, "judge_slots": 2, "parallel_rollouts": 2,
            "worker_image": _IMAGE, "worker_timeout": None, "max_model_calls": 16,
            "max_rounds": 4, "checkpoints": [0, 2, 4], "search_budget_seconds": 120,
            "search_policy": asdict(SearchPolicy(exploration_interval=10)),
        }
        runtime = partial(_Runtime, calls=self.fixture)
        with (TemporaryDirectory() as temporary,
              patch.object(formal_polyglot, "_dependencies", return_value=(dataset, clients, _Assessor())),
              patch.object(formal_polyglot, "run_panel_search",
                           partial(formal_polyglot.run_panel_search, runtime_factory=runtime)),
              patch.object(formal_polyglot, "run_panel_evaluation",
                           partial(formal_polyglot.run_panel_evaluation, runtime_factory=runtime)),
              patch("rsi_framework.polyglot_formal_panel.polyglot_strategies",
                    return_value=(_solver(0), StrategySource("improver", "def propose(context): return None\n"))),
              patch("rsi_framework.polyglot_formal_panel._framework_environment", return_value={})):
            directory = Path(temporary)
            (directory / "experiment.json").write_text(json.dumps(config), encoding="utf-8")
            lineage = directory / "lineage-29"
            with self.assertRaises((ValueError, FileNotFoundError)):
                formal_polyglot.select(directory, "29")
            with self.assertRaisesRegex(InterruptedError, "measuring a new child"):
                formal_polyglot.search(directory, "29")
            self.assertEqual(len(self.fixture.proposals), 2)
            search = formal_polyglot.search(directory, "29")
            self.assertEqual(search["rounds_completed"], 4)
            self.assertEqual(formal_polyglot.search(directory, "29"), search)
            root, first, second, third, fourth = [item["version_id"] for item in search["candidate_pool"]]
            self.assertEqual(search["checkpoints"][-1]["version_id"], third)
            expected_dev = Counter(("dev", version, case)
                                   for version in (root, first, second, third, fourth) for case in _DEV)
            self.assertEqual(self.fixture.measured, expected_dev)
            proposals = sorted(self.fixture.proposals)
            self.assertEqual([parent for _, parent, _ in proposals], [root, root, second, first])
            self.assertEqual(proposals[0][2], proposals[1][2])
            rounds = json.loads((lineage / "rounds.json").read_bytes())["rounds"]
            for row in rounds:
                self.assertEqual(set(row["verification"]["cases"]), set(_DEV))
            for _, parent, ids in proposals:
                saved = json.loads((lineage / "panels" / "dev" / f"{parent}.json").read_bytes())
                self.assertEqual(ids, tuple(saved["cases"][case]["run_id"] for case in _DEV))

            pool = formal_polyglot.freeze(directory)
            self.assertEqual(pool["lineages"]["29"]["candidates"], search["candidate_pool"])
            with self.assertRaises((ValueError, FileNotFoundError)):
                formal_polyglot.holdout(directory, "29")
            self._reject_modified_artifact(lineage / "checkpoints.json", formal_polyglot.select, directory)
            selection = formal_polyglot.select(directory, "29")
            self.assertEqual(formal_polyglot.select(directory, "29"), selection)
            self.assertEqual(set(selection["evaluations"]), {root, first, second, third, fourth})
            expected_selection = Counter(("selection", version, case) for version in selection["evaluations"]
                                         for case in _SPLITS["scoring"])
            self.assertEqual(self.fixture.measured, expected_dev + expected_selection)

            selected = formal_polyglot.freeze_selection(directory)
            self.assertEqual(selected["lineages"]["29"]["selected"]["version_id"], first)
            self.assertEqual(formal_polyglot.freeze_selection(directory), selected)
            self._reject_modified_artifact(lineage / "selection.json", formal_polyglot.holdout, directory)
            holdout = formal_polyglot.holdout(directory, "29")
            self.assertEqual(formal_polyglot.holdout(directory, "29"), holdout)
            self.assertEqual(set(holdout["evaluations"]), {root, first})
            expected_holdout = Counter(("holdout", version, case) for version in (root, first)
                                       for case in _SPLITS["holdout"])
            self.assertEqual(self.fixture.measured, expected_dev + expected_selection + expected_holdout)
            self.assertEqual(formal_polyglot.report(directory)["lineages"]["29"]["holdout"], holdout)

    def _reject_modified_artifact(self, path, phase, directory):
        original = path.read_bytes()
        try:
            path.write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "changed after"):
                phase(directory, "29")
        finally:
            path.write_bytes(original)
