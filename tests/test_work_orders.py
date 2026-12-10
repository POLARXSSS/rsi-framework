import json
from dataclasses import asdict
from difflib import unified_diff
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsi_framework.attempt_log import AttemptLog, AttemptStatus
from rsi_framework.core import ExpectedEffect, ImprovementDecision, PatchProposal, Proposal, TaskRequest
from rsi_framework.docker_runtime import DockerExecutionError, DockerStrategyRuntime, _WorkerImage
from rsi_framework.effect_evidence import EffectAssessment, EffectVerdict, TaskAssessment, TaskFailureKind, TaskObservation
from rsi_framework.git_store import GitVersionStore, StrategySource
from rsi_framework.history_service import HistoryService
from rsi_framework.recovery import RecoveryStore
from rsi_framework.work_orders import _development_result, improvement_work_order


class LocalWorkerRuntime(DockerStrategyRuntime):
    """Exercise the real worker protocol without requiring a Docker daemon."""

    def _inspect_worker_image(self, image=None):
        return _WorkerImage("sha256:" + "a" * 64, True, True, True, True, True, True)

    def _execute_request(self, image, request, history, *, trace=None, recovery_id=None, tool_events=None):
        with subprocess.Popen(
            [sys.executable, "-B", "-u", "-m", "rsi_framework._docker_worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        ) as worker:
            try:
                worker.stdin.write(request + b"\n")
                worker.stdin.flush()
                for line in worker.stdout:
                    frame = json.loads(line)
                    if history is None and trace is None and tool_events is None:
                        return frame
                    if frame["type"] == "result":
                        return frame["value"]
                    if frame["type"] == "tool_event":
                        tool_events(frame)
                        continue
                    if frame["type"] == "trace_event":
                        trace("strategy", frame)
                        continue
                    worker.stdin.write(history.reply(frame))
                    worker.stdin.flush()
                raise DockerExecutionError(worker.stderr.read().decode("utf-8", errors="replace"))
            finally:
                if worker.poll() is None:
                    worker.stdin.close()
                    try:
                        worker.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        worker.kill()
                        worker.wait()


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        base = Path(self.directory.name)
        self.log = AttemptLog(base / "attempts.sqlite3")
        self.store = GitVersionStore.initialize(base / "versions.git")
        self.root = self.store.create_root(
            StrategySource("task", "def solve(number): return number + 1\n"),
            StrategySource("meta", "def propose(context): return None\n"),
        )

    def test_resuming_parent_child_comparison_reuses_the_parent(self):
        runtime = LocalWorkerRuntime(self.store)
        updated = StrategySource("task", "def solve(number): return number + 2\n")
        proposal = Proposal(
            self.root.version.version_id, "Increase the output", task_strategy=updated.reference,
            expected_effects=(ExpectedEffect("increase", "task", "output", "increase by one"),),
        )
        attempt_id = self.log.begin(self.root.version.version_id)
        self.log.record_proposal(attempt_id, proposal)
        child = self.store.create_child(
            proposal, task_source=updated,
            on_prepared=lambda version: self.log.record_candidate(attempt_id, version.version_id),
        )
        self.log.finish(attempt_id, AttemptStatus.ARCHIVED, duration_ms=0, child_commit=child.commit)

        def assess(effects, actual, baseline):
            self.assertEqual((baseline.output, actual.output), (11, 12))
            return [EffectAssessment("increase", EffectVerdict.MET, "output increased", {"difference": 1})]

        original = runtime._observe_task

        def interrupt_child(archived, task_input, capture):
            if capture.phase == "child":
                raise KeyboardInterrupt
            return original(archived, task_input, capture)

        with patch.object(runtime, "_observe_task", side_effect=interrupt_child), self.assertRaises(KeyboardInterrupt):
            runtime.evaluate_improvement(self.log, attempt_id, 10, assess, compare_parent=True)
        journal = RecoveryStore(self.log)
        plan, = journal.list_pending()
        parent, = self.log.worker_calls(attempt_id)
        fresh = LocalWorkerRuntime(self.store)
        with patch.object(fresh, "_recover_container"):
            result, = fresh.resume_run(self.log, plan.plan_id, assess=assess)
        self.assertEqual(result.execution_id, plan.plan_id)
        self.assertEqual(self.log.worker_calls(attempt_id)[0], parent)
        self.assertEqual([call.phase for call in self.log.worker_calls(attempt_id)], ["parent", "child"])
        self.assertTrue(journal.get(plan.plan_id).completed)

    def test_resuming_task_assessment_preserves_the_first_error(self):
        runtime = LocalWorkerRuntime(self.store)
        task = TaskRequest("arithmetic", "Return one more than the input", 10)

        def broken(task, actual):
            raise RuntimeError("assessor failed")

        with self.assertRaisesRegex(RuntimeError, "assessor failed"):
            runtime.run_task(self.root.version, task, self.log, assess=broken, assessor_id="test")
        journal = RecoveryStore(self.log)
        plan, = journal.list_pending()

        def fixed(task, actual):
            return TaskAssessment(EffectVerdict.MET, "verified", expected=11)

        with patch.object(runtime, "_execute_request", side_effect=AssertionError("unexpected worker")):
            run = runtime.resume_run(self.log, plan.plan_id, assess=fixed, assessor_id="test-fixed")
        self.assertEqual(run.assessment.verdict, EffectVerdict.MET)
        self.assertEqual(run.observation.output, 11)
        self.assertIn("assessor failed", self.log.task_run(run.run_id).assessor_error)
        self.assertTrue(journal.get(plan.plan_id).completed)


TASK_SOURCE = '''
def solve_task(order):
    assert order.task.goal
    assert "get_task_run" in {tool["name"] for tool in order.tools}
    if order.progress["last_verified_run_id"]:
        verified = order.history.get_task_run(order.progress["last_verified_run_id"])
        assert verified["assessment"]["verdict"] == "met", verified
        page = order.history.read_task_run(verified["run_id"], field="observation", limit=16)
        assert page["offset"] == 0 and page["next_offset"] == 16, page
    if probe := order.task.task_input.get("probe"):
        assert order.history.get_task_run(probe) is None
        assert order.history.read_task_run(probe, field="observation") is None
    return {"total": sum(item["price"] for item in order.task.task_input["orders"] if item["paid"])}

def solve(data):
    return data
'''

IMPROVER_SOURCE = '''
from difflib import unified_diff
from rsi_framework.core import ExpectedEffect, ImprovementDecision, PatchProposal

def propose(context):
    order = context.work_order
    if order is None:
        return None
    assert order.feedback["assessment"]["expected"] == {"total": 50}
    assert order.feedback["observation"]["output"] == {"total": 80}
    assert len(order.regression_cases) == 2
    previous = context.history.get_task_run(order.progress["last_verified_run_id"])
    assert previous["observation"]["output"] == {"total": 50}
    before = context.sources.task
    after = before.replace("if True", 'if item["paid"] and item["price"] != 10')
    if before == after:
        return None
    patch = "".join(unified_diff(
        before.splitlines(keepends=True), after.splitlines(keepends=True),
        fromfile="a/task.py", tofile="b/task.py",
    ))
    decision = ImprovementDecision(
        "Restore the cancellation filter",
        {area: "The failure is in the task calculation." for area in order.editable_areas},
        ("task_strategy",),
        tuple(item["run_id"] for item in order.regression_cases),
    )
    return PatchProposal(context.parent.version_id, "Restore the filter.", patch, (
        ExpectedEffect("total", "task", "paid total", "The total is 50."),
    ), decision=decision)
'''


class WorkOrderTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        self.log = AttemptLog(directory / "runs.sqlite")
        self.store = GitVersionStore.initialize(directory / "archive.git")
        self.root = self.store.create_root(StrategySource("task", TASK_SOURCE), StrategySource("improver", IMPROVER_SOURCE))
        self.enterContext(patch.object(DockerStrategyRuntime, "_inspect_worker_image",
                                       LocalWorkerRuntime._inspect_worker_image))
        self.enterContext(patch.object(DockerStrategyRuntime, "_execute_request", LocalWorkerRuntime._execute_request))
        self.runtime = DockerStrategyRuntime(self.store)

    def test_panel_work_order_keeps_large_focus_evidence_in_allowlisted_pages(self):
        cases = [TaskRequest(f"case-{index}", "Solve the task.", {}) for index in range(10)]
        raw = "large-evidence-sentinel" * 10_000

        def record(task, scope, passed):
            run_id = self.log.begin_task_run(
                task, experiment_id=scope, version_id=self.root.version.version_id, commit=self.root.commit,
                image_id="sha256:" + "a" * 64, profile="test", timeout_seconds=None, max_output_bytes=262144,
                request_json="{}", assessor_id="test", candidate_attempt_id=None, baseline_run_id=None,
            )
            evidence = {"status": "fail" if passed < 4 else "pass", "exit_code": int(passed < 4),
                        "test_counts": {"passed": passed}, "failed_tests": [{"status": "failed", "id": "test_one"}]}
            if task == cases[0]:
                self.log.record_task_trajectory_event(run_id, "submission", {"reason": "model_call_budget"})
                observation = TaskObservation(self.root.version.version_id, 1, output=raw, trace=(
                    {"source": "strategy", "name": "polyglot_reply_parse", "phase": "end", "data": {"text": raw}},
                ))
                evidence.update(stdout=raw, stderr=raw, failure_details=[{
                    "test_id": "test_one", "exception_type": "AttributeError",
                    "missing_attribute": "answer", "unbounded": raw,
                }])
            else:
                observation = TaskObservation(self.root.version.version_id, 1, output=0)
            self.log.record_task_observation(run_id, observation)
            verdict = EffectVerdict.MET if passed == 4 else EffectVerdict.NOT_MET
            self.log.record_task_assessment(run_id, assessment=TaskAssessment(verdict, "A diagnostic.", evidence=evidence))
            return self.log.task_run_with_assessment(run_id)

        panel = [record(task, f"panel-dev-current-{index}", 3) for index, task in enumerate(cases)]
        baseline = [record(task, f"panel-dev-baseline-{index}", 4) for index, task in enumerate(cases)]
        focus = panel[0]
        options = {"environment_available": False, "timeout_seconds": None, "max_output_bytes": 262144}
        order = improvement_work_order(
            self.log, focus, [], **options, panel_runs=panel, baseline_panel_runs=baseline,
            panel_test_totals={task.task_id: 4 for task in cases}, proposal_experiment_id="panel-proposals",
        )
        feedback = order.feedback
        self.assertLess(len(json.dumps(asdict(order)).encode()), 12_000)
        self.assertNotIn("large-evidence-sentinel", json.dumps(feedback))
        self.assertEqual(feedback["run_id"], focus.run_id)
        self.assertEqual(feedback["assessment"]["verdict"], "not_met")
        self.assertEqual(feedback["assessment"]["evidence"]["test_counts"], {"passed": 3})
        self.assertEqual(feedback["assessment"]["evidence"]["failure_details"][0]["missing_attribute"], "answer")
        self.assertEqual(feedback["trajectory"]["recent"][-1]["reason"], "model_call_budget")
        self.assertEqual([
            (row["tests_passed"], row["tests_total"], row["baseline"]["tests_passed"], row["passed_delta"])
            for row in feedback["development_panel"]
        ], [(3, 4, 4, -1)] * 10)
        self.assertNotIn("diagnostic", feedback["development_panel"][0]["baseline"])
        original = improvement_work_order(self.log, focus, [], **options)
        self.assertEqual(original.feedback["observation"]["output"], raw)
        self.assertEqual(original.feedback["assessment"]["evidence"]["stdout"], raw)
        self.assertEqual(original.feedback["reply_diagnostics"][0]["text"], raw)
        attempt = self.log.begin(self.root.version.version_id, experiment_id="panel-proposals")
        history = HistoryService(self.log, attempt, task_id=focus.task.task_id, panel_run_ids=(focus.run_id,))
        for field in ("observation", "assessment"):
            page = history._read("read_task_run", {"run_id": focus.run_id, "field": field, "limit": 1024})
            self.assertIn("large-evidence-sentinel", page["text"])
            self.assertIsNotNone(page["next_offset"])

    def test_panel_counts_only_confirmed_worker_deadline_as_zero(self):
        verdict = TaskAssessment(EffectVerdict.NOT_MET, "Worker deadline exceeded.", evidence={
            "failure_kind": TaskFailureKind.WORKER_DEADLINE_EXCEEDED.value,
        })
        for kind, passed in ((TaskFailureKind.WORKER_DEADLINE_EXCEEDED, 0), (TaskFailureKind.EXECUTION_ERROR, None)):
            with self.subTest(kind=kind):
                observation = TaskObservation("fixture", duration_ms=1, error="Worker stopped.", failure_kind=kind)
                run = SimpleNamespace(run_id="fixture", observation=observation, assessment=verdict, assessor_error=None)
                self.assertEqual(_development_result(run, 4)["tests_passed"], passed)

    def test_panel_proposal_freezes_evidence_and_waits_only_before_archive(self):
        broken = StrategySource("task", TASK_SOURCE.replace('if item["paid"]', "if True"))
        parent = self.store.create_child(
            Proposal(self.root.version.version_id, "Remove the filter.", task_strategy=broken.reference),
            task_source=broken,
        )
        cases = [
            TaskRequest(case, "Sum paid orders", {"orders": [{"paid": True, "price": 10}, {"paid": False, "price": 20}]})
            for case in ("dev-a", "dev-b")
        ]

        def assess(task, observation):
            passed = observation.output["total"] == 10
            capture = {"stdout_truncated": True, "test_summary_complete": True} if task.task_id == "dev-b" else {}
            return TaskAssessment(
                EffectVerdict.MET if passed else EffectVerdict.NOT_MET, "Compare totals.",
                evidence={"status": "pass" if passed else "fail",
                          "test_counts": {"passed": 4} if passed else {"passed": 3, "failed": 1}, **capture},
            )

        def measure(version, scope):
            return [
                self.runtime.run_task(version, case, self.log, assess=assess, assessor_id="local-panel",
                                      experiment_id=f"{scope}-{index}").run_id
                for index, case in enumerate(cases)
            ]

        baseline = measure(self.root.version, "panel-dev-baseline")
        panel = measure(parent.version, "panel-dev-parent")
        hidden = measure(parent.version, "online-selection")
        scope = "formal-panel-proposals"
        known, interleaved = [self.log.begin(parent.version.version_id, experiment_id=scope) for _ in range(2)]
        for attempt_id in (known, interleaved):
            self.log.finish(attempt_id, AttemptStatus.NO_PROPOSAL, duration_ms=0)
        options = {
            "plan_id": "a" * 32, "panel_run_ids": tuple(panel), "baseline_panel_run_ids": tuple(baseline),
            "panel_test_totals": {"dev-a": 4, "dev-b": 4}, "proposal_experiment_id": scope,
            "prior_attempt_ids": (known,),
        }

        def propose(context, *, _history, _capture):
            order = context.work_order
            self.assertEqual(order.experiment_id, scope)
            evidence = order.feedback["development_panel"]
            self.assertEqual([row["run_id"] for row in evidence], panel)
            self.assertEqual([(row["tests_passed"], row["tests_total"], row["passed_delta"]) for row in evidence],
                             [(3, 4, -1), (3, 4, -1)])
            self.assertEqual([item["attempt_id"] for item in order.previous_improvements], [known])
            available = _history._read("list_attempts", {"parent_version_id": parent.version.version_id})
            self.assertEqual([item["attempt_id"] for item in available], [known])
            self.assertIsNone(_history._read("get_attempt", {"attempt_id": interleaved}))
            for run_id in (*panel, *baseline):
                self.assertEqual(_history._read("get_task_run", {"run_id": run_id})["run_id"], run_id)
            for run_id in hidden:
                self.assertIsNone(_history._read("get_task_run", {"run_id": run_id}))
            diff = "".join(unified_diff(broken.source.splitlines(keepends=True), TASK_SOURCE.splitlines(keepends=True),
                                        fromfile="a/task.py", tofile="b/task.py"))
            return PatchProposal(
                parent.version.version_id, "Restore the filter.", diff,
                (ExpectedEffect("total", "task", "paid total", "The total is 10."),),
                ImprovementDecision("Restore the filter", {area: "Compared cases." for area in order.editable_areas},
                                    ("task_strategy",), (baseline[0],)),
            )

        def interrupt_archive():
            self.assertIsNone(self.log.get(options["plan_id"]).candidate_version_id)
            raise InterruptedError("Waiting for the preceding step.")

        with patch.object(self.runtime, "propose", side_effect=propose) as mocked:
            with self.assertRaisesRegex(InterruptedError, "preceding step"):
                self.runtime.improve_task(self.log, panel[0], **options, before_archive=interrupt_archive)
            self.assertNotIn("before_archive", RecoveryStore(self.log).get(options["plan_id"]).config)
            changed = {**options, "prior_attempt_ids": (known, interleaved)}
            with self.assertRaisesRegex(ValueError, "different operation"):
                self.runtime.improve_task(self.log, panel[0], **changed)
            child = self.runtime.improve_task(self.log, panel[0], **options, before_archive=lambda: None)
            self.assertEqual(child.status, AttemptStatus.ARCHIVED, child.error_message)
            self.assertEqual(child.task_run_id, panel[0])
            mocked.assert_called_once()

    def test_task_feedback_drives_the_choice_and_checks_a_regression(self):
        first = TaskRequest("orders", "Sum paid orders", {"orders": [
            {"paid": True, "price": 50}, {"paid": False, "price": 30},
        ]})
        second = TaskRequest("orders", "Sum paid orders", {"orders": [{"paid": True, "price": 10}]})

        def assess(task, observation):
            total = sum(item["price"] for item in task.task_input["orders"] if item["paid"])
            expected = {"total": total}
            verdict = EffectVerdict.MET if observation.output == expected else EffectVerdict.NOT_MET
            return TaskAssessment(verdict, "Compared the paid-order total.", expected)

        run = self.runtime.run_task
        verified = run(self.root.version, first, self.log, assess=assess, experiment_id="dev")
        other = run(self.root.version, second, self.log, assess=assess, experiment_id="dev")
        repeat = run(self.root.version, first, self.log, assess=assess, experiment_id="dev")
        repeat_order = json.loads(repeat.request_json)["task_work_order"]
        self.assertEqual(repeat_order["progress"]["status"], "verified_solved")
        self.assertEqual(repeat_order["progress"]["last_verified_run_id"], verified.run_id)
        self.assertEqual(repeat_order["progress"]["last_verified_output"], {"total": 50})
        self.assertTrue(self.runtime.replay_task_run(self.log, repeat.run_id).matches)

        broken = StrategySource("task", TASK_SOURCE.replace('if item["paid"]', "if True"))
        parent = self.store.create_child(
            Proposal(self.root.version.version_id, "Remove the filter.", task_strategy=broken.reference),
            task_source=broken,
        )
        failure = run(parent.version, first, self.log, assess=assess, experiment_id="dev")
        self.assertEqual(json.loads(failure.request_json)["task_work_order"]["progress"]["status"],
                         "previously_solved_recheck")
        self.assertEqual(failure.observation.output, {"total": 80})
        candidate = self.runtime.improve_task(self.log, failure.run_id)
        self.assertEqual(candidate.status, AttemptStatus.ARCHIVED, candidate.error_message)
        self.assertEqual(candidate.proposal["decision"]["goal"], "Restore the cancellation filter")
        self.assertEqual(candidate.task_run_id, failure.run_id)
        (call,) = self.log.worker_calls(candidate.attempt_id)
        self.assertTrue(self.runtime.replay_worker_call(self.log, call.call_id).matches)

        original, sibling = self.runtime.verify_task_candidate(
            self.log, candidate.attempt_id, assess,
            assess_effects=lambda effects, child, base: [EffectAssessment(
                effects[0].effect_id, EffectVerdict.MET, "Restored the total.",
                {"previous": base.output, "now": child.output},
            )],
        )
        self.assertEqual(original.assessment.verdict, EffectVerdict.MET)
        self.assertEqual(sibling.baseline_run_id, other.run_id)
        self.assertTrue(sibling.regression)
        self.assertEqual(self.log.effect_assessments(candidate.attempt_id)[0].assessment.verdict, EffectVerdict.MET)
        self.assertTrue(self.runtime.replay_task_run(self.log, repeat.run_id).matches)

        def compare_improvers(effects, child, base):
            self.assertIsNotNone(base.output)
            self.assertIsNone(child.output)
            self.assertIsNone(child.error)
            self.assertGreater(child.history_queries, 0)
            return [EffectAssessment(effects[0].effect_id, EffectVerdict.INCONCLUSIVE,
                                     "Both versions read the original feedback.", {"queries": child.history_queries})]

        self.runtime.evaluate_improvement_strategy(self.log, candidate.attempt_id, (), compare_improvers)

    def test_task_history_is_scoped_and_assessor_failure_keeps_the_run(self):
        first = TaskRequest("orders", "Sum paid orders", {"orders": []})
        hidden = self.runtime.run_task(self.root.version, first, self.log, experiment_id="other")
        probe = TaskRequest("orders", "Sum paid orders", {"orders": [], "probe": hidden.run_id})

        def fail_assessor(task, observation):
            raise RuntimeError("assessor unavailable")

        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            self.runtime.run_task(self.root.version, probe, self.log, experiment_id="dev", assess=fail_assessor)
        (run,) = self.log.list_task_runs("orders", experiment_id="dev")
        self.assertEqual(run.observation.output, {"total": 0})
        self.assertIn("unavailable", run.assessor_error)
        self.assertIsNone(self.log.task_history_exchanges(run.run_id)[0].response["value"])
        self.assertTrue(self.runtime.replay_task_run(self.log, run.run_id).matches)

    def test_improver_can_choose_a_host_only_patch(self):
        improver = StrategySource("host-improver", r'''
from base64 import b64decode
from difflib import unified_diff
from rsi_framework.core import ExpectedEffect, ImprovementDecision, PatchProposal

def propose(context):
    order = context.work_order
    assert order.feedback["observation"]["output"] == {"total": 0}
    assert "read_file" in {tool["name"] for tool in order.tools}
    before = b64decode(context.environment.read_file("host.py")["data"]).decode()
    assert before == "FILTER_CANCELLED = False\n"
    patch = "".join(unified_diff(
        before.splitlines(keepends=True), ["FILTER_CANCELLED = True\n"],
        fromfile="a/environment/host.py", tofile="b/environment/host.py",
    ))
    return PatchProposal(context.parent.version_id, "Keep status in the host input.", patch, (
        ExpectedEffect("keep-status", "host", "task input", "Cancelled status is preserved."),
    ), decision=ImprovementDecision(
        "Preserve order status", {area: "Investigated the input path." for area in order.editable_areas},
        ("host",),
    ))
''')
        parent = self.store.create_root(
            StrategySource("task", TASK_SOURCE), improver, environment={"host.py": b"FILTER_CANCELLED = False\n"},
        )
        run = self.runtime.run_task(
            parent.version, TaskRequest("orders", "Sum paid orders", {"orders": []}), self.log,
        )
        attempt = self.runtime.improve_task(self.log, run.run_id)
        self.assertEqual(attempt.status, AttemptStatus.ARCHIVED, attempt.error_message)
        self.assertEqual(attempt.proposal["decision"]["targets"], ["host"])
        child = self.store.load(attempt.child_version_id)
        self.assertEqual(child.environment["host.py"], b"FILTER_CANCELLED = True\n")
        self.assertEqual(child.task_source, parent.task_source)
        self.assertEqual(parent.environment["host.py"], b"FILTER_CANCELLED = False\n")


if __name__ == "__main__":
    unittest.main()
