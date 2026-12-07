"""Keep task budgets and infrastructure failures distinct in scoring and replay."""

from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import MagicMock, Mock, patch

from rsi_framework.attempt_log import AttemptLog, AttemptStatus
from rsi_framework.core import TaskRequest
from rsi_framework.docker_runtime import DockerExecutionError, DockerStrategyRuntime, WorkerDeadlineExceeded, _WorkerImage
from rsi_framework.effect_evidence import EffectVerdict, TaskFailureKind
from rsi_framework.git_store import GitVersionStore, StrategySource
from rsi_framework.recovery import RecoveryStore
from rsi_framework.vllm_client import VLLMError


_IMAGE = os.environ.get("RSI_TEST_WORKER_IMAGE")
_FIXTURE_IMAGE = _WorkerImage("sha256:" + "a" * 64, True, True, True, True, True, model=True)
_SOLVE = StrategySource("task", "def solve(value): return value\n")
_IMPROVE = StrategySource("improvement", "def propose(context): return None\n")
_CASE = TaskRequest("fixture", "Return the input.", 7)
_DEADLINE = "Strategy exceeded 3 seconds."
_MODEL_REQUEST = (
    b'{"type":"history_query","id":1,"method":"model_chat",'
    b'"params":{"messages":[{"role":"user","content":"fixture"}],"tools":null}}\n'
)


class _ReplyPipe(BytesIO):
    def __init__(self):
        super().__init__()
        self.replied = Event()

    def flush(self):
        if self.getvalue().count(b"\n") > 1:
            self.replied.set()
        super().flush()


def _times_out(stdout=b"", wait_for=None, *, wait_for_reply=False):
    process = MagicMock()
    process.__enter__.return_value = process
    process.stdin = _ReplyPipe()
    if wait_for_reply:
        wait_for = process.stdin.replied
    process.stdout = BytesIO(stdout)
    process.stderr = BytesIO()
    process.returncode = None
    process.poll.side_effect = lambda: process.returncode
    stopped = Event()

    def wait(timeout=None):
        if timeout is None:
            return process.returncode
        if wait_for is not None and not wait_for.wait(5):
            raise AssertionError("The worker did not reach the expected protocol state.")
        raise subprocess.TimeoutExpired("docker", timeout)

    def kill():
        process.returncode = -9
        stopped.set()

    process.wait.side_effect = wait
    process.kill.side_effect = kill
    return process, stopped


class WorkerDeadlineTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        base = Path(directory.name)
        self.store = GitVersionStore.initialize(base / "versions.git")
        self.root = self.store.create_root(_SOLVE, _IMPROVE)
        self.log = AttemptLog(base / "attempts.sqlite3")
        self.assess = Mock(side_effect=AssertionError("An unanswered task cannot be sent to the judge."))
        self.runtime = DockerStrategyRuntime(self.store, timeout_seconds=3)

    def test_attach_deadline_kills_worker_and_preserves_original_message(self):
        process, _ = _times_out()
        with patch("rsi_framework.docker_runtime.subprocess.Popen", return_value=process):
            with self.assertRaisesRegex(WorkerDeadlineExceeded, _DEADLINE):
                self.runtime._run_attached("fixture", b"{}", None, None, None)
        process.kill.assert_called_once()

    def test_worker_can_finish_without_a_deadline(self):
        runtime = DockerStrategyRuntime(self.store, timeout_seconds=None)
        process, _ = _times_out(b"fixture")
        process.returncode = 0
        with patch("rsi_framework.docker_runtime.subprocess.Popen", return_value=process):
            self.assertEqual(runtime._run_attached("fixture", b"{}", None, None, None), b"fixture")
        process.wait.assert_called_once_with(timeout=None)
        process.kill.assert_not_called()

    def test_no_deadline_is_frozen_for_task_proposal_and_replays(self):
        unlimited = DockerStrategyRuntime(self.store, timeout_seconds=None)
        task_plan_id, proposal_plan_id = "a" * 32, "b" * 32

        def execute(runtime, _image, request, _history, **_options):
            self.assertIsNone(runtime._timeout)
            body = json.loads(request)
            if body["operation"] == "solve":
                self.assertIsNone(body["task_work_order"]["limits"]["timeout_seconds"])
                return 7
            self.assertIsNone(body["input"]["work_order"]["limits"]["timeout_seconds"])
            return None

        with (patch.object(DockerStrategyRuntime, "_inspect_worker_image", return_value=_FIXTURE_IMAGE),
              patch.object(DockerStrategyRuntime, "_execute_request", autospec=True, side_effect=execute)):
            run = unlimited.run_task(self.root.version, _CASE, self.log, plan_id=task_plan_id)
            attempt = unlimited.improve_task(self.log, run.run_id, plan_id=proposal_plan_id)
            self.assertIs(attempt.status, AttemptStatus.NO_PROPOSAL)
            self.assertIsNone(run.timeout_seconds)
            (call,) = self.log.worker_calls(attempt.attempt_id)
            self.assertIsNone(call.timeout_seconds)
            self.assertIsNone(self.log.worker_call(call.call_id).timeout_seconds)
            journal = RecoveryStore(self.log)
            for plan_id in (task_plan_id, proposal_plan_id):
                self.assertIsNone(journal.get(plan_id).config["timeout_seconds"])
            self.assertTrue(self.runtime.replay_task_run(self.log, run.run_id).matches)
            self.assertTrue(self.runtime.replay_worker_call(self.log, call.call_id).matches)

    def test_recovers_logged_deadline_without_executing_or_calling_judge_again(self):
        with (patch.object(DockerStrategyRuntime, "_inspect_worker_image", return_value=_FIXTURE_IMAGE),
              patch.object(self.runtime, "_execute_request", side_effect=WorkerDeadlineExceeded(_DEADLINE))):
            with patch.object(RecoveryStore, "complete", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    self.runtime.run_task(self.root.version, _CASE, self.log, assess=self.assess, assessor_id="fixture")
            journal = RecoveryStore(self.log)
            (plan,) = journal.list_pending()
            (stage,) = journal.stages(plan.plan_id, step="case:0:run")
            run = self.log.task_run(stage.stage_id)
            self.assertEqual(run.observation.error, _DEADLINE)
            self.assertIs(run.observation.failure_kind, TaskFailureKind.WORKER_DEADLINE_EXCEEDED)
            self.assertIsNone(run.assessment)

            with patch.object(self.runtime, "_execute_request", side_effect=AssertionError("reran the worker")):
                resumed = self.runtime.resume_run(self.log, plan.plan_id)
                self.assertEqual(self.runtime.resume_run(self.log, plan.plan_id), resumed)
            self.assertEqual(resumed.observation, run.observation)
            self.assertIs(resumed.assessment.verdict, EffectVerdict.NOT_MET)
            self.assertEqual(resumed.assessment.evidence["timeout_seconds"], 3)
            self.assertEqual(self.log.task_run(run.run_id), resumed)

            with patch.object(DockerStrategyRuntime, "_execute_request", side_effect=WorkerDeadlineExceeded(_DEADLINE)):
                replay = self.runtime.replay_task_run(self.log, run.run_id)
            self.assertTrue(replay.matches)
            self.assertEqual(replay.error_type, "WorkerDeadlineExceeded")
            with patch.object(DockerStrategyRuntime, "_execute_request", side_effect=DockerExecutionError(_DEADLINE)):
                self.assertFalse(self.runtime.replay_task_run(self.log, run.run_id).matches)
        self.assess.assert_not_called()

    def test_generic_execution_error_stays_unknown_and_legacy_records_still_replay(self):
        with (patch.object(DockerStrategyRuntime, "_inspect_worker_image", return_value=_FIXTURE_IMAGE),
              patch.object(self.runtime, "_execute_request", side_effect=DockerExecutionError(_DEADLINE))):
            run = self.runtime.run_task(self.root.version, _CASE, self.log, assess=self.assess, assessor_id="fixture")
            self.assertEqual(run.observation.error, _DEADLINE)
            self.assertIs(run.observation.failure_kind, TaskFailureKind.EXECUTION_ERROR)
            self.assertIsNone(run.assessment)
            with self.log._connection() as connection:
                connection.execute(
                    "UPDATE task_runs SET observation_json = json_remove(observation_json, '$.failure_kind')"
                    " WHERE run_id = ?", (run.run_id,),
                )
            legacy = self.log.task_run(run.run_id)
            self.assertIsNone(legacy.observation.failure_kind)
            self.assertNotIn("failure_kind", legacy.observation.to_dict())
            with patch.object(DockerStrategyRuntime, "_execute_request", side_effect=WorkerDeadlineExceeded(_DEADLINE)):
                self.assertTrue(self.runtime.replay_task_run(self.log, run.run_id).matches)
            self.assertIsNone(self.log.task_run(run.run_id).assessment)
        self.assess.assert_not_called()

    def test_known_deadline_receives_a_verdict_without_configured_assessor(self):
        with patch.object(DockerStrategyRuntime, "_inspect_worker_image", return_value=_FIXTURE_IMAGE):
            with patch.object(self.runtime, "_execute_request", side_effect=WorkerDeadlineExceeded(_DEADLINE)):
                timed_out = self.runtime.run_task(self.root.version, _CASE, self.log)
            with patch.object(self.runtime, "_execute_request", return_value=7):
                answered = self.runtime.run_task(self.root.version, _CASE, self.log)
        self.assertIs(timed_out.assessment.verdict, EffectVerdict.NOT_MET)
        self.assertIsNone(timed_out.assessor_id)
        self.assertIsNone(answered.assessment)

    def test_deadline_with_in_flight_model_call_is_an_execution_error(self):
        entered = Event()
        process, stopped = _times_out(_MODEL_REQUEST, entered)

        def reply(frame):
            entered.set()
            if not stopped.wait(5):
                raise ValueError("The process had to be stopped by the runtime.")
            return b'{"type":"history_response","id":1,"value":{}}\n'

        history = Mock(reply=reply)
        with patch("rsi_framework.docker_runtime.subprocess.Popen", return_value=process):
            with self.assertRaisesRegex(DockerExecutionError, "model reply was pending") as caught:
                self.runtime._run_attached("fixture", b"{}", history, None, None)
        self.assertIs(caught.exception.failure_kind, TaskFailureKind.EXECUTION_ERROR)

    def test_deadline_after_recorded_model_service_failure_is_unknown(self):
        model = Mock()
        model.config.return_value = {"model": "fixture"}
        model.chat.side_effect = VLLMError("provider unavailable")
        runtime = DockerStrategyRuntime(self.store, timeout_seconds=3, model=model)
        run_attached = DockerStrategyRuntime._run_attached

        def attach(runtime, *args):
            process, _ = _times_out(_MODEL_REQUEST, wait_for_reply=True)
            with patch("rsi_framework.docker_runtime.subprocess.Popen", return_value=process):
                return run_attached(runtime, *args)

        with (patch.object(DockerStrategyRuntime, "_inspect_worker_image", return_value=_FIXTURE_IMAGE),
              patch("rsi_framework.docker_runtime._docker", return_value=subprocess.CompletedProcess([], 0)),
              patch.object(DockerStrategyRuntime, "_run_attached", attach)):
            run = runtime.run_task(self.root.version, _CASE, self.log, assess=self.assess, assessor_id="fixture")
            replay = runtime.replay_task_run(self.log, run.run_id)
        self.assertIs(run.observation.failure_kind, TaskFailureKind.EXECUTION_ERROR)
        self.assertIsNone(run.assessment)
        self.assertTrue(replay.matches)
        (exchange,) = self.log.task_history_exchanges(run.run_id)
        self.assertEqual(exchange.response["error"], "provider unavailable")
        self.assertEqual(exchange.response["error_kind"], "model_service_error")
        self.assess.assert_not_called()

    @unittest.skipUnless(_IMAGE, "Set RSI_TEST_WORKER_IMAGE to the Docker worker image.")
    def test_real_docker_task_timeout_is_zero_credit_and_replays(self):
        source = StrategySource("slow", "import time\ndef solve(value):\n    time.sleep(15)\n    return value\n")
        store = GitVersionStore.initialize(self.log.path.parent / "docker-versions.git")
        root = store.create_root(source, _IMPROVE)
        runtime = DockerStrategyRuntime(store, image=_IMAGE, timeout_seconds=3)
        run = runtime.run_task(root.version, _CASE, self.log, assess=self.assess, assessor_id="fixture")
        self.assertEqual(run.observation.error, _DEADLINE)
        self.assertIs(run.assessment.verdict, EffectVerdict.NOT_MET)
        self.assertTrue(runtime.replay_task_run(self.log, run.run_id).matches)
        self.assess.assert_not_called()
