"""Exercise the durable solver event index and scoped, independently paged evidence."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rsi_framework.attempt_log import AttemptLog, HistoryExchange
from rsi_framework.core import TaskRequest
from rsi_framework.effect_evidence import EffectVerdict, TaskAssessment, TaskObservation
from rsi_framework.history_service import HISTORY_QUERY_LIMIT, HistoryService
from rsi_framework.work_orders import improvement_work_order


_VERSION = "a" * 64


def _begin_run(log, experiment_id, task_id="fixture"):
    return log.begin_task_run(
        TaskRequest(task_id, "Implement the operation", {}), experiment_id=experiment_id, version_id=_VERSION,
        commit="b" * 40, image_id="sha256:" + "c" * 64, profile="fixture", timeout_seconds=1,
        max_output_bytes=1024, request_json="{}", assessor_id="fixture", candidate_attempt_id=None,
        baseline_run_id=None,
    )


class TaskTrajectoryHistoryTests(unittest.TestCase):
    def test_trajectory_pages_preserve_order_and_full_content_after_general_quota(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            log = AttemptLog(directory / "ledger.sqlite3")
            run_id = _begin_run(log, "development")
            log.record_task_trajectory_event(run_id, "workspace_started", {"files": {"solution.py": "pass"}})
            request = {"method": "model_chat", "params": {"messages": [{"content": "implement it"}]}}
            log.record_task_history_exchange(run_id, HistoryExchange(1, request, {"type": "model_pending"}))
            model_result = {"type": "history_response", "value": {"content": "solution"}}
            log.finish_model_exchange(HistoryExchange(1, request, model_result), task_run_id=run_id)
            code = "# 雪\n" * 100_000
            log.record_task_trajectory_event(run_id, "file_written", {"path": "solution.py", "content": code})
            log.record_task_trajectory_event(run_id, "check_output",
                                             {"check_id": 1, "field": "stdout", "text_base64": "eA=="})
            log.record_task_observation(run_id, TaskObservation(_VERSION, 10, output={"files": {"solution.py": "pass"}}))
            log.record_task_assessment(run_id, assessment=TaskAssessment(EffectVerdict.NOT_MET, "A test failed."))
            run = log.task_run(run_id)
            order = improvement_work_order(log, run, [], environment_available=False,
                                           timeout_seconds=1, max_output_bytes=1024)
            self.assertEqual(order.feedback["trajectory"]["event_count"], 4)
            self.assertEqual([item["kind"] for item in order.feedback["trajectory"]["recent"]],
                             ["workspace_started", "file_written"])
            self.assertEqual([item["kind"] for item in log.task_trajectory_actions(run_id)],
                             ["workspace_started", "file_written"])
            self.assertEqual(order.feedback["assessment"]["verdict"], EffectVerdict.NOT_MET)
            self.assertIsNone(order.feedback["observation"]["error"])

            attempt_id = log.begin(_VERSION, experiment_id="development", task_run_id=run_id)
            history = HistoryService(log, attempt_id, task_id="fixture", read_log=log.snapshot(directory / "frozen"))
            for query_id in range(1, HISTORY_QUERY_LIMIT + 1):
                self.assertIn("value", _page(history, query_id, run_id, "task"))
            query_id = HISTORY_QUERY_LIMIT + 1
            index = json.loads(_page(history, query_id, run_id, "trajectory")["value"]["text"])
            self.assertEqual([item["kind"] for item in index],
                             ["workspace_started", "model", "file_written", "check_output"])
            query_id += 1
            model_page = _page(history, query_id, run_id, "event", event_id=index[1]["event_id"])["value"]
            event = json.loads(model_page["text"])
            self.assertEqual(event["payload"]["request"], request)
            self.assertEqual(event["payload"]["response"], model_result)
            parts = []
            offset = 0
            while offset is not None:
                query_id += 1
                page = _page(history, query_id, run_id, "event", event_id=index[2]["event_id"],
                             offset=offset, limit=128 * 1024)["value"]
                parts.append(page["text"])
                offset = page["next_offset"]
            self.assertGreater(len(parts), 1)
            self.assertEqual(json.loads("".join(parts))["payload"]["content"], code)

    def test_trajectory_requires_the_improvement_role_and_visible_run(self):
        with TemporaryDirectory() as temporary:
            log = AttemptLog(Path(temporary) / "ledger.sqlite3")
            local = _begin_run(log, "development")
            remote = _begin_run(log, "other")
            for run_id in (local, remote):
                log.record_task_trajectory_event(run_id, "check_finished", {"check_id": 1, "exit_code": 1})
                log.record_task_observation(run_id, TaskObservation(_VERSION, 1, output={}))
            _, others = log.task_trajectory_index(remote)
            attempt_id = log.begin(_VERSION, experiment_id="development", task_run_id=local)
            history = HistoryService(log, attempt_id, task_id="fixture")
            self.assertIsNone(_page(history, 1, remote, "trajectory")["value"])
            self.assertIsNone(_page(history, 2, local, "event", event_id=others[0]["event_id"])["value"])
            self.assertIn("positive event_id", _page(history, 3, local, "event", event_id=True)["error"])
            task_history = HistoryService(log, None, task_run_id=_begin_run(log, "development"))
            self.assertIn("improvement role", _page(task_history, 1, local, "trajectory")["error"])


def _page(history, query_id, run_id, field, **params):
    return json.loads(history.reply({
        "type": "history_query", "id": query_id, "method": "read_task_run",
        "params": {"run_id": run_id, "field": field, **params},
    }))
