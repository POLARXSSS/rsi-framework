import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from rsi_framework.polyglot_panel_execution import PolyglotPanelExecutor


FIRST = "http://127.0.0.1:8001/v1"
SECOND = "http://127.0.0.1:8002/v1"
RUNTIMES = ((FIRST, "first"), (SECOND, "second"))


class PolyglotPanelExecutorTests(unittest.TestCase):
    def test_preserves_persisted_routes_across_input_and_completion_order(self):
        slots = {FIRST: 2, SECOND: 1}
        with PolyglotPanelExecutor(RUNTIMES, slots_per_endpoint=slots) as executor:
            routes = executor.routes_for(("a", "b", "c", "d"), offset=1)
            self.assertEqual(routes, {"a": SECOND, "b": FIRST, "c": FIRST, "d": SECOND})

        with PolyglotPanelExecutor(RUNTIMES, slots_per_endpoint=slots) as resumed:
            jobs = [(key, lambda runtime: runtime) for key in ("d", "c", "b", "a")]
            self.assertEqual(resumed.run_panel(jobs, routes=routes), ("second", "first", "first", "second"))
            self.assertEqual([job["endpoint"] for job in resumed.metrics()["jobs"]], [SECOND, FIRST, FIRST, SECOND])
            self.assertEqual(resumed.metrics()["endpoints"][FIRST]["succeeded"], 2)

    def test_shared_slots_allow_another_endpoint_to_run_while_one_is_full(self):
        started = Event()
        release = Event()

        def blocked(runtime):
            started.set()
            if not release.wait(5):
                raise TimeoutError("Test did not release the running job.")
            return runtime

        with PolyglotPanelExecutor(RUNTIMES) as executor:
            (first,) = executor.submit_panel((("first", blocked),), routes={"first": FIRST})
            try:
                self.assertTrue(started.wait(5))
                queued, independent = executor.submit_panel(
                    (("queued", lambda runtime: runtime), ("independent", lambda runtime: runtime)),
                    routes={"queued": FIRST, "independent": SECOND},
                )
                self.assertEqual(independent.result(timeout=5), "second")
                self.assertFalse(queued.running())
                self.assertFalse(queued.done())
                self.assertEqual(executor.metrics()["endpoints"][FIRST]["queued"], 1)
                with self.assertRaisesRegex(ValueError, "same plan ID"):
                    executor.submit_panel((("first", blocked),), routes={"first": FIRST})
            finally:
                release.set()
            self.assertEqual(executor.collect((queued, first)), ("first", "first"))
            self.assertEqual(executor.metrics()["endpoints"][FIRST]["peak_running"], 1)

    def test_collect_drains_siblings_before_raising_a_job_error(self):
        failed = Event()
        started = Event()
        release = Event()

        def fail(_runtime):
            failed.set()
            raise OSError("fixture error")

        def sibling(_runtime):
            started.set()
            if not release.wait(5):
                raise TimeoutError("Test did not release the sibling.")

        with PolyglotPanelExecutor(RUNTIMES) as executor, ThreadPoolExecutor(max_workers=1) as coordinator:
            futures = executor.submit_panel((("bad", fail), ("sibling", sibling)))
            collected = coordinator.submit(executor.collect, futures)
            try:
                self.assertTrue(failed.wait(5))
                self.assertTrue(started.wait(5))
                self.assertFalse(collected.done())
            finally:
                release.set()
            with self.assertRaisesRegex(OSError, "fixture error"):
                collected.result(timeout=5)
            jobs = executor.metrics()["jobs"]
            self.assertEqual([(job["state"], job["error_type"]) for job in jobs],
                             [("failed", "OSError"), ("succeeded", None)])

    def test_shutdown_cancels_pending_and_drains_running_work(self):
        started = Event()
        cancelled = Event()
        release = Event()

        def task(_runtime):
            started.set()
            if not release.wait(5):
                raise TimeoutError("Test did not release the running job.")

        with PolyglotPanelExecutor(RUNTIMES[:1]) as executor, ThreadPoolExecutor(max_workers=1) as coordinator:
            active, pending = executor.submit_panel((("active", task), ("pending", task)))
            pending.add_done_callback(lambda _future: cancelled.set())
            try:
                self.assertTrue(started.wait(5))
                shutdown = coordinator.submit(executor.shutdown, cancel_pending=True)
                self.assertTrue(cancelled.wait(5))
                self.assertTrue(pending.cancelled())
                self.assertFalse(shutdown.done())
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    executor.submit_panel((("after-shutdown", task),))
            finally:
                release.set()
            shutdown.result(timeout=5)
            self.assertIsNone(active.result(timeout=5))
            self.assertEqual([job["state"] for job in executor.metrics()["jobs"]], ["succeeded", "cancelled"])

    def test_judge_limit_is_shared_by_wraps_on_different_endpoints(self):
        first_judge = Event()
        second_task = Event()
        second_judge = Event()
        release = Event()

        def slow_assessment():
            first_judge.set()
            if not release.wait(5):
                raise TimeoutError("Test did not release the judge.")

        with PolyglotPanelExecutor(RUNTIMES, judge_slots=1) as executor:
            slow = executor.limit_assessor(slow_assessment)
            fast = executor.limit_assessor(second_judge.set)

            def later(_runtime):
                second_task.set()
                fast()

            (first,) = executor.submit_panel((("first", lambda _runtime: slow()),), routes={"first": FIRST})
            try:
                self.assertTrue(first_judge.wait(5))
                (second,) = executor.submit_panel((("second", later),), routes={"second": SECOND})
                self.assertTrue(second_task.wait(5))
                self.assertFalse(second_judge.is_set())
            finally:
                release.set()
            executor.collect((first, second))
            self.assertTrue(second_judge.is_set())
