"""Schedule independent Polyglot task plans on explicitly supplied runtimes."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from threading import BoundedSemaphore, Lock
from time import monotonic
from types import TracebackType
from typing import Generic, ParamSpec, TypeVar

from .vllm_client import _local_base_url


_Runtime = TypeVar("_Runtime")
_Result = TypeVar("_Result")
_Parameters = ParamSpec("_Parameters")


@dataclass(slots=True)
class _Job:
    key: str
    endpoint: str
    queued_at: float
    state: str = "queued"
    started_at: float | None = None
    finished_at: float | None = None
    error_type: str | None = None


class PolyglotPanelExecutor(Generic[_Runtime]):
    """Share one bounded execution queue per endpoint across all submitted panels.

    The caller owns runtime construction, recovery plan IDs and persisted routes.
    Submit complete task calls here. Keep orchestration that waits for other jobs
    outside the endpoint queues.
    """

    def __init__(
        self, runtimes: Sequence[tuple[str, _Runtime]], *,
        slots_per_endpoint: int | Mapping[str, int] = 1, judge_slots: int | None = None,
    ) -> None:
        entries = tuple((_local_base_url(endpoint), runtime) for endpoint, runtime in runtimes)
        self._runtimes = dict(entries)
        self.endpoints = tuple(self._runtimes)
        if not entries or len(self._runtimes) != len(entries):
            raise ValueError("Supply distinct loopback model endpoints and their runtimes.")
        if isinstance(slots_per_endpoint, Mapping):
            slots = dict(slots_per_endpoint)
            if slots.keys() != self._runtimes.keys():
                raise ValueError("Set one slot limit for every model endpoint.")
        else:
            slots = dict.fromkeys(self.endpoints, slots_per_endpoint)
        if any(type(limit) is not int or limit < 1 for limit in slots.values()):
            raise ValueError("Model endpoint slot limits must be positive integers.")
        if judge_slots is not None and (type(judge_slots) is not int or judge_slots < 1):
            raise ValueError("The judge slot limit must be a positive integer.")
        self._slots = slots
        self._cycle = tuple(
            endpoint for slot in range(max(slots.values())) for endpoint in self.endpoints if slot < slots[endpoint]
        )
        self._judge = BoundedSemaphore(judge_slots) if judge_slots is not None else None
        self._judge_slots = judge_slots
        self._lock = Lock()
        self._closed = False
        self._jobs: list[_Job] = []
        self._active: dict[str, Future] = {}
        self._running: Counter[str] = Counter()
        self._peak_running: Counter[str] = Counter()
        self._queues = {
            endpoint: ThreadPoolExecutor(max_workers=slots[endpoint], thread_name_prefix=f"rsi-panel-{index}")
            for index, endpoint in enumerate(self.endpoints)
        }

    def routes_for(self, keys: Iterable[str], *, offset: int = 0) -> dict[str, str]:
        """Assign stable routes from the caller's ordered plan IDs."""
        keys = tuple(keys)
        self._validate_keys(keys)
        if type(offset) is not int or offset < 0:
            raise ValueError("The starting slot offset must be a nonnegative integer.")
        return {key: self._cycle[(offset + index) % len(self._cycle)] for index, key in enumerate(keys)}

    def submit_panel(
        self, jobs: Iterable[tuple[str, Callable[[_Runtime], _Result]]], *,
        routes: Mapping[str, str] | None = None,
    ) -> tuple[Future[_Result], ...]:
        """Enqueue a panel and return futures in the supplied case order."""
        jobs = tuple(jobs)
        keys = tuple(key for key, _ in jobs)
        self._validate_keys(keys)
        if any(not callable(job) for _, job in jobs):
            raise TypeError("Every panel job must be callable.")
        bound = self.routes_for(keys) if routes is None else dict(routes)
        if bound.keys() != set(keys) or any(endpoint not in self._runtimes for endpoint in bound.values()):
            raise ValueError("Panel routes must bind each plan ID to a configured endpoint.")
        with self._lock:
            if self._closed:
                raise RuntimeError("The panel executor is closed.")
            if any(key in self._active and not self._active[key].done() for key in keys):
                raise ValueError("A panel job with the same plan ID is already active.")
            futures = []
            for key, job in jobs:
                endpoint = bound[key]
                record = _Job(key, endpoint, monotonic())
                future = self._queues[endpoint].submit(self._execute, record, job)
                self._jobs.append(record)
                self._active[key] = future
                future.add_done_callback(lambda completed, record=record: self._completed(record, completed))
                futures.append(future)
        return tuple(futures)

    def run_panel(
        self, jobs: Iterable[tuple[str, Callable[[_Runtime], _Result]]], *,
        routes: Mapping[str, str] | None = None,
    ) -> tuple[_Result, ...]:
        return self.collect(self.submit_panel(jobs, routes=routes))

    @staticmethod
    def collect(futures: Iterable[Future[_Result]]) -> tuple[_Result, ...]:
        """Drain submitted jobs before returning ordered results or raising an error."""
        futures = tuple(futures)
        wait(futures)
        return tuple(future.result() for future in futures)

    def limit_assessor(
        self, assessor: Callable[_Parameters, _Result],
    ) -> Callable[_Parameters, _Result]:
        """Apply the shared judge limit to a host-side assessor."""
        judge = self._judge
        if judge is None:
            return assessor

        def assess(*args: _Parameters.args, **kwargs: _Parameters.kwargs) -> _Result:
            with judge:
                return assessor(*args, **kwargs)

        return assess

    def metrics(self) -> dict:
        """Return a snapshot of endpoint utilization and individual attempts."""
        with self._lock:
            jobs = [
                {
                    "key": job.key, "endpoint": job.endpoint, "state": job.state,
                    "queue_seconds": None if job.started_at is None else job.started_at - job.queued_at,
                    "run_seconds": None if job.started_at is None or job.finished_at is None
                    else job.finished_at - job.started_at,
                    "error_type": job.error_type,
                }
                for job in self._jobs
            ]
            counts = Counter((job.endpoint, job.state) for job in self._jobs)
            endpoints = {
                endpoint: {
                    "slots": self._slots[endpoint], "peak_running": self._peak_running[endpoint],
                    **{state: counts[endpoint, state] for state in (
                        "queued", "running", "succeeded", "failed", "cancelled",
                    )},
                }
                for endpoint in self.endpoints
            }
        return {"endpoints": endpoints, "judge_slots": self._judge_slots, "jobs": jobs}

    def shutdown(self, *, cancel_pending: bool = False) -> None:
        """Reject new submissions and wait for running jobs to return."""
        with self._lock:
            self._closed = True
            active = tuple(self._active.values())
        if cancel_pending:
            for future in active:
                future.cancel()
        for queue in self._queues.values():
            queue.shutdown(wait=True)

    def __enter__(self) -> PolyglotPanelExecutor[_Runtime]:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None,
    ) -> None:
        self.shutdown(cancel_pending=exc_type is not None)

    @staticmethod
    def _validate_keys(keys: tuple[str, ...]) -> None:
        if any(not isinstance(key, str) or not key for key in keys) or len(set(keys)) != len(keys):
            raise ValueError("Supply distinct nonempty string plan IDs.")

    def _execute(self, record: _Job, job: Callable[[_Runtime], _Result]) -> _Result:
        with self._lock:
            record.state = "running"
            record.started_at = monotonic()
            self._running[record.endpoint] += 1
            self._peak_running[record.endpoint] = max(
                self._peak_running[record.endpoint], self._running[record.endpoint],
            )
        error_type = None
        try:
            return job(self._runtimes[record.endpoint])
        except BaseException as error:
            error_type = type(error).__name__
            raise
        finally:
            with self._lock:
                record.finished_at = monotonic()
                record.error_type = error_type
                record.state = "succeeded" if error_type is None else "failed"
                self._running[record.endpoint] -= 1

    def _completed(self, record: _Job, future: Future) -> None:
        with self._lock:
            if self._active.get(record.key) is future:
                del self._active[record.key]
            if future.cancelled():
                record.state = "cancelled"
                record.finished_at = monotonic()
