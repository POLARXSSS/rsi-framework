"""Execute archived agent strategies in short-lived Docker containers."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import sqlite3
import subprocess
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Event, Thread
from time import perf_counter_ns
from typing import BinaryIO
from uuid import uuid4

from .attempt_log import AttemptLog, AttemptRecord, AttemptStatus, TaskRunRecord, _validate_experiment_id
from .core import (
    AgentVersion,
    CaseFeedback,
    FATAL_IMPROVER_ERROR,
    IMPROVER_STALLED_NO_NEW_EVIDENCE,
    TASK_MODEL_RESPONSE_BYTES,
    ExpectedEffect,
    ImprovementContext,
    ImprovementDecision,
    ImprovementWorkOrder,
    JsonValue,
    ParentStrategySources,
    PatchProposal,
    Proposal,
    StrategyProposal,
    StrategyRef,
    TaskRequest,
)
from .effect_evidence import (
    EffectAssessment, EffectVerdict, RecordedEffect, TaskAssessment, TaskFailureKind, TaskObservation,
)
from .git_store import ArchivedVersion, GitVersionError, GitVersionStore, PatchRejectedError, StrategySource
from .git_store import _editable_files
from .history_service import ENVIRONMENT_METHODS, MODEL_METHOD, MODEL_SERVICE_ERROR, HistoryService
from .recovery import RecoveryPlan, RecoveryStore
from .recovery_effects import EffectRecoveryMixin
from .recovery_tasks import TaskRecoveryMixin, _existing_plan
from .replay import FrozenHistory, HistoryChannel, ReplayComparison, ReplayDivergence, ordered_json
from .tool_evidence import ToolReplayDifference, compare_tool_events, validate_tool_event
from .work_orders import _panel_case_id, improvement_work_order
from .vllm_client import VLLMClient

_REQUEST_LIMIT = 1024 * 1024
_LONG_MODEL_FRAME_LIMIT = 4 * 1024 * 1024
_DOCKER_TIMEOUT = 30
_HISTORY_LABEL = "org.rsi-framework.history-protocol"
_TRACE_LABEL = "org.rsi-framework.trace-protocol"
_TOOLS_LABEL = "org.rsi-framework.tool-registry"
_ENVIRONMENT_LABEL = "org.rsi-framework.environment-snapshot"
_WORK_ORDER_LABEL = "org.rsi-framework.work-order"
_TOOL_EVENT_LABEL = "org.rsi-framework.tool-events"
_WORKSPACE_LABEL = "org.rsi-framework.candidate-workspace"
_TASK_WORKSPACE_LABEL = "org.rsi-framework.task-workspace"
_MODEL_LABEL = "org.rsi-framework.model-bridge"
_TRACE_FRAME_LIMIT = 8192
_TRACE_EVENT_LIMIT = 64
_TOOL_FRAME_LIMIT = 16 * 1024
_TOOL_EVENT_LIMIT = 65
_WORKER_LABEL = "org.rsi-framework.worker=1"
_RECOVERY_LABEL = "org.rsi-framework.recovery-stage"
_PROXY_ENV = (
    "HTTP_PROXY", "HTTPS_PROXY", "FTP_PROXY", "ALL_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "ftp_proxy", "all_proxy", "no_proxy",
)
_CONTAINER_OPTIONS = (
    "--pull=never", "--network=none", "--read-only", "--cap-drop=ALL",
    "--security-opt=no-new-privileges", "--user=65532:65532", "--cpus=1", "--memory=256m",
    "--memory-swap=256m", "--pids-limit=64", "--log-driver=none",
    *(f"--env={name}=" for name in _PROXY_ENV),
)
_EXECUTION_PROFILE = ordered_json({
    "version": 1,
    "container_options": list(_CONTAINER_OPTIONS),
    "docker_command_timeout": _DOCKER_TIMEOUT,
    "request_limit": _REQUEST_LIMIT,
})
_WORKSPACE_MOUNT = "--tmpfs=/tmp:rw,nosuid,nodev,size=32m,mode=1777"
_WORKSPACE_PROFILE = ordered_json({
    **json.loads(_EXECUTION_PROFILE),
    "container_options": [*_CONTAINER_OPTIONS, _WORKSPACE_MOUNT],
})

_Assessor = Callable[
    [tuple[ExpectedEffect, ...], TaskObservation, TaskObservation | None],
    Iterable[EffectAssessment],
]
_TraceRecorder = Callable[[str, dict[str, JsonValue]], None]
_ToolEventRecorder = Callable[[dict[str, JsonValue]], None]
_TaskTrajectoryRecorder = Callable[[str, dict[str, JsonValue]], None]
_TaskAssessor = Callable[[TaskRequest, TaskObservation], TaskAssessment]


def _workspace_payload(archived: ArchivedVersion) -> dict[str, JsonValue]:
    files = _editable_files(
        archived.task_source, archived.improvement_source, archived.tools,
        archived.environment, archived.environment_executable,
    )
    return {path: [mode == b"100755", base64.b64encode(content).decode("ascii")]
            for path, (mode, content) in files.items()}


@dataclass(frozen=True, slots=True)
class _WorkerImage:
    image_id: str
    history: bool
    trace: bool
    tools: bool
    environment: bool
    work_order: bool = False
    tool_events: bool = False
    workspace: bool = False
    model: bool = False
    task_workspace: bool = False


@dataclass(slots=True)
class _Capture:
    log: AttemptLog
    attempt_id: str
    phase: str
    execution_id: str | None = None
    image_id: str | None = None
    trace: bool = False
    history_snapshot: AttemptLog | None = None
    call_id: str | None = None
    recovery_id: str | None = None

    def trace_events(self) -> tuple[dict[str, JsonValue], ...]:
        return self.log.worker_trace(self.call_id) if self.trace and self.call_id is not None else ()

    def record_trace(self, source: str, event: dict[str, JsonValue]) -> None:
        assert self.call_id is not None
        self.log.record_worker_trace(self.call_id, source, event)


class DockerExecutionError(RuntimeError):
    """A container could not execute a strategy or return a valid result."""

    failure_kind = TaskFailureKind.EXECUTION_ERROR


class FatalImproverError(DockerExecutionError):
    """An uncaught code error stopped the candidate's improvement strategy."""


class ImproverStalledNoNewEvidence(DockerExecutionError):
    """The improver stopped after repeated reads of existing evidence."""


class WorkerDeadlineExceeded(DockerExecutionError):
    """The running strategy reached its frozen execution time limit."""

    failure_kind = TaskFailureKind.WORKER_DEADLINE_EXCEEDED


class DockerStrategyRuntime(TaskRecoveryMixin, EffectRecoveryMixin):
    """Run a Git version's task strategy or its improvement strategy."""

    def __init__(
        self,
        store: GitVersionStore,
        *,
        image: str = "rsi-framework-worker:local",
        timeout_seconds: float | None = 15,
        max_output_bytes: int = 128 * 1024,
        model: VLLMClient | None = None,
        max_model_calls: int | None = 4,
    ) -> None:
        if not image or image.startswith("-") or any(char.isspace() for char in image):
            raise ValueError("Supply a Docker worker image name or digest.")
        if timeout_seconds is not None and (not math.isfinite(timeout_seconds) or timeout_seconds <= 0):
            raise ValueError("The timeout must be positive and finite or None.")
        if max_output_bytes <= 0:
            raise ValueError("The output limit must be positive.")
        self._store = store
        self._image = image
        self._timeout = timeout_seconds
        self._output_limit = max_output_bytes
        if max_model_calls is not None and (type(max_model_calls) is not int or not 1 <= max_model_calls <= 64):
            raise ValueError("max_model_calls must be None or an integer from 1 to 64.")
        self._model = model
        self._max_model_calls = max_model_calls

    # Model bridge and frozen recovery settings.

    def _model_config(self) -> dict[str, JsonValue] | None:
        if self._model is None:
            return None
        return {**self._model.config(), "max_calls": self._max_model_calls}

    def _bind_model(self, history: HistoryService, *, task_workspace: bool = False) -> None:
        model = self._model
        if model is None:
            return

        def chat(
            messages: list, tools: list | None, *, max_tokens: int | None = None, tool_choice: str | None = None,
        ) -> JsonValue:
            started = perf_counter_ns()
            options = {}
            if max_tokens is not None:
                options["max_tokens"] = max_tokens
            if tool_choice is not None:
                options["tool_choice"] = tool_choice
            result = model.chat(messages, tools=tools, **options)
            return {**result, "latency_ms": (perf_counter_ns() - started) // 1_000_000}

        if task_workspace:
            history.bind_model(chat, self._max_model_calls, response_limit=TASK_MODEL_RESPONSE_BYTES)
        else:
            history.bind_model(chat, self._max_model_calls)

    def _plan_conditions(self) -> dict[str, JsonValue]:
        digest = hashlib.sha256()
        for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
            digest.update(path.name.encode("utf-8") + b"\0" + hashlib.sha256(path.read_bytes()).digest())
        result = {
            "host_revision": digest.hexdigest(), "host_commit": os.environ.get("RSI_HOST_COMMIT"),
            "profile": _EXECUTION_PROFILE, "timeout_seconds": self._timeout,
            "max_output_bytes": self._output_limit,
        }
        model = self._model_config()
        if model is not None:
            result["model"] = model
        return result

    def _check_plan_conditions(self, config: dict[str, JsonValue]) -> None:
        if config.get("model") != self._model_config():
            raise ValueError("The recovery plan requires its original model configuration.")
        for key, actual in self._plan_conditions().items():
            if config.get(key) != actual:
                raise ValueError(f"The recovery plan requires its original {key}.")

    def _require_recovery_image(self, image_id: str) -> None:
        if self._inspect_worker_image(image_id).image_id != image_id:
            raise DockerExecutionError("The frozen recovery image is unavailable.")

    def resume_run(
        self, log: AttemptLog, plan_id: str, *,
        assess: _TaskAssessor | _Assessor | None = None,
        assessor_id: str | None = None,
        assess_effects: _Assessor | None = None,
        before_archive: Callable[[], None] | None = None,
    ) -> AttemptRecord | TaskRunRecord | tuple[TaskRunRecord, ...] | tuple[RecordedEffect, ...]:
        """Manually continue a saved plan, keeping every completed stage."""
        journal = RecoveryStore(log)
        with journal.claim(plan_id) as plan:
            if plan.kind == "improvement":
                return self._resume_improvement(log, journal, plan, before_archive=before_archive)
            if plan.kind in ("effect_task", "effect_strategy"):
                return self._resume_effect_plan(log, journal, plan, assess, assessor_id=assessor_id)
            if plan.kind in ("task", "verify_task"):
                return self._resume_task_plan(log, journal, plan, assess, assessor_id=assessor_id,
                                              assess_effects=assess_effects)
            raise ValueError(f"Unsupported recovery plan: {plan.kind}.")

    @staticmethod
    def _recovery_capture(
        log: AttemptLog, attempt_id: str, phase: str, execution_id: str | None, image_id: str,
        stage_id: str, trace: bool, *, history_snapshot: AttemptLog | None = None,
    ) -> _Capture:
        return _Capture(log, attempt_id, phase, execution_id, image_id, trace=trace,
                        history_snapshot=history_snapshot, recovery_id=stage_id)

    def _saved_worker_observation(
        self, log: AttemptLog, call_id: str, archived: ArchivedVersion, operation: str, trace: bool,
    ) -> TaskObservation | None:
        try:
            call = log.worker_call(call_id)
        except KeyError:
            return None
        if call.status == "running":
            return None
        if call.commit != archived.commit or call.version_id != archived.version.version_id:
            raise GitVersionError("The completed worker does not belong to this recovery stage.")
        output = json.loads(call.response_json) if call.status == "succeeded" else None
        error = call.error_message if call.status == "failed" else None
        failure_kind = WorkerDeadlineExceeded.failure_kind if call.error_type == WorkerDeadlineExceeded.__name__ else None
        duration = call.duration_ms or 0
        queries, patch_status = None, None
        events = log.worker_trace(call_id) if trace else ()
        if operation == "propose":
            queries = sum(item.request.get("method") not in ENVIRONMENT_METHODS
                          for item in log.worker_history_exchanges(call_id))
            if error is None:
                patch_event = next((item for item in events if item["source"] == "host"
                                    and item["name"] == "patch_validation"), None)
                if patch_event is None:
                    started = perf_counter_ns()
                    validation = self._check_proposed_patch(archived, output)
                    patch_event = _host_event("patch_validation", started, validation)
                    log.record_worker_trace(call_id, "host", patch_event)
                    events = log.worker_trace(call_id)
                patch_status = patch_event["data"]["status"]
                duration += patch_event["duration_ms"]
        return TaskObservation(archived.version.version_id, duration, output, error, operation,
                               history_queries=queries, patch_status=patch_status, trace=events,
                               failure_kind=failure_kind)

    # Task execution and candidate admission.

    def solve(self, version: AgentVersion, task_input: JsonValue) -> JsonValue:
        archived = self._store.load(version.version_id)
        return self._execute("solve", archived, task_input)

    def run_task(
        self, version: AgentVersion, task: TaskRequest, log: AttemptLog, *,
        assess: _TaskAssessor | None = None, assessor_id: str | None = None,
        experiment_id: str | None = None, plan_id: str | None = None, isolate_history: bool = False,
    ) -> TaskRunRecord:
        """Execute a task work order or recover the same execution under a supplied plan ID."""
        return self._start_task_plan(
            log, version, task, assess=assess, assessor_id=assessor_id, experiment_id=experiment_id,
            plan_id=plan_id, isolate_history=isolate_history,
        )

    def improve_task(
        self, log: AttemptLog, run_id: str, *, plan_id: str | None = None,
        panel_run_ids: tuple[str, ...] = (), baseline_panel_run_ids: tuple[str, ...] = (),
        proposal_experiment_id: str | None = None, prior_attempt_ids: tuple[str, ...] = (),
        panel_test_totals: Mapping[str, int] | None = None,
        before_archive: Callable[[], None] | None = None,
    ) -> AttemptRecord:
        """Propose from a task or fixed panel, with prior attempts in settled order.

        The optional archive callback runs after a patch is recorded and before
        Git admission, including when the same proposal plan is recovered.
        """
        run = log.task_run_with_assessment(run_id)
        if run.observation is None:
            raise ValueError("Improvement requires a completed task run.")
        parent = self._store.load(run.version_id)
        if run.commit != parent.commit:
            raise GitVersionError("The task run commit does not match the archived parent.")
        experiment_id = run.experiment_id
        panel = {}
        if panel_run_ids or baseline_panel_run_ids or prior_attempt_ids or proposal_experiment_id is not None:
            _validate_experiment_id(proposal_experiment_id)
            if (run_id not in panel_run_ids or not (run.experiment_id or "").startswith("panel-dev-")
                    or proposal_experiment_id is None
                    or proposal_experiment_id.startswith("panel-dev-") or not isinstance(panel_test_totals, Mapping)):
                raise ValueError("A panel proposal requires its focus run, official test totals and a separate proposal scope.")
            for ids in (panel_run_ids, baseline_panel_run_ids, prior_attempt_ids):
                if any(not isinstance(item, str) for item in ids) or len(set(ids)) != len(ids):
                    raise ValueError("Panel and previous proposal IDs must be distinct strings within each list.")
            experiment_id = proposal_experiment_id
            panel["proposal_panel"] = {
                "run_ids": list(panel_run_ids), "baseline_run_ids": list(baseline_panel_run_ids),
                "prior_attempt_ids": list(prior_attempt_ids), "test_totals": dict(panel_test_totals),
                "focus_experiment_id": run.experiment_id,
            }
        elif panel_test_totals is not None:
            raise ValueError("Official test totals require a development panel.")
        if plan_id is not None:
            journal = RecoveryStore(log)
            plan = _existing_plan(journal, plan_id, "improvement", {
                "parent_id": parent.version.version_id, "parent_commit": parent.commit,
                "experiment_id": experiment_id, "task_run_id": run_id, **panel,
            })
            if plan is not None:
                with journal.claim(plan_id) as claimed:
                    return self._resume_improvement(log, journal, claimed, before_archive=before_archive)
            try:
                log.get(plan_id)
            except KeyError:
                pass
            else:
                raise ValueError("This recovery plan ID is already used by an improvement attempt.")
        return self.attempt_improvement(
            ImprovementContext(parent.version), log, experiment_id=experiment_id, _task_run=run,
            _plan_id=plan_id, _proposal_panel=panel.get("proposal_panel"), _before_archive=before_archive,
        )

    def verify_task_candidate(
        self, log: AttemptLog, attempt_id: str, assess: _TaskAssessor, *,
        assessor_id: str | None = None, assess_effects: _Assessor | None = None, plan_id: str | None = None,
    ) -> tuple[TaskRunRecord, ...]:
        """Verify the candidate, using previously frozen cases when resuming a supplied plan ID."""
        return self._start_verification_plan(
            log, attempt_id, assess, assessor_id=assessor_id, assess_effects=assess_effects, plan_id=plan_id,
        )

    def tool_catalog(self, version: AgentVersion, role: str) -> list[dict[str, JsonValue]]:
        """Return the registered descriptions and argument schemas for a role."""
        return self._store.load(version.version_id).tools.catalog(role)

    def attempt_improvement(
        self,
        context: ImprovementContext,
        log: AttemptLog,
        *,
        task_source: StrategySource | None = None,
        improvement_source: StrategySource | None = None,
        experiment_id: str | None = None,
        _task_run: TaskRunRecord | None = None,
        _plan_id: str | None = None,
        _proposal_panel: dict | None = None,
        _before_archive: Callable[[], None] | None = None,
    ) -> AttemptRecord:
        """Run and record one attempt against the caller's chosen parent."""
        task_run_id = _task_run.run_id if _task_run is not None else None
        try:
            archived = self._store.load(context.parent.version_id)
            image_id, _ = self._inspect_history_image()
        except (DockerExecutionError, GitVersionError, KeyError, OSError, ValueError) as exc:
            # A caller-owned step can retry preflight under its original ID. No work started.
            if _plan_id is not None:
                raise
            attempt_id = log.begin(context.parent.version_id, experiment_id=experiment_id, task_run_id=task_run_id)
            return log.finish(attempt_id, AttemptStatus.EXECUTION_FAILED, duration_ms=None, error=exc)

        journal = RecoveryStore(log)
        plan = journal.create("improvement", {
            **self._plan_conditions(), "parent_id": archived.version.version_id, "parent_commit": archived.commit,
            "image_id": image_id, "experiment_id": experiment_id, "task_run_id": task_run_id,
            "feedback": [asdict(case) for case in context.development_feedback],
            "work_order": asdict(context.work_order) if context.work_order is not None else None,
            "task_source": asdict(task_source) if task_source is not None else None,
            "improvement_source": asdict(improvement_source) if improvement_source is not None else None,
            **({"proposal_panel": _proposal_panel} if _proposal_panel is not None else {}),
        }, plan_id=_plan_id)
        with journal.claim(plan.plan_id) as claimed:
            return self._resume_improvement(log, journal, claimed, before_archive=_before_archive)

    def _resume_improvement(
        self, log: AttemptLog, journal: RecoveryStore, plan: RecoveryPlan, *,
        before_archive: Callable[[], None] | None = None,
    ) -> AttemptRecord:
        config = plan.config
        attempt_id = plan.plan_id
        started = perf_counter_ns()
        fresh = not journal.stages(attempt_id)

        def duration_ms() -> int | None:
            return (perf_counter_ns() - started) // 1_000_000 if fresh else None

        try:
            record = log.get(attempt_id)
        except KeyError:
            panel = config.get("proposal_panel")
            task_scope = {"task_experiment_id": panel["focus_experiment_id"]} if panel is not None else {}
            log.begin(config["parent_id"], experiment_id=config["experiment_id"],
                      task_run_id=config["task_run_id"], attempt_id=attempt_id, **task_scope)
            record = log.get(attempt_id)
        if (record.parent_version_id, record.experiment_id, record.task_run_id) != (
            config["parent_id"], config["experiment_id"], config["task_run_id"],
        ):
            raise ValueError("The stored attempt does not match the improvement recovery plan.")
        if record.status != AttemptStatus.RUNNING:
            return self._finish_improvement_plan(journal, record)

        parent = self._store.load(config["parent_id"])
        if parent.commit != config["parent_commit"]:
            raise GitVersionError("The recovery plan's parent commit no longer matches.")
        if record.candidate_version_id is not None:
            if before_archive is not None:
                before_archive()
                before_archive = None
            record = self.reconcile_archive(log, attempt_id)
            if record.status == AttemptStatus.ARCHIVED:
                return self._finish_improvement_plan(journal, record)

        planned = journal.stages(attempt_id, "proposal")
        stage = planned[-1] if planned else None
        if record.proposal is None:
            snapshot = journal.history(attempt_id)
            task_run = snapshot.task_run_with_assessment(config["task_run_id"]) if config["task_run_id"] else None
            panel = config.get("proposal_panel")
            panel_run_ids = None
            prior_attempt_ids = None
            previous = None
            if stage is not None and stage.status == "running":
                try:
                    previous = log.worker_call(stage.stage_id)
                except KeyError:
                    pass
                if previous is None or previous.status == "running":
                    self._recover_container(stage.stage_id)
                    journal.interrupt(attempt_id, stage.stage_id, "The proposal worker had no committed result.")
                    stage = None
                    previous = None
            if previous is None:
                if stage is not None and stage.status == "completed":
                    raise ValueError("This proposal stage has no corresponding archived proposal.")
                self._check_plan_conditions(config)
                self._require_recovery_image(config["image_id"])
            try:
                order_options = {}
                if panel is not None:
                    order_options = self._development_panel(snapshot, parent, task_run, config["experiment_id"], panel)
                    panel_run_ids = tuple((*panel["run_ids"], *panel["baseline_run_ids"]))
                    prior_attempt_ids = tuple(panel["prior_attempt_ids"])
                if previous is not None:
                    if previous.status == "failed":
                        error = {
                            FatalImproverError.__name__: FatalImproverError,
                            ImproverStalledNoNewEvidence.__name__: ImproverStalledNoNewEvidence,
                        }.get(previous.error_type, DockerExecutionError)
                        raise error(previous.error_message or "The proposal worker failed.")
                    proposal = self._decode_proposal(parent.version, json.loads(previous.response_json))
                else:
                    stage = journal.start(attempt_id, "proposal")
                    order = None
                    if task_run is not None:
                        order = improvement_work_order(
                            snapshot, task_run, parent.tools.catalog("improvement"),
                            environment_available=bool(parent.environment),
                            timeout_seconds=self._timeout, max_output_bytes=self._output_limit,
                            **order_options,
                        )
                    elif config["work_order"] is not None:
                        saved_order = dict(config["work_order"])
                        saved_order["task"] = TaskRequest(**saved_order["task"])
                        order = ImprovementWorkOrder(**saved_order)
                    proposal = self.propose(
                        ImprovementContext(parent.version, tuple(CaseFeedback(**case) for case in config["feedback"]),
                                           work_order=order),
                        _history=HistoryService(log, attempt_id, read_log=snapshot, worker_call_id=stage.stage_id,
                                                task_id=task_run.task.task_id if task_run else None,
                                                panel_run_ids=panel_run_ids, prior_attempt_ids=prior_attempt_ids),
                        _capture=self._recovery_capture(log, attempt_id, "proposal", None, config["image_id"],
                                                        stage.stage_id, False),
                    )
                if task_run is not None and proposal is not None:
                    self._validate_task_decision(snapshot, task_run, proposal, panel_run_ids=panel_run_ids)
            except (DockerExecutionError, GitVersionError, KeyError, OSError, ValueError, sqlite3.Error) as exc:
                return self._finish_improvement_plan(journal, log.finish(
                    attempt_id, AttemptStatus.EXECUTION_FAILED, duration_ms=duration_ms(), error=exc,
                ))
            if proposal is None:
                return self._finish_improvement_plan(journal, log.finish(
                    attempt_id, AttemptStatus.NO_PROPOSAL, duration_ms=duration_ms(),
                ))
            log.record_proposal(attempt_id, proposal)
        else:
            proposal = self._decode_proposal(parent.version, record.proposal)
        if stage is not None and stage.status == "running":
            journal.complete(attempt_id, stage.stage_id, {"proposal": True})

        self._check_plan_conditions(config)
        if before_archive is not None:
            before_archive()
        if not journal.stages(attempt_id, "archive"):
            journal.start(attempt_id, "archive")
        task_source = StrategySource(**config["task_source"]) if config["task_source"] is not None else None
        improvement_source = (
            StrategySource(**config["improvement_source"]) if config["improvement_source"] is not None else None
        )
        try:
            child = self._store.create_child(
                proposal, task_source=task_source, improvement_source=improvement_source,
                on_prepared=lambda version: log.record_candidate(attempt_id, version.version_id),
            )
        except PatchRejectedError as exc:
            return self._finish_improvement_plan(journal, log.finish(
                attempt_id, AttemptStatus.PATCH_REJECTED, duration_ms=duration_ms(), error=exc,
            ))
        except (GitVersionError, KeyError, OSError, ValueError) as exc:
            return self._finish_improvement_plan(journal, log.finish(
                attempt_id, AttemptStatus.ARCHIVE_FAILED, duration_ms=duration_ms(), error=exc,
            ))
        return self._finish_improvement_plan(journal, log.finish(
            attempt_id, AttemptStatus.ARCHIVED, duration_ms=duration_ms(), child_commit=child.commit,
        ))

    @staticmethod
    def _finish_improvement_plan(journal: RecoveryStore, record: AttemptRecord) -> AttemptRecord:
        for stage in journal.stages(record.attempt_id):
            if stage.status == "running":
                journal.complete(record.attempt_id, stage.stage_id, {"terminal_status": record.status.value})
        journal.finish(record.attempt_id)
        return record

    def _development_panel(
        self, snapshot: AttemptLog, parent: ArchivedVersion, focus: TaskRunRecord,
        experiment_id: str, panel: dict,
    ) -> dict:
        def load_runs(version: ArchivedVersion, run_ids: list[str]) -> tuple[TaskRunRecord, ...]:
            runs = tuple(snapshot.task_run_with_assessment(run_id) for run_id in run_ids)
            if any(
                item.version_id != version.version.version_id or item.commit != version.commit
                or item.finished_at is None or item.observation is None
                or item.assessor_id != focus.assessor_id or item.image_id != focus.image_id
                or not (item.experiment_id or "").startswith("panel-dev-")
                for item in runs
            ):
                raise ValueError("The development panel includes an incomplete run or a different version or scope.")
            return runs

        runs = load_runs(parent, panel["run_ids"])
        case_ids = {_panel_case_id(item) for item in runs}
        totals = panel["test_totals"]
        if (focus.run_id not in panel["run_ids"] or len(case_ids) != len(runs) or set(totals) != case_ids
                or any(type(count) is not int or count < 1 for count in totals.values())):
            raise ValueError("Supply one official test total and one completed run per development case.")
        baseline_runs = ()
        if panel["baseline_run_ids"]:
            if parent.version.parent_id is None:
                raise ValueError("The root development panel has no parent baseline.")
            baseline_runs = load_runs(self._store.load(parent.version.parent_id), panel["baseline_run_ids"])
            if (len(baseline_runs) != len(runs)
                    or {item.task.case_key for item in baseline_runs} != {item.task.case_key for item in runs}):
                raise ValueError("The previous version's development panel must cover the same cases.")
        prior = tuple(snapshot.get(item) for item in panel["prior_attempt_ids"])
        if any(
            item.experiment_id != experiment_id or item.status == AttemptStatus.RUNNING or item.finished_at is None
            for item in prior
        ):
            raise ValueError("Previous proposals must be settled attempts in the same proposal scope.")
        return {
            "panel_runs": runs, "baseline_panel_runs": baseline_runs, "panel_test_totals": totals,
            "proposal_experiment_id": experiment_id, "prior_attempts": prior,
        }

    @staticmethod
    def _validate_task_decision(
        log: AttemptLog, run: TaskRunRecord, proposal: StrategyProposal, *,
        panel_run_ids: tuple[str, ...] | None = None,
    ) -> None:
        if proposal.decision is None or not proposal.expected_effects:
            raise ValueError("A task-driven proposal requires a self-selected decision and expected effects.")
        for run_id in proposal.decision.regression_run_ids:
            baseline = log.task_run_with_assessment(run_id)
            allowed_run = (baseline.experiment_id == run.experiment_id if panel_run_ids is None
                           else run_id in panel_run_ids)
            if (not allowed_run or baseline.task.contract_key != run.task.contract_key
                    or baseline.assessment is None or baseline.assessment.verdict != EffectVerdict.MET
                    or baseline.observation is None or baseline.observation.error is not None):
                raise ValueError("Regression references must be verified runs of the same task contract and experiment.")

    def reconcile_archive(self, log: AttemptLog, attempt_id: str) -> AttemptRecord:
        """Finalize an interrupted attempt when its recorded candidate exists in Git."""
        record = log.get(attempt_id)
        if record.status != AttemptStatus.RUNNING or record.candidate_version_id is None:
            return record
        try:
            child = self._store.load(record.candidate_version_id)
        except KeyError:
            return record
        if child.version.parent_id != record.parent_version_id:
            raise GitVersionError("Archived candidate ancestry does not match the attempt.")
        return log.finish(
            attempt_id, AttemptStatus.ARCHIVED, duration_ms=None, child_commit=child.commit,
        )

    # Evaluation of archived candidates and recorded effects.

    def evaluate_improvement(
        self,
        log: AttemptLog,
        attempt_id: str,
        task_input: JsonValue,
        assess: _Assessor,
        *,
        compare_parent: bool = False,
        assessor_id: str | None = None,
        trace: bool = False,
    ) -> tuple[RecordedEffect, ...]:
        """Run the archived strategies and hand observations to a trusted host assessor."""
        return self._start_effect_plan(
            log, attempt_id, assess, operation="solve", task_input=task_input,
            compare_parent=compare_parent, assessor_id=assessor_id, trace=trace,
        )

    def evaluate_improvement_strategy(
        self,
        log: AttemptLog,
        attempt_id: str,
        development_feedback: Iterable[CaseFeedback],
        assess: _Assessor,
        *,
        assessor_id: str | None = None,
    ) -> tuple[RecordedEffect, ...]:
        """Observe the parent and child's propose calls against one history snapshot."""
        return self._start_effect_plan(
            log, attempt_id, assess, operation="propose", feedback=development_feedback,
            assessor_id=assessor_id,
        )

    def _evaluation_candidate(self, log: AttemptLog, attempt_id: str) -> tuple[AttemptRecord, ArchivedVersion]:
        attempt = log.get(attempt_id)
        if attempt.child_version_id is None:
            raise ValueError("Only an archived improvement can be evaluated.")
        if not attempt.expected_effects:
            raise ValueError("This attempt has no recorded expected effects.")
        child = self._store.load(attempt.child_version_id)
        if child.commit != attempt.child_commit or child.version.parent_id != attempt.parent_version_id:
            raise GitVersionError("Archived child provenance does not match the improvement attempt.")
        return attempt, child

    def reassess_evaluation(
        self,
        log: AttemptLog,
        attempt_id: str,
        execution_id: str,
        assess: _Assessor,
        *,
        assessor_id: str | None = None,
    ) -> tuple[RecordedEffect, ...]:
        """Apply another assessor to the same saved observations without running Docker."""
        attempt = log.get(attempt_id)
        run = next((item for item in log.evaluation_runs(attempt_id) if item.execution_id == execution_id), None)
        if run is None:
            raise KeyError(f"Unknown effect execution: {execution_id}")
        original_id = run.source_execution_id or execution_id
        original = log.execution_observations(attempt_id, original_id)
        return self._assess_observations(
            log, attempt, uuid4().hex, original, assess,
            source_execution_id=original_id, assessor_id=assessor_id,
        )

    @staticmethod
    def _assess_observations(
        log: AttemptLog,
        attempt: AttemptRecord,
        execution_id: str,
        observations: JsonValue,
        assess: _Assessor,
        *,
        source_execution_id: str | None = None,
        assessor_id: str | None = None,
    ) -> tuple[RecordedEffect, ...]:
        child_version_id = attempt.child_version_id
        if child_version_id is None or not isinstance(observations, dict):
            raise ValueError("An archived child and its raw task observations are required.")
        try:
            actual = TaskObservation(**observations["child"])
            parent = observations["parent"]
            baseline = TaskObservation(**parent) if parent is not None else None
        except (KeyError, TypeError) as exc:
            raise ValueError("This execution has no readable parent/child task observations.") from exc
        if actual.version_id != child_version_id or (
            baseline is not None and baseline.version_id != attempt.parent_version_id
        ):
            raise ValueError("Stored task observations do not match the archived improvement.")
        log.record_effect_observations(
            attempt.attempt_id, execution_id, child_version_id, observations,
            source_execution_id=source_execution_id, assessor_id=assessor_id,
        )
        try:
            assessments = tuple(assess(attempt.expected_effects, deepcopy(actual), deepcopy(baseline)))
        except Exception as exc:
            _log_assessor_failure(log, attempt.attempt_id, execution_id, exc)
            raise
        try:
            return log.record_effect_execution(
                attempt.attempt_id, execution_id, child_version_id, assessments, observations=observations,
            )
        except (TypeError, ValueError, RecursionError) as exc:
            _log_assessor_failure(log, attempt.attempt_id, execution_id, exc)
            raise

    def _observe_task(
        self, archived: ArchivedVersion, task_input: JsonValue, capture: _Capture,
    ) -> TaskObservation:
        started = perf_counter_ns()
        output = None
        error = None
        failure_kind = None
        try:
            output = self._execute("solve", archived, task_input, capture=capture)
        except DockerExecutionError as exc:
            error = str(exc)
            if isinstance(exc, WorkerDeadlineExceeded):
                failure_kind = exc.failure_kind
        if capture.recovery_id is not None:
            saved = self._saved_worker_observation(capture.log, capture.recovery_id, archived, "solve", capture.trace)
            if saved is not None:
                return saved
        return TaskObservation(
            archived.version.version_id, (perf_counter_ns() - started) // 1_000_000, output, error,
            trace=capture.trace_events(), failure_kind=failure_kind,
        )

    def _observe_proposal(
        self, archived: ArchivedVersion, feedback: tuple[CaseFeedback, ...], capture: _Capture,
        *, task_run: TaskRunRecord | None = None,
    ) -> TaskObservation:
        started = perf_counter_ns()
        output = None
        error = None
        failure_kind = None
        patch_status = None
        order = None
        if task_run is not None:
            assert capture.history_snapshot is not None
            order = improvement_work_order(
                capture.history_snapshot, task_run, archived.tools.catalog("improvement"),
                environment_available=bool(archived.environment), timeout_seconds=self._timeout,
                max_output_bytes=self._output_limit,
            )
        try:
            output = self._execute("propose", archived, self._proposal_input(archived, feedback, order), capture=capture)
        except DockerExecutionError as exc:
            error = str(exc)
            if isinstance(exc, WorkerDeadlineExceeded):
                failure_kind = exc.failure_kind
        else:
            patch_started = perf_counter_ns()
            patch = self._check_proposed_patch(archived, output)
            patch_status = patch["status"]
            capture.record_trace("host", _host_event("patch_validation", patch_started, patch))
        if capture.recovery_id is not None:
            saved = self._saved_worker_observation(capture.log, capture.recovery_id, archived, "propose", capture.trace)
            if saved is not None:
                return saved
        query_count = None
        if capture.call_id is not None:
            query_count = sum(
                exchange.request.get("method") not in (*ENVIRONMENT_METHODS, MODEL_METHOD)
                for exchange in capture.log.worker_history_exchanges(capture.call_id)
            )
        return TaskObservation(
            archived.version.version_id, (perf_counter_ns() - started) // 1_000_000, output, error,
            operation="propose", history_queries=query_count, patch_status=patch_status,
            trace=capture.trace_events(), failure_kind=failure_kind,
        )

    def _check_proposed_patch(self, archived: ArchivedVersion, output: JsonValue) -> dict[str, JsonValue]:
        try:
            proposal = self._decode_proposal(archived.version, output)
            if not isinstance(proposal, PatchProposal):
                return {"status": "not_applicable"}
            self._store.check_patch(proposal)
        except (DockerExecutionError, PatchRejectedError) as exc:
            return {"status": "rejected", "error": str(exc)}
        except (GitVersionError, OSError) as exc:
            return {"status": "error", "error": str(exc)}
        return {"status": "applied"}

    # Worker requests and proposal decoding.

    def propose(
        self,
        context: ImprovementContext,
        *,
        _history: HistoryService | None = None,
        _capture: _Capture | None = None,
    ) -> StrategyProposal | None:
        archived = self._store.load(context.parent.version_id)
        result = self._execute(
            "propose", archived, self._proposal_input(archived, context.development_feedback, context.work_order),
            history=_history, capture=_capture,
        )
        return self._decode_proposal(context.parent, result)

    @staticmethod
    def _proposal_input(
        archived: ArchivedVersion, feedback: tuple[CaseFeedback, ...], work_order: ImprovementWorkOrder | None = None,
    ) -> dict[str, JsonValue]:
        sources = ParentStrategySources(
            archived.task_source.source,
            archived.improvement_source.source,
            tools=dict(archived.tools.sources),
            tool_manifest=archived.tools.manifest_text if archived.tools.revision is not None else None,
        )
        request = asdict(ImprovementContext(
            archived.version, feedback,
            sources, work_order=work_order,
        ))
        request.pop("environment")
        if work_order is None:
            request.pop("work_order")
        if archived.tools.revision is None:
            request["sources"].pop("tools")
            request["sources"].pop("tool_manifest")
            request["parent"].pop("tools_revision")
        if archived.version.environment_revision is None:
            request["parent"].pop("environment_revision")
        return request

    def _decode_proposal(self, parent: AgentVersion, result: JsonValue) -> StrategyProposal | None:
        if result is None:
            return None
        try:
            if not isinstance(result, dict):
                raise ValueError("A proposal must be a JSON object.")
            result = dict(result)
            raw_decision = result.pop("decision", None)
            decision = ImprovementDecision(**raw_decision) if raw_decision is not None else None
            raw_effects = result.pop("expected_effects", [])
            if not isinstance(raw_effects, list):
                raise ValueError("Expected effects must be a JSON array.")
            effects = tuple(ExpectedEffect(**effect) for effect in raw_effects)
            if "patch" in result:
                patch = PatchProposal(**result, expected_effects=effects, decision=decision)
                patch.check_parent(parent)
                return patch
            proposal = Proposal(
                parent_id=result["parent_id"],
                rationale=result["rationale"],
                task_strategy=self._strategy_ref(result["task_strategy"]),
                improvement_strategy=self._strategy_ref(result["improvement_strategy"]),
                expected_effects=effects,
                decision=decision,
            )
            parent.derive(proposal)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise DockerExecutionError(f"Invalid proposal from the container: {exc}") from exc
        return proposal

    @staticmethod
    def _strategy_ref(value: JsonValue) -> StrategyRef | None:
        if value is None:
            return None
        if not isinstance(value, dict):
            raise ValueError("A strategy reference must be a JSON object.")
        return StrategyRef(**value)

    def _execute(
        self,
        operation: str,
        archived: ArchivedVersion,
        /,
        input_data: JsonValue,
        *,
        history: HistoryService | None = None,
        capture: _Capture | None = None,
    ) -> JsonValue:
        source = (archived.task_source if operation == "solve" else archived.improvement_source).source
        request_body = {"operation": operation, "source": source, "input": input_data}
        if operation == "propose":
            request_body["report_improver_failure"] = True
        image = self._image
        supported = False
        comparison = capture is not None and capture.history_snapshot is not None
        traced = capture is not None and capture.trace
        pinned_image = capture.image_id if capture is not None else None
        tool_registry = archived.tools.revision is not None
        tools = archived.tools.payload(_tool_role(operation))
        workspace = any(tool.get("workspace") is True for tool in tools)
        versioned_environment = operation == "propose" and bool(archived.environment)
        work_order = input_data.get("work_order") if operation == "propose" and isinstance(input_data, dict) else None
        environment_view = versioned_environment and (comparison or history is not None)
        model = self._model_config()
        if model is not None and history is None and capture is None:
            raise DockerExecutionError("Model-enabled strategies need a recorded task or improvement run.")
        create_model_channel = model is not None and history is None and not comparison
        record_tools = False
        if tool_registry or versioned_environment or work_order or capture is not None or history is not None:
            worker = self._inspect_worker_image(pinned_image)
            image, supported = worker.image_id, worker.history
            record_tools = capture is not None and worker.tool_events
            if tool_registry and not worker.tools:
                raise DockerExecutionError("This version requires a worker image with the tool registry.")
            if workspace and not worker.workspace:
                raise DockerExecutionError("These tools require a worker image with a candidate workspace.")
            if model is not None and not (worker.model and worker.history):
                raise DockerExecutionError("This run requires a worker image with the model bridge.")
            if versioned_environment and not worker.environment:
                raise DockerExecutionError("This improvement requires a worker image with the environment interface.")
            if environment_view and not worker.history:
                raise DockerExecutionError("This improvement requires the recorded query protocol.")
            if work_order and not (worker.work_order and worker.history and (comparison or history is not None)):
                raise DockerExecutionError("This improvement requires a worker and history for its task work order.")
        if tool_registry:
            request_body["tools"] = tools
        if workspace:
            request_body["workspace_v1"] = _workspace_payload(archived)
        if model is not None:
            request_body["model"] = model
        if comparison or create_model_channel or (history is not None and supported):
            request_body["history_protocol"] = 1
        else:
            history = None
        if traced:
            request_body["trace_protocol"] = 1
        if record_tools:
            request_body["tool_event_protocol"] = 1
        if environment_view:
            request_body["environment_protocol"] = 1
        if capture is not None and capture.phase == "proposal" and (capture.recovery_id is not None or create_model_channel):
            request_body["history_per_call"] = True
        request_json = ordered_json(request_body)
        request = request_json.encode("utf-8")
        if len(request) > _REQUEST_LIMIT:
            raise DockerExecutionError(f"Strategy request exceeds {_REQUEST_LIMIT} bytes.")

        options = {"workspace": True} if workspace else {}
        if capture is None:
            if history is not None:
                self._bind_model(history)
            return self._execute_request(image, request, history, **options)
        call_id = capture.log.begin_worker_call(
            attempt_id=capture.attempt_id,
            execution_id=capture.execution_id,
            phase=capture.phase,
            version_id=archived.version.version_id,
            commit=archived.commit,
            image_id=image,
            profile=_WORKSPACE_PROFILE if workspace else _EXECUTION_PROFILE,
            timeout_seconds=self._timeout,
            max_output_bytes=self._output_limit,
            request_json=request_json,
            call_id=capture.recovery_id,
        )
        capture.call_id = call_id
        if comparison or create_model_channel:
            history = HistoryService(
                capture.log, capture.attempt_id,
                read_log=capture.history_snapshot, worker_call_id=call_id,
                task_id=work_order["task"]["task_id"] if work_order else None,
            )
        if environment_view and history is not None:
            history.bind_environment(archived.environment)
        if history is not None:
            self._bind_model(history)
        started = perf_counter_ns()
        if traced:
            options["trace"] = capture.record_trace
        if record_tools:
            options["tool_events"] = lambda event: capture.log.record_tool_event(call_id, event)
        if capture.recovery_id is not None:
            options["recovery_id"] = capture.recovery_id
        try:
            result = self._execute_request(image, request, history, **options)
        except Exception as exc:
            try:
                capture.log.finish_worker_call(call_id, error=exc, duration_ms=(perf_counter_ns() - started) // 1_000_000)
            except (sqlite3.Error, ValueError) as storage_error:
                raise exc from storage_error
            raise
        capture.log.finish_worker_call(call_id, response=result, duration_ms=(perf_counter_ns() - started) // 1_000_000)
        return result

    # Replay of previously recorded worker interactions.

    def replay_worker_call(self, log: AttemptLog, call_id: str) -> ReplayComparison:
        """Rerun one frozen Docker request without updating the archive or ledger."""
        call = log.worker_call(call_id)
        if call.status == "running":
            raise ValueError("An unfinished worker call has no recorded outcome to compare.")
        request = json.loads(call.request_json)
        workspace = "workspace_v1" in request
        if call.profile != (_WORKSPACE_PROFILE if workspace else _EXECUTION_PROFILE):
            raise ValueError("This worker call requires a different execution profile.")
        archived = self._store.load(call.version_id)
        if archived.commit != call.commit:
            raise GitVersionError("The stored replay commit does not match the archived version.")
        operation = request.get("operation")
        allowed = ("propose",) if call.phase == "proposal" else ("solve", "propose")
        branch = archived.improvement_source if operation == "propose" else archived.task_source
        if operation not in allowed or request.get("source") != branch.source:
            raise GitVersionError("The frozen request does not match the archived strategy.")
        tools = archived.tools.payload(_tool_role(operation))
        if request.get("tools", []) != tools:
            raise GitVersionError("The frozen tools do not match the archived registry for this role.")
        if workspace != any(tool.get("workspace") is True for tool in tools) or (
            workspace and request["workspace_v1"] != _workspace_payload(archived)
        ):
            raise GitVersionError("The frozen candidate workspace does not match the archived version.")
        replay = DockerStrategyRuntime(
            self._store,
            image=call.image_id,
            timeout_seconds=call.timeout_seconds,
            max_output_bytes=call.max_output_bytes,
        )
        image_id, _ = replay._inspect_history_image()
        if image_id != call.image_id:
            raise DockerExecutionError("The frozen worker image is unavailable.")
        history = None
        if request.get("history_protocol") == 1:
            exchanges = (log.history_exchanges(call.attempt_id) if call.phase == "proposal" and not request.get("history_per_call")
                         else log.worker_history_exchanges(call_id))
            history = FrozenHistory(exchanges)
        traced = request.get("trace_protocol") == 1
        replayed_trace: list[dict[str, JsonValue]] = []
        replayed_tools: list[dict[str, JsonValue]] | None = [] if request.get("tool_event_protocol") == 1 else None

        def collect_trace(source: str, event: dict[str, JsonValue]) -> None:
            replayed_trace.append({"source": source, **event})

        output = None
        failure = None
        options = {"workspace": True} if workspace else {}
        if traced:
            options["trace"] = collect_trace
        if replayed_tools is not None:
            options["tool_events"] = replayed_tools.append
        try:
            try:
                request_bytes = call.request_json.encode("utf-8")
                output = replay._execute_request(call.image_id, request_bytes, history, **options)
            except DockerExecutionError as exc:
                failure = exc
            if history is not None:
                history.check_complete()
        except ReplayDivergence as exc:
            tool_matches, tool_difference = _compare_recorded_tools(log, call_id, replayed_tools)
            return ReplayComparison(
                call_id, False, "diverged", output, type(exc).__name__, str(exc),
                history.replies if history is not None else 0,
                tool_matches=tool_matches, tool_difference=tool_difference,
            )
        replies = history.replies if history is not None else 0
        trace_matches, patch_matches = None, None
        if traced:
            previous_trace = log.worker_trace(call_id)
            trace_matches = _trace_signature(previous_trace) == _trace_signature(replayed_trace)
            if operation == "propose" and call.phase != "proposal":
                expected_patch = next(
                    (entry["data"] for entry in previous_trace
                     if entry["source"] == "host" and entry["name"] == "patch_validation"),
                    None,
                )
                actual_patch = self._check_proposed_patch(archived, output) if failure is None else None
                if expected_patch is not None or actual_patch is not None:
                    patch_matches = expected_patch == actual_patch
        tool_matches, tool_difference = _compare_recorded_tools(log, call_id, replayed_tools)
        evidence_matches = False not in (trace_matches, patch_matches, tool_matches)
        if failure is not None:
            error_type, error = type(failure).__name__, str(failure)
            recorded_type_matches = call.error_type == error_type or (
                isinstance(failure, WorkerDeadlineExceeded) and call.error_type == DockerExecutionError.__name__
            )
            matches = call.status == "failed" and recorded_type_matches and call.error_message == error
            return ReplayComparison(
                call_id, matches and evidence_matches, "failed", None, error_type, error, replies,
                trace_matches, patch_matches,
                tool_matches=tool_matches, tool_difference=tool_difference,
            )
        matches = call.status == "succeeded" and call.response_json == ordered_json(output)
        return ReplayComparison(
            call_id, matches and evidence_matches, "succeeded", output, None, None, replies,
            trace_matches, patch_matches,
            tool_matches=tool_matches, tool_difference=tool_difference,
        )

    def replay_evaluation(
        self, log: AttemptLog, attempt_id: str, execution_id: str,
    ) -> tuple[ReplayComparison, ...]:
        recorded = log.worker_calls(attempt_id, execution_id=execution_id)
        calls = tuple(call for call in recorded if call.status != "running")
        if not calls:
            raise ValueError("This execution has no frozen worker calls. Use the original execution ID.")
        if tuple(call.phase for call in calls) not in (("child",), ("parent", "child")):
            raise ValueError("This evaluation is incomplete. Replay a finished worker call directly.")
        return tuple(self.replay_worker_call(log, call.call_id) for call in calls)

    def replay_task_run(self, log: AttemptLog, run_id: str) -> ReplayComparison:
        """Replay a task's frozen work order and reads without assessing or recording it again."""
        run = log.task_run(run_id)
        request = json.loads(run.request_json)
        task_workspace = request.get("task_workspace_protocol") == 1
        expected_profile = _WORKSPACE_PROFILE if task_workspace else _EXECUTION_PROFILE
        if run.observation is None or run.profile != expected_profile:
            raise ValueError("The task run is incomplete or requires a different execution profile.")
        archived = self._store.load(run.version_id)
        if (archived.commit != run.commit or request.get("operation") != "solve"
                or request.get("source") != archived.task_source.source
                or request.get("tools") != archived.tools.payload("task")):
            raise GitVersionError("The frozen task request does not match the archived version.")
        replay = DockerStrategyRuntime(
            self._store, image=run.image_id, timeout_seconds=run.timeout_seconds,
            max_output_bytes=run.max_output_bytes,
        )
        if replay._inspect_worker_image().image_id != run.image_id:
            raise DockerExecutionError("The frozen worker image is unavailable.")
        history = FrozenHistory(log.task_history_exchanges(run_id))
        output, failure = None, None
        replayed_tools: list[dict[str, JsonValue]] | None = [] if request.get("tool_event_protocol") == 1 else None
        replayed_trace: list[dict[str, JsonValue]] | None = [] if request.get("trace_protocol") == 1 else None
        options = {"tool_events": replayed_tools.append} if replayed_tools is not None else {}
        if replayed_trace is not None:
            options["trace"] = lambda source, event: replayed_trace.append({"source": source, **event})
        replayed_actions = []
        if task_workspace:
            def capture_action(kind, payload):
                if kind != "check_output":
                    replayed_actions.append({"kind": kind, "payload": payload})

            options.update(workspace=True, task_trajectory=capture_action)
        try:
            try:
                output = replay._execute_request(run.image_id, run.request_json.encode("utf-8"), history, **options)
            except DockerExecutionError as exc:
                failure = exc
            history.check_complete()
        except ReplayDivergence as exc:
            tool_matches, tool_difference = _compare_recorded_tools(log, run_id, replayed_tools, task_run=True)
            return ReplayComparison(
                run_id, False, "diverged", output, type(exc).__name__, str(exc), history.replies,
                tool_matches=tool_matches, tool_difference=tool_difference,
            )
        tool_matches, tool_difference = _compare_recorded_tools(log, run_id, replayed_tools, task_run=True)
        trace_matches = (
            _trace_signature(run.observation.trace) == _trace_signature(replayed_trace)
            if replayed_trace is not None else None
        )
        error = str(failure) if failure is not None else None
        failure_kind = failure.failure_kind if failure is not None else None
        matches = (
            error == run.observation.error
            and run.observation.failure_kind in (None, failure_kind)
            and (error is not None or ordered_json(output) == ordered_json(run.observation.output))
            and (not task_workspace or tuple(replayed_actions) == log.task_trajectory_actions(run_id))
        )
        return ReplayComparison(
            run_id, matches and False not in (tool_matches, trace_matches),
            "failed" if failure is not None else "succeeded", output,
            type(failure).__name__ if failure is not None else None, error, history.replies,
            trace_matches=trace_matches,
            tool_matches=tool_matches, tool_difference=tool_difference,
        )

    # Docker container lifecycle and protocol frames.

    def _execute_request(
        self, image: str, request: bytes, history: HistoryChannel | None, *,
        trace: _TraceRecorder | None = None,
        recovery_id: str | None = None,
        tool_events: _ToolEventRecorder | None = None,
        workspace: bool = False,
        task_trajectory: _TaskTrajectoryRecorder | None = None,
    ) -> JsonValue:
        name = _container_name(recovery_id) if recovery_id is not None else f"rsi-worker-{uuid4().hex}"
        labels = [f"--label={_WORKER_LABEL}"]
        if recovery_id is not None:
            labels.append(f"--label={_RECOVERY_LABEL}={recovery_id}")
        container_options = (*_CONTAINER_OPTIONS, _WORKSPACE_MOUNT) if workspace else _CONTAINER_OPTIONS
        created = None
        try:
            with _trace_host_step(trace, "container_create"):
                created = _docker(
                    "container", "create", "--interactive", f"--name={name}",
                    *labels, *container_options, image,
                )
                if created.returncode:
                    raise DockerExecutionError(f"Could not create Docker worker: {_detail(created.stderr)}")
            with _trace_host_step(trace, "worker_execution"):
                options = {"task_trajectory": task_trajectory} if task_trajectory is not None else {}
                output = self._run_attached(name, request, history, trace, tool_events, **options)
        finally:
            if created is not None and created.returncode == 0:
                self._remove_worker(name)

        try:
            result = json.loads(output, parse_constant=_invalid_constant)
        except (UnicodeDecodeError, ValueError, RecursionError) as exc:
            raise DockerExecutionError("The Docker worker returned invalid JSON.") from exc
        value = result["value"] if any(channel is not None for channel in (history, trace, tool_events, task_trajectory)) else result
        if isinstance(value, dict) and value.keys() in ({FATAL_IMPROVER_ERROR}, {IMPROVER_STALLED_NO_NEW_EVIDENCE}):
            if json.loads(request).get("report_improver_failure"):
                if IMPROVER_STALLED_NO_NEW_EVIDENCE in value:
                    raise ImproverStalledNoNewEvidence(value[IMPROVER_STALLED_NO_NEW_EVIDENCE])
                raise FatalImproverError(value[FATAL_IMPROVER_ERROR])
        return value

    def _recover_container(self, recovery_id: str) -> None:
        name = _container_name(recovery_id)
        label_format = f'{{{{index .Config.Labels "{_RECOVERY_LABEL}"}}}}'
        result = _docker("container", "inspect", "--format", label_format, name)
        if result.returncode:
            if b"No such" in result.stderr:
                return
            raise DockerExecutionError(f"Could not verify the previous worker: {_detail(result.stderr)}")
        if result.stdout.decode("utf-8").strip() != recovery_id:
            raise DockerExecutionError("The previous worker does not belong to this recovery stage.")
        self._remove_worker(name)

    @staticmethod
    def _remove_worker(name: str) -> None:
        removed = _docker("container", "rm", "--force", name)
        if removed.returncode and b"No such container" not in removed.stderr:
            raise DockerExecutionError(f"Could not remove Docker worker {name}: {_detail(removed.stderr)}")

    def _inspect_history_image(self) -> tuple[str, bool]:
        worker = self._inspect_worker_image()
        return worker.image_id, worker.history

    def _require_trace_image(self, *, compare_proposals: bool = False) -> str:
        worker = self._inspect_worker_image()
        if not worker.trace or (compare_proposals and not worker.history):
            raise DockerExecutionError("This observation requires a worker image with the requested protocols.")
        return worker.image_id

    def _inspect_worker_image(self, image: str | None = None) -> _WorkerImage:
        image_format = (
            '{{.Id}}'
            f'|{{{{index .Config.Labels "{_HISTORY_LABEL}"}}}}'
            f'|{{{{index .Config.Labels "{_TRACE_LABEL}"}}}}'
            f'|{{{{index .Config.Labels "{_TOOLS_LABEL}"}}}}'
            f'|{{{{index .Config.Labels "{_ENVIRONMENT_LABEL}"}}}}'
            f'|{{{{index .Config.Labels "{_WORK_ORDER_LABEL}"}}}}'
            f'|{{{{index .Config.Labels "{_TOOL_EVENT_LABEL}"}}}}'
            f'|{{{{index .Config.Labels "{_WORKSPACE_LABEL}"}}}}'
            f'|{{{{index .Config.Labels "{_MODEL_LABEL}"}}}}'
            f'|{{{{index .Config.Labels "{_TASK_WORKSPACE_LABEL}"}}}}'
        )
        result = _docker(
            "image", "inspect", "--format", image_format, self._image if image is None else image,
        )
        if result.returncode:
            raise DockerExecutionError(f"Could not inspect Docker worker image: {_detail(result.stderr)}")
        image_id, history, trace, tools, environment, work_order, tool_events, workspace, model, task_workspace = (
            result.stdout.decode("utf-8").strip().split("|")
        )
        return _WorkerImage(
            image_id, history == "1", trace == "1", tools == "1", environment == "1", work_order == "1",
            tool_events == "1", workspace == "1", model == "1", task_workspace == "1",
        )

    def _run_attached(
        self, name: str, request: bytes, history: HistoryChannel | None, trace: _TraceRecorder | None,
        tool_events: _ToolEventRecorder | None,
        task_trajectory: _TaskTrajectoryRecorder | None = None,
    ) -> bytes:
        limited = Event()
        model_blocked = Event()
        stdout = bytearray()
        stderr = bytearray()
        protocol_errors: list[Exception] = []
        wait_timeout = None
        deadline_during_model_block = False

        with subprocess.Popen(
            ["docker", "container", "start", "--attach", "--interactive", name],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as process:
            assert process.stdin is not None and process.stdout is not None and process.stderr is not None

            def drain(pipe: BinaryIO, buffer: bytearray) -> None:
                while chunk := pipe.read1(8192):
                    remaining = self._output_limit - len(buffer)
                    buffer.extend(chunk[:remaining])
                    if len(chunk) > remaining:
                        limited.set()
                        process.kill()
                        return

            def interact() -> None:
                assert process.stdin is not None and process.stdout is not None
                try:
                    with process.stdin:
                        self._exchange_frames(
                            process.stdin, process.stdout, request, stdout, history, trace, tool_events, model_blocked,
                            task_trajectory,
                        )
                except BrokenPipeError:
                    # An exiting worker can close stdin before reading a response.
                    pass
                except (OSError, ValueError, RecursionError, sqlite3.Error) as exc:
                    protocol_errors.append(exc)
                    if process.poll() is None:
                        process.kill()

            threads = [Thread(target=drain, args=(process.stderr, stderr), daemon=True)]
            interactive = any(channel is not None for channel in (history, trace, tool_events, task_trajectory))
            if not interactive:
                threads.extend((
                    Thread(target=_send, args=(process.stdin, request), daemon=True),
                    Thread(target=drain, args=(process.stdout, stdout), daemon=True),
                ))
            else:
                threads.append(Thread(target=interact, daemon=True))
            for thread in threads:
                thread.start()
            try:
                status = process.wait(timeout=self._timeout)
            except subprocess.TimeoutExpired as exc:
                wait_timeout = exc
                deadline_during_model_block = model_blocked.is_set()
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                for thread in threads:
                    thread.join()

        if limited.is_set():
            raise DockerExecutionError(f"Strategy output exceeded {self._output_limit} bytes on one stream.")
        if protocol_errors:
            error = protocol_errors[0]
            if isinstance(error, ReplayDivergence):
                raise error
            label = "Worker" if trace is not None or tool_events is not None else "History"
            raise DockerExecutionError(f"{label} protocol failed: {error}") from error
        if wait_timeout is not None:
            if deadline_during_model_block:
                raise DockerExecutionError(
                    f"Worker exceeded {wait_timeout.timeout:g} seconds while a model reply was pending or unavailable."
                ) from wait_timeout
            raise WorkerDeadlineExceeded(f"Strategy exceeded {wait_timeout.timeout:g} seconds.") from wait_timeout
        if status:
            raise DockerExecutionError(f"Docker worker exited with code {status}: {_detail(stderr)}")
        if interactive and not stdout:
            raise DockerExecutionError("The Docker worker returned no final result.")
        return bytes(stdout)

    def _exchange_frames(
        self,
        writer: BinaryIO,
        reader: BinaryIO,
        request: bytes,
        result: bytearray,
        history: HistoryChannel | None,
        trace: _TraceRecorder | None,
        tool_events: _ToolEventRecorder | None,
        model_blocked: Event,
        task_trajectory: _TaskTrajectoryRecorder | None = None,
    ) -> None:
        writer.write(request + b"\n")
        writer.flush()
        remaining = self._output_limit
        trace_limit = _TRACE_FRAME_LIMIT if trace is not None else 0
        tool_limit = _TOOL_FRAME_LIMIT if tool_events is not None else 0
        trajectory_limit = _LONG_MODEL_FRAME_LIMIT if task_trajectory is not None else 0
        model = json.loads(request).get("model") if history is not None else None
        model_frame_limit = 0
        if isinstance(model, dict):
            context_window = model.get("context_window")
            if task_trajectory is not None or (type(context_window) is int and context_window > 32768):
                model_frame_limit = _LONG_MODEL_FRAME_LIMIT
            elif model.get("max_calls", 0) is None:
                model_frame_limit = _REQUEST_LIMIT
        trace_count = 0
        tool_count = 0
        frame_limit = max(trace_limit, tool_limit, model_frame_limit, trajectory_limit)
        while line := reader.readline(max(remaining, frame_limit) + 1):
            if len(line) > max(remaining, frame_limit):
                raise ValueError(f"Strategy output exceeded {self._output_limit} bytes on stdout.")
            if not line.endswith(b"\n") or result:
                raise ValueError("Expected a complete JSON line before the final result.")
            frame = json.loads(line, parse_constant=_invalid_constant)
            if not isinstance(frame, dict):
                raise ValueError("Worker protocol frames must be JSON objects.")
            if frame.get("type") == "task_trajectory" and task_trajectory is not None:
                kind, payload = frame.get("kind"), frame.get("payload")
                if (len(line) > trajectory_limit or frame.keys() != {"type", "kind", "payload"}
                        or not isinstance(kind, str) or not isinstance(payload, dict)):
                    raise ValueError("Invalid task trajectory frame.")
                task_trajectory(kind, payload)
                continue
            if frame.get("type") == "trace_event" and trace is not None:
                trace_count += 1
                if len(line) > trace_limit or trace_count > _TRACE_EVENT_LIMIT:
                    raise ValueError("Strategy trace exceeded the frame size or event count limit.")
                _validate_trace_frame(frame)
                trace("strategy", frame)
                continue
            if frame.get("type") == "tool_event" and tool_events is not None:
                tool_count += 1
                if len(line) > tool_limit or tool_count > _TOOL_EVENT_LIMIT:
                    raise ValueError("Tool recording exceeded the frame size or event count limit.")
                validate_tool_event(frame)
                tool_events(frame)
                continue
            if (task_trajectory is not None and frame.get("type") == "result"
                    and frame.keys() == {"type", "value"}):
                if len(line) > self._output_limit:
                    raise ValueError(f"Strategy output exceeded {self._output_limit} bytes on stdout.")
                result.extend(line)
                continue
            if model_frame_limit and frame.get("type") == "history_query" and frame.get("method") == MODEL_METHOD:
                # Each prompt can carry the conversation so far, so bound each request independently.
                if len(line) > model_frame_limit:
                    raise ValueError(f"Model request exceeded {model_frame_limit} bytes.")
            else:
                remaining -= len(line)
                if remaining < 0:
                    raise ValueError(f"Strategy output exceeded {self._output_limit} bytes on stdout.")
            if frame.get("type") == "result" and frame.keys() == {"type", "value"}:
                result.extend(line)
            elif frame.get("type") == "history_query" and history is not None:
                method = frame.get("method")
                name = ("model_query" if method == MODEL_METHOD else
                        "environment_query" if method in ENVIRONMENT_METHODS else "history_query")
                details = {"id": frame.get("id"), "method": method}
                was_model_blocked = model_blocked.is_set()
                if method == MODEL_METHOD:
                    model_blocked.set()
                with _trace_host_step(trace, name, details):
                    response = history.reply(frame)
                if method == MODEL_METHOD:
                    reply = json.loads(response)
                    if reply.get("error_kind") != MODEL_SERVICE_ERROR and ("value" in reply or not was_model_blocked):
                        model_blocked.clear()
                writer.write(response)
                writer.flush()
            else:
                raise ValueError("Unrecognized worker protocol frame.")


def _compare_recorded_tools(
    log: AttemptLog, owner_id: str, replayed: list[dict[str, JsonValue]] | None, *, task_run: bool = False,
) -> tuple[bool | None, ToolReplayDifference | None]:
    if replayed is None:
        return None, None
    difference = compare_tool_events(log.tool_events(owner_id, task_run=task_run), replayed)
    return difference is None, difference


def _container_name(recovery_id: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{32}", recovery_id):
        raise ValueError("Invalid recovery stage ID.")
    return f"rsi-worker-{recovery_id}"


def _tool_role(operation: str) -> str:
    return "task" if operation == "solve" else "improvement"


def _validate_trace_frame(frame: dict[str, JsonValue]) -> None:
    name = frame.get("name")
    event_id = frame.get("id")
    phase = frame.get("phase")
    duration = frame.get("duration_ms")
    fields = {"type", "name", "id", "phase", "data"}
    if phase in ("end", "error"):
        fields.add("duration_ms")
    if (frame.keys() != fields or not isinstance(name, str) or not 0 < len(name) <= 128
            or type(event_id) is not int or event_id < 1 or phase not in ("start", "end", "error")
            or (phase != "start" and (type(duration) is not int or duration < 0))):
        raise ValueError("Invalid strategy trace event.")


def _trace_signature(events: Iterable[dict[str, JsonValue]]) -> str:
    return ordered_json([
        {key: value for key, value in event.items() if key != "duration_ms"}
        for event in events
        if event["source"] == "strategy" or event["name"] in ("history_query", "environment_query")
    ])


def _host_event(name: str, started: int, data: dict[str, JsonValue]) -> dict[str, JsonValue]:
    return {
        "name": name,
        "phase": "error" if "error" in data else "end",
        "duration_ms": (perf_counter_ns() - started) // 1_000_000,
        "data": data,
    }


@contextmanager
def _trace_host_step(
    trace: _TraceRecorder | None, name: str, data: dict[str, JsonValue] | None = None,
) -> Iterator[None]:
    if trace is None:
        yield
        return
    details = {} if data is None else data
    started = perf_counter_ns()
    try:
        yield
    except Exception as exc:
        details["error"] = str(exc)
        raise
    finally:
        trace("host", _host_event(name, started, details))


def _log_assessor_failure(log: AttemptLog, attempt_id: str, execution_id: str, error: Exception) -> None:
    try:
        log.record_assessor_failure(attempt_id, execution_id, error)
    except (sqlite3.Error, ValueError) as storage_error:
        raise error from storage_error


def _docker(*args: str) -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(["docker", *args], capture_output=True, timeout=_DOCKER_TIMEOUT)
    except FileNotFoundError as exc:
        raise DockerExecutionError("Docker was not found on PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        raise DockerExecutionError(f"Docker command timed out: {' '.join(args[:2])}.") from exc


def _send(pipe: BinaryIO, request: bytes) -> None:
    try:
        # The worker reads one complete line. Keep stdin attached until Docker exits.
        pipe.write(request + b"\n")
        pipe.flush()
    except BrokenPipeError:
        # The worker or Docker client can exit before it has consumed stdin.
        pass


def _detail(data: bytes | bytearray) -> str:
    return data.decode("utf-8", errors="replace").strip()[-2000:] or "no diagnostic output"


def _invalid_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON numeric constant: {value}.")
