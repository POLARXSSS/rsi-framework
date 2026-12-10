"""Freeze, execute, and recover task and regression work orders."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from typing import TYPE_CHECKING

from .attempt_log import AttemptLog, TaskRunRecord
from .core import AgentVersion, JsonValue, TaskRequest
from .effect_evidence import EffectVerdict, EvaluationStatus, TaskAssessment, TaskFailureKind, TaskObservation
from .git_store import ArchivedVersion, GitVersionError
from .history_service import HistoryService
from .recovery import RecoveryPlan, RecoveryStage, RecoveryStore
from .replay import ordered_json
from .work_orders import task_work_order

if TYPE_CHECKING:
    from .docker_runtime import _Assessor, _TaskAssessor


class TaskRecoveryMixin:
    def _start_task_plan(
        self, log: AttemptLog, version: AgentVersion, task: TaskRequest, *,
        assess: _TaskAssessor | None, assessor_id: str | None, experiment_id: str | None,
        plan_id: str | None = None, isolate_history: bool = False,
    ) -> TaskRunRecord:
        archived = self._store.load(version.version_id)
        task = TaskRequest(**asdict(task))
        journal = RecoveryStore(log)
        plan = _existing_plan(journal, plan_id, "task", {
            "version_id": archived.version.version_id, "commit": archived.commit,
            "experiment_id": experiment_id, "assessor_id": assessor_id, "assess": assess is not None,
        })
        if plan is not None:
            cases = plan.config["cases"]
            if (len(cases) != 1 or TaskRequest(**cases[0]["task"]).case_key != task.case_key
                    or bool(plan.config.get("isolate_history")) != isolate_history):
                raise ValueError("This recovery plan belongs to a different task case.")
        else:
            with TemporaryDirectory(prefix="rsi-task-history-") as directory:
                path = Path(directory) / "history.sqlite3"
                # Independent evaluation cases start without any usable history.
                snapshot = AttemptLog(path) if isolate_history else log.snapshot(path)
                config = self._task_plan_config(
                    snapshot, archived, [(task, None)], experiment_id=experiment_id, assessor_id=assessor_id,
                )
                config["assess"] = assess is not None
                if isolate_history:
                    config["isolate_history"] = True
                plan = journal.create("task", config, snapshot=snapshot, plan_id=plan_id)
        with journal.claim(plan.plan_id) as claimed:
            return self._resume_task_plan(log, journal, claimed, assess, assessor_id=assessor_id)

    def _start_verification_plan(
        self, log: AttemptLog, attempt_id: str, assess: _TaskAssessor, *,
        assessor_id: str | None, assess_effects: _Assessor | None,
        plan_id: str | None = None,
    ) -> tuple[TaskRunRecord, ...]:
        if not callable(assess):
            raise TypeError("Candidate verification requires a task assessor.")
        attempt, child = self._evaluation_candidate(log, attempt_id)
        if attempt.task_run_id is None:
            raise ValueError("The candidate must originate from a task work order.")
        journal = RecoveryStore(log)
        plan = _existing_plan(journal, plan_id, "verify_task", {
            "version_id": child.version.version_id, "commit": child.commit,
            "experiment_id": attempt.experiment_id, "assessor_id": assessor_id, "assess": True,
            "assess_effects": assess_effects is not None, "attempt_id": attempt_id,
            "original_run_id": attempt.task_run_id,
        })
        if plan is None:
            with TemporaryDirectory(prefix="rsi-verification-history-") as directory:
                snapshot = log.snapshot(Path(directory) / "history.sqlite3")
                baseline = snapshot.task_run(attempt.task_run_id)
                cases = {baseline.task.case_key: (baseline.task, None)}
                for prior in snapshot.task_regression_baselines(baseline.task, experiment_id=attempt.experiment_id):
                    cases[prior.task.case_key] = prior.task, prior.run_id
                config = self._task_plan_config(
                    snapshot, child, cases.values(), experiment_id=attempt.experiment_id, assessor_id=assessor_id,
                )
                config.update(assess=True, assess_effects=assess_effects is not None,
                              attempt_id=attempt_id, original_run_id=baseline.run_id)
                plan = journal.create("verify_task", config, snapshot=snapshot, plan_id=plan_id)
        with journal.claim(plan.plan_id) as claimed:
            return self._resume_task_plan(
                log, journal, claimed, assess, assessor_id=assessor_id, assess_effects=assess_effects,
            )

    def _task_plan_config(
        self, snapshot: AttemptLog, archived: ArchivedVersion, cases: list[tuple[TaskRequest, str | None]], *,
        experiment_id: str | None, assessor_id: str | None,
    ) -> dict[str, JsonValue]:
        from .docker_runtime import DockerExecutionError, _REQUEST_LIMIT, _WORKSPACE_PROFILE

        worker = self._inspect_worker_image()
        if not worker.work_order or not worker.history or (archived.tools.revision is not None and not worker.tools):
            raise DockerExecutionError("This task requires a worker image with work order support.")
        conditions = self._plan_conditions()
        model = conditions.get("model")
        traced = model is not None and worker.trace
        if model is not None and not worker.model:
            raise DockerExecutionError("This task requires a worker image with the model bridge.")
        version_id = archived.version.version_id
        tools = archived.tools.catalog("task")
        payload = archived.tools.payload("task")
        frozen_cases = []
        for task, baseline_run_id in cases:
            files = task.task_input.get("files") if isinstance(task.task_input, dict) else None
            task_workspace = (worker.task_workspace and model is not None and task.task_id.startswith("polyglot:")
                              and isinstance(files, dict) and bool(files))
            profile = _WORKSPACE_PROFILE if task_workspace else conditions["profile"]
            order = asdict(task_work_order(
                snapshot, task, experiment_id=experiment_id, version_id=version_id,
                image_id=worker.image_id, profile=profile,
                timeout_seconds=conditions["timeout_seconds"], max_output_bytes=conditions["max_output_bytes"],
                assessor_id=assessor_id, tools=tools,
            ))
            order.pop("history")
            request_body = {
                "operation": "solve", "source": archived.task_source.source,
                "history_protocol": 1, "tools": payload, "task_work_order": order,
            }
            if task_workspace:
                order["limits"]["max_model_calls"] = model.get("max_calls")
                request_body["task_workspace_protocol"] = 1
            if worker.tool_events:
                request_body["tool_event_protocol"] = 1
            if model is not None:
                request_body["model"] = model
            if traced:
                request_body["trace_protocol"] = 1
            request = ordered_json(request_body)
            if len(request.encode("utf-8")) > _REQUEST_LIMIT:
                raise DockerExecutionError(f"Strategy request exceeds {_REQUEST_LIMIT} bytes.")
            case = {"task": asdict(task), "baseline_run_id": baseline_run_id, "request_json": request}
            if task_workspace:
                case["task_workspace"] = True
                case["profile"] = profile
            frozen_cases.append(case)
        return {
            **conditions, "version_id": version_id, "commit": archived.commit, "image_id": worker.image_id,
            "experiment_id": experiment_id, "assessor_id": assessor_id, "cases": frozen_cases,
            "tool_events": worker.tool_events, "trace": traced,
        }

    def _resume_task_plan(
        self, log: AttemptLog, journal: RecoveryStore, plan: RecoveryPlan, assess: _TaskAssessor | None, *,
        assessor_id: str | None = None, assess_effects: _Assessor | None = None,
    ) -> TaskRunRecord | tuple[TaskRunRecord, ...]:
        config = plan.config
        if plan.completed:
            results = tuple(
                _completed_case(log, journal, plan.plan_id, index) for index in range(len(config["cases"]))
            )
        else:
            self._check_task_plan_archive(log, plan)
            snapshot = journal.history(plan.plan_id)
            chosen_assessor = config["assessor_id"] if assessor_id is None else assessor_id
            results = tuple(
                self._resume_planned_case(log, journal, plan, snapshot, index, case, assess, chosen_assessor)
                for index, case in enumerate(config["cases"])
            )
            if config.get("assess_effects"):
                self._resume_task_effects(log, journal, plan, results[0], assess_effects, chosen_assessor)
            journal.finish(plan.plan_id)
        return results[0] if plan.kind == "task" else results

    def _check_task_plan_archive(self, log: AttemptLog, plan: RecoveryPlan) -> None:
        config = plan.config
        version = self._store.load(config["version_id"])
        if version.commit != config["commit"]:
            raise GitVersionError("The archived task plan commit has changed.")
        if plan.kind == "verify_task":
            attempt, child = self._evaluation_candidate(log, config["attempt_id"])
            if child.commit != version.commit or attempt.task_run_id != config["original_run_id"]:
                raise GitVersionError("The verification plan no longer matches its archived candidate.")

    def _resume_planned_case(
        self, log: AttemptLog, journal: RecoveryStore, plan: RecoveryPlan, snapshot: AttemptLog,
        index: int, case: dict[str, JsonValue], assess: _TaskAssessor | None, assessor_id: str | None,
    ) -> TaskRunRecord:
        from .docker_runtime import DockerExecutionError

        plan_id = plan.plan_id
        step = f"case:{index}:run"
        stage = _last_stage(journal, plan_id, step)
        if stage is not None:
            run = _find_task_run(log, stage.stage_id)
            if run is not None and run.observation is not None:
                if stage.status == "running":
                    journal.complete(plan_id, stage.stage_id, {"run_id": run.run_id})
                if stage.status in ("running", "completed"):
                    return self._resume_task_assessment(log, journal, plan, index, run, assess, assessor_id)
            if stage.status == "running":
                self._check_plan_conditions(plan.config)
                self._recover_container(stage.stage_id)
                journal.interrupt(plan_id, stage.stage_id, "No durable task observation was recorded.")
            if stage.status == "completed":
                raise ValueError("A completed task checkpoint has no durable observation.")

        config = plan.config
        self._check_plan_conditions(config)
        self._require_recovery_image(config["image_id"])
        stage = journal.start(plan_id, step)
        run_id = log.begin_task_run(
            TaskRequest(**case["task"]), run_id=stage.stage_id, experiment_id=config["experiment_id"],
            version_id=config["version_id"], commit=config["commit"], image_id=config["image_id"],
            profile=case.get("profile", config["profile"]), timeout_seconds=config["timeout_seconds"],
            max_output_bytes=config["max_output_bytes"], request_json=case["request_json"],
            assessor_id=config["assessor_id"], candidate_attempt_id=config.get("attempt_id"),
            baseline_run_id=case["baseline_run_id"],
        )
        history = HistoryService(log, None, read_log=snapshot, task_run_id=run_id)
        self._bind_model(history, task_workspace=case.get("task_workspace", False))
        started = perf_counter_ns()
        output, failure = None, None
        trace = []
        options = {}
        if config.get("tool_events"):
            def record_tool_event(event):
                log.record_tool_event(run_id, event, task_run=True)
                if case.get("task_workspace"):
                    log.record_task_trajectory_event(run_id, "registered_tool", event)

            options["tool_events"] = record_tool_event
        if config.get("trace"):
            options["trace"] = lambda source, event: trace.append({"source": source, **event})
        if case.get("task_workspace"):
            options["workspace"] = True
            options["task_trajectory"] = lambda kind, payload: log.record_task_trajectory_event(run_id, kind, payload)
        try:
            output = self._execute_request(
                config["image_id"], case["request_json"].encode("utf-8"), history, recovery_id=stage.stage_id,
                **options,
            )
        except DockerExecutionError as exc:
            failure = exc
        log.record_task_observation(
            run_id, TaskObservation(
                config["version_id"], (perf_counter_ns() - started) // 1_000_000, output,
                error=str(failure) if failure is not None else None,
                failure_kind=failure.failure_kind if failure is not None else None,
                trace=tuple(trace),
            ),
        )
        journal.complete(plan_id, stage.stage_id, {"run_id": run_id})
        return self._resume_task_assessment(log, journal, plan, index, log.task_run(run_id), assess, assessor_id)

    @staticmethod
    def _resume_task_assessment(
        log: AttemptLog, journal: RecoveryStore, plan: RecoveryPlan, index: int,
        run: TaskRunRecord, assess: _TaskAssessor | None, assessor_id: str | None,
    ) -> TaskRunRecord:
        observation = run.observation
        deadline_exceeded = observation.failure_kind == TaskFailureKind.WORKER_DEADLINE_EXCEEDED
        if not deadline_exceeded and (not plan.config["assess"] or observation.error is not None):
            return run
        plan_id = plan.plan_id
        step = f"case:{index}:assess"
        previous = _last_stage(journal, plan_id, step)
        if previous is not None and previous.status == "completed":
            return _checkpoint_task_assessment(run, previous.result)
        effective = log.task_run_with_assessment(run.run_id)
        if effective.assessment is not None:
            stage = previous if previous is not None and previous.status == "running" else journal.start(plan_id, step)
            journal.complete(plan_id, stage.stage_id, _assessment_checkpoint(effective))
            return effective
        if previous is not None and previous.status == "running":
            journal.interrupt(plan_id, previous.stage_id, "No completed task assessment was recorded.")
        if not deadline_exceeded and not callable(assess):
            raise ValueError("Resuming this task plan requires a task assessor.")
        stage = journal.start(plan_id, step)

        def record(*, assessment: TaskAssessment | None = None, error: str | None = None) -> None:
            if run.assessor_error is not None or run.assessor_id != assessor_id or effective.assessor_error is not None:
                log.record_task_reassessment(
                    run.run_id, assessment=assessment, error=error, assessor_id=assessor_id,
                    assessment_id=stage.stage_id,
                )
            else:
                log.record_task_assessment(run.run_id, assessment=assessment, error=error)

        try:
            if deadline_exceeded:
                result = TaskAssessment(
                    EffectVerdict.NOT_MET, "The task exceeded its worker execution deadline.",
                    evidence={"failure_kind": observation.failure_kind.value, "timeout_seconds": run.timeout_seconds,
                              "error": observation.error},
                )
            else:
                result = assess(deepcopy(run.task), deepcopy(observation))
            if not isinstance(result, TaskAssessment):
                raise ValueError("The task assessor must return a TaskAssessment.")
            ordered_json(asdict(result))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            record(error=error)
            journal.interrupt(plan_id, stage.stage_id, error)
            raise
        record(assessment=result)
        effective = log.task_run_with_assessment(run.run_id)
        journal.complete(plan_id, stage.stage_id, _assessment_checkpoint(effective))
        return effective

    def _resume_task_effects(
        self, log: AttemptLog, journal: RecoveryStore, plan: RecoveryPlan,
        run: TaskRunRecord, assess: _Assessor | None, assessor_id: str | None,
    ) -> None:
        plan_id = plan.plan_id
        step = "effects:assess"
        previous = _last_stage(journal, plan_id, step)
        if previous is not None and previous.status == "completed":
            return
        attempt_id = plan.config["attempt_id"]
        assessments = {entry.execution_id: entry for entry in log.evaluation_runs(attempt_id)}
        original = assessments.get(run.run_id)
        last = assessments.get(previous.stage_id) if previous is not None else None
        if previous is not None and previous.status == "running":
            completed = next((item for item in (last, original) if item and item.status == EvaluationStatus.COMPLETED), None)
            if completed is not None:
                journal.complete(plan_id, previous.stage_id, {"execution_id": completed.execution_id})
                return
            journal.interrupt(plan_id, previous.stage_id, "No completed effect assessment was recorded.")
        if not callable(assess):
            raise ValueError("Resuming this verification plan requires an effect assessor.")
        attempt = log.get(attempt_id)
        baseline = log.task_run(plan.config["original_run_id"])
        stage = journal.start(plan_id, step)
        recorded = original is not None and (original.status != EvaluationStatus.OBSERVED or original.assessor_id != assessor_id)
        execution_id = stage.stage_id if recorded else run.run_id
        try:
            self._assess_observations(
                log, attempt, execution_id, {"parent": baseline.observation.to_dict(), "child": run.observation.to_dict()},
                assess, source_execution_id=run.run_id if recorded else None, assessor_id=assessor_id,
            )
        except Exception as exc:
            journal.interrupt(plan_id, stage.stage_id, f"{type(exc).__name__}: {exc}")
            raise
        journal.complete(plan_id, stage.stage_id, {"execution_id": execution_id})


def _existing_plan(
    journal: RecoveryStore, plan_id: str | None, kind: str, identity: dict[str, JsonValue],
) -> RecoveryPlan | None:
    if plan_id is None:
        return None
    try:
        plan = journal.get(plan_id)
    except KeyError:
        return None
    if plan.kind != kind or any(
        key not in plan.config or plan.config[key] != value for key, value in identity.items()
    ):
        raise ValueError("This recovery plan ID identifies a different operation.")
    return plan


def _last_stage(journal: RecoveryStore, plan_id: str, step: str) -> RecoveryStage | None:
    stages = journal.stages(plan_id, step=step)
    return stages[-1] if stages else None


def _completed_case(log: AttemptLog, journal: RecoveryStore, plan_id: str, index: int) -> TaskRunRecord:
    stage = _last_stage(journal, plan_id, f"case:{index}:run")
    if stage is None or stage.status != "completed":
        raise ValueError("A completed task plan is missing a case checkpoint.")
    run = log.task_run(stage.result["run_id"])
    assessment = _last_stage(journal, plan_id, f"case:{index}:assess")
    if assessment is not None and assessment.status == "completed":
        return _checkpoint_task_assessment(run, assessment.result)
    return run


def _assessment_checkpoint(run: TaskRunRecord) -> dict[str, JsonValue]:
    return {"assessment": asdict(run.assessment), "assessor_id": run.assessor_id}


def _checkpoint_task_assessment(run: TaskRunRecord, result: dict[str, JsonValue]) -> TaskRunRecord:
    data = dict(result["assessment"])
    data["verdict"] = EffectVerdict(data["verdict"])
    return replace(run, assessment=TaskAssessment(**data), assessor_id=result["assessor_id"], assessor_error=None)


def _find_task_run(log: AttemptLog, run_id: str) -> TaskRunRecord | None:
    try:
        return log.task_run(run_id)
    except KeyError:
        return None
