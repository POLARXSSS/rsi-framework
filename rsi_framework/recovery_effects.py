"""Recover parent/child observations without repeating completed workers."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict
from typing import TYPE_CHECKING

from .attempt_log import AttemptLog, AttemptRecord
from .core import CaseFeedback, JsonValue
from .effect_evidence import EvaluationStatus, RecordedEffect, TaskObservation
from .git_store import ArchivedVersion, GitVersionError
from .recovery import RecoveryStore
from .replay import ordered_json

if TYPE_CHECKING:
    from .docker_runtime import _Assessor
    from .recovery import RecoveryPlan


class EffectRecoveryMixin:
    def _start_effect_plan(
        self,
        log: AttemptLog,
        attempt_id: str,
        assess: _Assessor,
        *,
        operation: str,
        task_input: JsonValue = None,
        feedback: Iterable[CaseFeedback] = (),
        compare_parent: bool = False,
        assessor_id: str | None = None,
        trace: bool = False,
    ) -> tuple[RecordedEffect, ...]:
        if operation not in ("solve", "propose"):
            raise ValueError("An effect plan must execute solve or propose.")
        if not callable(assess):
            raise TypeError("An effect plan requires an assessor.")
        attempt, child = self._evaluation_candidate(log, attempt_id)
        if operation == "propose":
            trace = compare_parent = True
        parent = self._store.load(attempt.parent_version_id) if compare_parent else None
        if trace:
            image_id = self._require_trace_image(compare_proposals=operation == "propose")
        else:
            image_id, _ = self._inspect_history_image()
        config = {
            **self._plan_conditions(),
            "attempt_id": attempt_id,
            "operation": operation,
            "parent_version_id": attempt.parent_version_id,
            "parent_commit": parent.commit if parent is not None else None,
            "child_version_id": child.version.version_id,
            "child_commit": child.commit,
            "image_id": image_id,
            "task_input": json.loads(ordered_json(task_input)),
            "feedback": [asdict(case) for case in feedback],
            "task_run_id": attempt.task_run_id if operation == "propose" else None,
            "compare_parent": compare_parent,
            "trace": trace,
            "assessor_id": assessor_id,
        }
        journal = RecoveryStore(log)
        plan = journal.create(
            "effect_strategy" if operation == "propose" else "effect_task",
            config,
            snapshot=log if operation == "propose" else None,
        )
        with journal.claim(plan.plan_id):
            return self._resume_effect_plan(log, journal, plan, assess, assessor_id=assessor_id)

    def _resume_effect_plan(
        self,
        log: AttemptLog,
        journal: RecoveryStore,
        plan: RecoveryPlan,
        assess: _Assessor | None,
        *,
        assessor_id: str | None = None,
    ) -> tuple[RecordedEffect, ...]:
        config = plan.config
        attempt_id = config["attempt_id"]
        assessments = journal.stages(plan.plan_id, "assess")
        if assessments and assessments[-1].status == "completed":
            if not plan.completed:
                journal.finish(plan.plan_id)
            return _effect_records(log, attempt_id, assessments[-1].result["execution_id"])
        if plan.completed:
            raise ValueError("Completed effect plan is missing its assessment checkpoint.")

        attempt, child = self._evaluation_candidate(log, attempt_id)
        if child.version.version_id != config["child_version_id"] or child.commit != config["child_commit"]:
            raise GitVersionError("The archived child changed since this effect plan was prepared.")
        baseline = None
        if config["compare_parent"]:
            parent = self._store.load(config["parent_version_id"])
            if attempt.parent_version_id != parent.version.version_id or parent.commit != config["parent_commit"]:
                raise GitVersionError("The archived parent changed since this effect plan was prepared.")
            baseline = self._effect_observation(log, journal, plan, "parent", parent)
        actual = self._effect_observation(log, journal, plan, "child", child)
        observations = {"child": actual.to_dict(), "parent": baseline.to_dict() if baseline is not None else None}
        return self._finish_effect_assessment(log, journal, plan, attempt, observations, assess, assessor_id)

    def _effect_observation(
        self, log: AttemptLog, journal: RecoveryStore, plan: RecoveryPlan, step: str, archived: ArchivedVersion,
    ) -> TaskObservation:
        config = plan.config
        stages = journal.stages(plan.plan_id, step)
        if stages:
            stage = stages[-1]
            if stage.status == "completed":
                return TaskObservation(**stage.result["observation"])
            if stage.status == "running":
                if config["operation"] == "propose":
                    self._check_plan_conditions(config)
                saved = self._saved_worker_observation(
                    log, stage.stage_id, archived, config["operation"], config["trace"],
                )
                if saved is not None:
                    journal.complete(plan.plan_id, stage.stage_id, {"observation": saved.to_dict()})
                    return saved
                self._recover_container(stage.stage_id)
                journal.interrupt(plan.plan_id, stage.stage_id, "The worker had no completed observation.")

        self._check_plan_conditions(config)
        self._require_recovery_image(config["image_id"])
        snapshot = journal.history(plan.plan_id) if config["operation"] == "propose" else None
        stage = journal.start(plan.plan_id, step)
        capture = self._recovery_capture(
            log, config["attempt_id"], step, plan.plan_id, config["image_id"], stage.stage_id,
            config["trace"], history_snapshot=snapshot,
        )
        if config["operation"] == "solve":
            observation = self._observe_task(archived, config["task_input"], capture)
        else:
            feedback = tuple(CaseFeedback(**case) for case in config["feedback"])
            task_run = snapshot.task_run_with_assessment(config["task_run_id"]) if config["task_run_id"] is not None else None
            observation = self._observe_proposal(archived, feedback, capture, task_run=task_run)
        journal.complete(plan.plan_id, stage.stage_id, {"observation": observation.to_dict()})
        return observation

    def _finish_effect_assessment(
        self,
        log: AttemptLog,
        journal: RecoveryStore,
        plan: RecoveryPlan,
        attempt: AttemptRecord,
        observations: dict[str, JsonValue],
        assess: _Assessor | None,
        assessor_id: str | None,
    ) -> tuple[RecordedEffect, ...]:
        plan_id = plan.plan_id
        stages = journal.stages(plan_id, "assess")
        stage = stages[-1] if stages else None
        runs = {run.execution_id: run for run in log.evaluation_runs(attempt.attempt_id)}
        execution_id = plan_id if len(stages) <= 1 else stage.stage_id
        run = runs.get(execution_id)
        if stage is not None and run is not None and run.status is EvaluationStatus.COMPLETED:
            journal.complete(plan_id, stage.stage_id, {"execution_id": execution_id})
            journal.finish(plan_id)
            return _effect_records(log, attempt.attempt_id, execution_id)
        if not callable(assess):
            raise TypeError("Resuming an incomplete effect assessment requires an assessor.")

        selected_assessor = (
            assessor_id if assessor_id is not None else run.assessor_id if run is not None
            else plan.config["assessor_id"]
        )
        if stage is not None and stage.status == "running" and run is not None:
            if run.status is EvaluationStatus.ASSESSOR_FAILED:
                journal.interrupt(plan_id, stage.stage_id, run.error_message or "The assessor failed.")
                stage = None
            elif run.assessor_id != selected_assessor:
                journal.interrupt(plan_id, stage.stage_id, "The caller selected a different assessor.")
                stage = None
        if stage is None or stage.status != "running":
            stage = journal.start(plan_id, "assess")
            execution_id = stage.stage_id if stages else plan_id

        try:
            results = self._assess_observations(
                log, attempt, execution_id, observations, assess,
                source_execution_id=plan_id if execution_id != plan_id else None,
                assessor_id=selected_assessor,
            )
        except Exception as exc:
            if any(run.execution_id == execution_id and run.status is EvaluationStatus.ASSESSOR_FAILED
                   for run in log.evaluation_runs(attempt.attempt_id)):
                journal.interrupt(plan_id, stage.stage_id, f"{type(exc).__name__}: {exc}")
            raise
        journal.complete(plan_id, stage.stage_id, {"execution_id": execution_id})
        journal.finish(plan_id)
        return results


def _effect_records(log: AttemptLog, attempt_id: str, execution_id: str) -> tuple[RecordedEffect, ...]:
    records = tuple(record for record in log.effect_assessments(attempt_id) if record.execution_id == execution_id)
    if not records:
        raise ValueError("The completed effect assessment is missing its recorded result.")
    return records
