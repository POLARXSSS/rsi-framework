"""Build a worker's starting context from one frozen view of the ledger."""

from dataclasses import asdict

from .attempt_log import AttemptLog, AttemptRecord, TaskRunRecord
from .core import ImprovementWorkOrder, JsonValue, TaskRequest, TaskWorkOrder
from .effect_evidence import EffectVerdict
from .history_service import HISTORY_QUERY_LIMIT, proposal_diagnostics
from .replay import ordered_json

_HISTORY_ID = {"type": "string", "pattern": "^[0-9a-f]{32}$"}
_HISTORY_PAGE = {
    "offset": {"type": "integer", "minimum": 0, "description": "Character offset. Defaults to 0."},
    "limit": {"type": "integer", "minimum": 1, "maximum": 128 * 1024,
              "description": "Maximum characters to read. Continue at the returned next_offset."},
}
_HISTORY_READ = {
    "name": "get_task_run", "interface": "history", "description": "Read a completed run of this task.",
    "parameters": {"type": "object", "additionalProperties": False,
                   "properties": {"run_id": _HISTORY_ID}, "required": ["run_id"]},
}
_HISTORY_PAGES = {
    "name": "read_task_run", "interface": "history", "description": "Page through a task run's evidence.",
    "parameters": {
        "type": "object", "additionalProperties": False, "required": ["run_id", "field"],
        "properties": {
            "run_id": _HISTORY_ID, "field": {"type": "string", "enum": ["task", "observation", "assessment"]},
            **_HISTORY_PAGE,
        },
    },
}
_TASK_TRAJECTORY_PAGES = {
    **_HISTORY_PAGES,
    "description": "Page through task evidence or the ordered trajectory. Use event_id to read an indexed event.",
    "parameters": {
        **_HISTORY_PAGES["parameters"],
        "properties": {
            **_HISTORY_PAGES["parameters"]["properties"],
            "field": {"type": "string", "enum": ["task", "observation", "assessment", "trajectory", "event"]},
            "event_id": {"type": "integer", "minimum": 1,
                         "description": "Required for an event page. Obtain it from the trajectory index."},
        },
    },
}


def task_work_order(
    log: AttemptLog, task: TaskRequest, *, experiment_id: str | None, version_id: str,
    image_id: str, profile: str, timeout_seconds: float | None, max_output_bytes: int,
    assessor_id: str | None, tools: list[dict[str, JsonValue]],
) -> TaskWorkOrder:
    exact = log.list_task_runs(task.task_id, experiment_id=experiment_id, case_key=task.case_key, limit=1)
    past_passes = log.list_task_runs(
        task.task_id, experiment_id=experiment_id, case_key=task.case_key, passed_only=True, limit=1,
    )
    latest = exact[0] if exact else None
    last_pass = past_passes[0] if past_passes else None
    current = latest is not None and (
        latest.version_id, latest.image_id, latest.profile, latest.timeout_seconds, latest.max_output_bytes,
        latest.assessor_id,
    ) == (version_id, image_id, profile, timeout_seconds, max_output_bytes, assessor_id)
    if latest is None:
        status = "no_matching_run"
    elif current and _passed(latest):
        status = "verified_solved"
    elif current and latest.assessment is not None and latest.assessment.verdict == EffectVerdict.NOT_MET:
        status = "attempted_unsolved"
    elif last_pass is not None:
        status = "previously_solved_recheck"
    else:
        status = "observed_unverified" if current else "previous_attempt_recheck"

    recent = log.list_task_runs(task.task_id, experiment_id=experiment_id)
    materials = {run.run_id: _reference(run, task) for run in (latest, last_pass, *recent) if run is not None}
    progress = {
        "status": status,
        "latest_run_id": latest.run_id if latest is not None else None,
        "last_verified_run_id": last_pass.run_id if last_pass is not None else None,
    }
    if last_pass is not None and len(ordered_json(last_pass.observation.output).encode("utf-8")) <= 2048:
        progress["last_verified_output"] = last_pass.observation.output
    return TaskWorkOrder(
        task, progress, tuple(materials.values()), (*tools, _HISTORY_READ, _HISTORY_PAGES),
        experiment_id=experiment_id,
        limits=_limits(timeout_seconds, max_output_bytes),
    )


def improvement_work_order(
    log: AttemptLog, run: TaskRunRecord, tools: list[dict[str, JsonValue]], *, environment_available: bool,
    timeout_seconds: float | None, max_output_bytes: int,
) -> ImprovementWorkOrder:
    task_order = task_work_order(
        log, run.task, experiment_id=run.experiment_id, version_id=run.version_id, image_id=run.image_id,
        profile=run.profile, timeout_seconds=run.timeout_seconds, max_output_bytes=run.max_output_bytes,
        assessor_id=run.assessor_id, tools=tools,
    )
    feedback = {
        "run_id": run.run_id,
        "observation": run.observation.to_dict(),
        "assessment": asdict(run.assessment) if run.assessment is not None else None,
        "assessor_error": run.assessor_error,
    }
    reply_diagnostics = [
        event["data"] for event in run.observation.trace
        if event.get("source") == "strategy" and event.get("name") == "polyglot_reply_parse"
        and event.get("phase") == "end" and isinstance(event.get("data"), dict)
    ]
    if reply_diagnostics:
        feedback["reply_diagnostics"] = reply_diagnostics
    event_count, recent_events = log.task_trajectory_index(run.run_id, recent_limit=5)
    if event_count:
        feedback["trajectory"] = {"event_count": event_count, "recent": recent_events}
    previous = log.list_task_improvements(run.task.task_id, experiment_id=run.experiment_id)
    baselines = log.task_regression_baselines(run.task, experiment_id=run.experiment_id)
    query_tools = [
        {"name": name, "interface": "history"}
        for name in ("list_attempts", "get_attempt", "read_attempt_text", "list_experiences",
                     "get_experience", "read_experience_evidence")
    ]
    query_tools.append({
        "name": "read_attempt_evidence", "interface": "history",
        "description": "Page through model replies or tool events from a finished proposal in this experiment.",
        "parameters": {
            "type": "object", "additionalProperties": False, "required": ["attempt_id", "field"],
            "properties": {
                "attempt_id": _HISTORY_ID, "field": {"type": "string", "enum": ["model", "tools"]},
                **_HISTORY_PAGE,
            },
        },
    })
    if environment_available:
        query_tools.extend({"name": name, "interface": "environment"} for name in ("list_files", "read_file"))
    return ImprovementWorkOrder(
        run.task, feedback, task_order.progress, task_order.materials,
        tuple(_previous_improvement(log, attempt) for attempt in previous),
        tuple(_reference(baseline, run.task) for baseline in baselines),
        (*tools, _HISTORY_READ, _TASK_TRAJECTORY_PAGES, *query_tools),
        experiment_id=run.experiment_id,
        limits=_limits(timeout_seconds, max_output_bytes),
    )


def _previous_improvement(log: AttemptLog, attempt: AttemptRecord) -> dict[str, JsonValue]:
    proposal = attempt.proposal or {}
    reference = {
        "attempt_id": attempt.attempt_id, "task_run_id": attempt.task_run_id,
        "status": attempt.status.value, "child_version_id": attempt.child_version_id,
        "goal": (proposal.get("decision") or {}).get("goal"),
        "rationale": (proposal.get("rationale") or "")[:512],
    }
    diagnostics = proposal_diagnostics(log, attempt)
    if diagnostics:
        reference["diagnostics"] = diagnostics
    return reference


def _passed(run: TaskRunRecord) -> bool:
    return run.observation.error is None and run.assessment is not None and run.assessment.verdict == EffectVerdict.MET


def _limits(timeout_seconds: float | None, max_output_bytes: int) -> dict[str, JsonValue]:
    return {"timeout_seconds": timeout_seconds, "max_output_bytes": max_output_bytes,
            "history_calls": HISTORY_QUERY_LIMIT}


def _reference(run: TaskRunRecord, task: TaskRequest) -> dict[str, JsonValue]:
    if run.task.case_key == task.case_key:
        match = "same_case"
    elif run.task.contract_key == task.contract_key:
        match = "same_contract"
    else:
        match = "related_task"
    assessment = run.assessment
    description = run.observation.error or (assessment.observation if assessment is not None else "")
    return {
        "run_id": run.run_id, "version_id": run.version_id, "match": match,
        "verdict": assessment.verdict.value if assessment is not None else None,
        "description": description[:512], "read_with": "history.get_task_run",
        "candidate_attempt_id": run.candidate_attempt_id,
    }
