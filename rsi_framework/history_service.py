"""Read completed attempts for a container and persist the query transcript.

For a memory change, you may edit how `improvement.py` finds and uses evidence
through `context.history`, or edit this service in the candidate environment.
History queries read the current experiment's frozen view. Candidate
assessments based on execution evidence produce success or failure experiences.
An unsuccessful proposal can still leave an attempt and diagnostic evidence.
"""

import base64
import json
import re
from collections.abc import Mapping
from dataclasses import asdict

from .attempt_log import AttemptLog, AttemptRecord, AttemptStatus, HistoryExchange, TaskRunRecord, _utc_now
from .core import JsonValue, MODEL_CONTEXT_BUDGET_ERROR
from .effect_evidence import RecordedEffect
from .model import _Chat
from .replay import WorkerCall
from .vllm_client import VLLMContextBudgetError, VLLMError

HISTORY_QUERY_LIMIT = 8
_ROW_LIMIT = 20
_RESPONSE_LIMIT = 128 * 1024
_TEXT_PAGE_BYTES = 124 * 1024
_SUMMARY_TEXT_BYTES = 2048
_QUERY_DB_TIMEOUT = 1
_VERSION_ID = re.compile(r"[0-9a-f]{64}")
_ATTEMPT_ID = re.compile(r"[0-9a-f]{32}")
ENVIRONMENT_METHODS = ("list_environment_files", "read_environment_file")
MODEL_METHOD = "model_chat"
MODEL_SERVICE_ERROR = "model_service_error"


class HistoryService:
    """Answer validated requests on behalf of one recorded improvement attempt."""

    def __init__(
        self,
        log: AttemptLog,
        attempt_id: str | None,
        *,
        read_log: AttemptLog | None = None,
        worker_call_id: str | None = None,
        environment: Mapping[str, bytes] | None = None,
        task_run_id: str | None = None,
        task_id: str | None = None,
        panel_run_ids: tuple[str, ...] | None = None,
        prior_attempt_ids: tuple[str, ...] | None = None,
    ) -> None:
        self._log = log
        self._read_log = log if read_log is None else read_log
        self._attempt_id = attempt_id
        self._task_run_id = task_run_id
        if task_run_id is not None:
            task_run = log.task_run(task_run_id, _timeout=_QUERY_DB_TIMEOUT)
            self._experiment_id = task_run.experiment_id
            self._task_id = task_run.task.task_id
        elif attempt_id is not None:
            self._experiment_id = log.get(attempt_id, _timeout=_QUERY_DB_TIMEOUT).experiment_id
            self._task_id = task_id
        else:
            raise ValueError("History requires an attempt or task run.")
        self._worker_call_id = worker_call_id
        self._panel_run_ids = frozenset(panel_run_ids) if panel_run_ids is not None else None
        self._prior_attempt_ids = prior_attempt_ids
        self._environment = environment
        self._sequence = 0
        self._history_queries = 0
        self._model_queries = 0
        self._model_limit: int | None = 0
        self._model_chat: _Chat | None = None
        self._model_response_limit = _RESPONSE_LIMIT

    def bind_environment(self, environment: Mapping[str, bytes]) -> None:
        """Expose the archived files of the version that will run in this channel."""
        self._environment = environment

    def bind_model(self, chat: _Chat, max_calls: int | None, *, response_limit: int = _RESPONSE_LIMIT) -> None:
        self._model_chat = chat
        self._model_limit = max_calls
        self._model_response_limit = response_limit

    def reply(self, request: dict[str, JsonValue]) -> bytes:
        sequence = request.get("id")
        next_sequence = self._sequence + 1
        method = request.get("method")
        params = request.get("params")
        model_query = method == MODEL_METHOD and self._model_chat is not None
        trajectory_page = (
            self._task_run_id is None and method == "read_task_run" and isinstance(params, dict)
            and params.get("field") in ("trajectory", "event")
        )
        rejection = None
        if type(sequence) is not int or sequence != next_sequence:
            rejection = "History query IDs must increase by one."
        elif model_query and self._model_limit is not None and self._model_queries >= self._model_limit:
            rejection = f"The model call limit is {self._model_limit} per worker."
        elif not model_query and not trajectory_page and self._history_queries >= HISTORY_QUERY_LIMIT:
            rejection = f"The history query limit is {HISTORY_QUERY_LIMIT} per attempt."
        if rejection is not None:
            self._record(
                HistoryExchange(next_sequence, request, {"type": "history_rejection", "error": rejection}),
            )
            raise ValueError(rejection)
        self._sequence = sequence
        if model_query:
            self._model_queries += 1
        elif not trajectory_page:
            self._history_queries += 1
        response = {"type": "history_response", "id": sequence}
        if model_query:
            response["started_at"] = _utc_now()
            self._record(HistoryExchange(sequence, request, {**response, "type": "model_pending"}))
        try:
            response["value"] = self._read(method, params)
        except VLLMContextBudgetError as exc:
            response.update(error=str(exc), error_kind=MODEL_CONTEXT_BUDGET_ERROR, context_budget=exc.context_budget)
        except VLLMError as exc:
            response.update(error=str(exc), error_kind=MODEL_SERVICE_ERROR)
        except ValueError as exc:
            response["error"] = str(exc)

        encoded = _line(response)
        detail = response.get("value")
        if len(encoded) > _RESPONSE_LIMIT and method == "get_attempt" and isinstance(detail, dict):
            response["value"] = _limited_detail(detail)
            encoded = _line(response)
        response_limit = self._model_response_limit if model_query else _RESPONSE_LIMIT
        if len(encoded) > response_limit:
            response.pop("value", None)
            response["error"] = f"The history response exceeds {response_limit} bytes."
            encoded = _line(response)
        exchange = HistoryExchange(sequence, request, response)
        if model_query:
            self._log.finish_model_exchange(
                exchange, task_run_id=self._task_run_id,
                worker_call_id=self._worker_call_id if self._task_run_id is None else None,
                attempt_id=self._attempt_id if self._task_run_id is None and self._worker_call_id is None else None,
            )
        else:
            self._record(exchange)
        return encoded

    def _record(self, exchange: HistoryExchange) -> None:
        if self._task_run_id is not None:
            self._log.record_task_history_exchange(self._task_run_id, exchange)
        elif self._worker_call_id is None:
            self._log.record_history_exchange(self._attempt_id, exchange)
        else:
            self._log.record_worker_history_exchange(self._worker_call_id, exchange)

    def _read(self, method: JsonValue, params: JsonValue) -> JsonValue:
        if not isinstance(params, dict):
            raise ValueError("History query parameters must be an object.")
        if method == MODEL_METHOD and self._model_chat is not None:
            messages, tools = params.get("messages"), params.get("tools")
            if (params.keys() - {"messages", "tools", "max_tokens", "tool_choice"}
                    or not {"messages", "tools"} <= params.keys()
                    or not isinstance(messages, list) or (tools is not None and not isinstance(tools, list))):
                raise ValueError("Model requests require messages and optional tools.")
            options = {}
            if "max_tokens" in params:
                max_tokens = params["max_tokens"]
                if type(max_tokens) is not int or max_tokens < 1:
                    raise ValueError("max_tokens must be a positive integer.")
                options["max_tokens"] = max_tokens
            if "tool_choice" in params:
                if params["tool_choice"] != "required" or not tools:
                    raise ValueError('tool_choice must be "required" with a nonempty tool list.')
                options["tool_choice"] = "required"
            return self._model_chat(messages, tools, **options)
        if method == "get_task_run" and self._task_id is not None:
            return self._get_task_run(params)
        if method == "read_task_run" and self._task_id is not None:
            return self._read_task_run(params)
        if self._task_run_id is not None:
            raise ValueError("The task role can only read scoped task runs.")
        if method == "list_attempts":
            return self._list(params)
        if method == "get_attempt":
            return self._get(params)
        if method == "list_experiences":
            return self._list_experiences(params)
        if method == "get_experience":
            return self._get_experience(params)
        if method == "read_experience_evidence":
            return self._read_experience_evidence(params)
        if method == "read_attempt_text":
            return self._read_text(params)
        if method == "read_attempt_evidence":
            return self._read_attempt_evidence(params)
        if method in ENVIRONMENT_METHODS and self._environment is not None:
            return self._read_environment(method, params)
        raise ValueError("Unknown history operation.")

    def _get_task_run(self, params: dict[str, JsonValue]) -> dict[str, JsonValue] | None:
        if params.keys() != {"run_id"}:
            raise ValueError("Task history requires a valid run ID.")
        run = self._visible_task_run(params["run_id"])
        if run is None:
            return None
        detail = {
            "run_id": run.run_id, "task": asdict(run.task), "version_id": run.version_id, "commit": run.commit,
            "image_id": run.image_id, "assessor_id": run.assessor_id, "assessor_error": run.assessor_error,
            "candidate_attempt_id": run.candidate_attempt_id, "baseline_run_id": run.baseline_run_id,
            "regression": run.regression,
            "observation": run.observation.to_dict(),
            "assessment": asdict(run.assessment) if run.assessment is not None else None,
        }
        if len(_line(detail)) > _TEXT_PAGE_BYTES:
            detail["task"]["task_input"] = _excerpt(_line(run.task.task_input).decode("utf-8"))
            detail["observation"]["output"] = _excerpt(_line(run.observation.output).decode("utf-8"))
            detail["observation"]["trace"] = []
            if run.assessment is not None:
                for key in ("expected", "evidence"):
                    detail["assessment"][key] = _excerpt(_line(detail["assessment"][key]).decode("utf-8"))
            detail["detail_truncated"] = True
        return detail

    def _read_task_run(self, params: dict[str, JsonValue]) -> dict[str, JsonValue] | None:
        field = params.get("field")
        if params.keys() - {"run_id", "field", "offset", "limit", "event_id"} or field not in (
            "task", "observation", "assessment", "trajectory", "event",
        ):
            raise ValueError("Task run pages support task, observation, assessment, trajectory or event.")
        if self._task_run_id is not None and field in ("trajectory", "event"):
            raise ValueError("Trajectory pages are available to the improvement role.")
        event_id = params.get("event_id")
        if field == "event":
            if type(event_id) is not int or not 1 <= event_id <= 2**63 - 1:
                raise ValueError("An event page requires a positive event_id from the trajectory index.")
        elif "event_id" in params:
            raise ValueError("event_id is only accepted for event pages.")
        offset, limit = _page_bounds(params)
        run = self._visible_task_run(params.get("run_id"))
        if run is None:
            return None
        if field == "trajectory":
            _, value = self._read_log.task_trajectory_index(run.run_id)
        elif field == "event":
            value = self._read_log.task_trajectory_event(run.run_id, event_id)
        else:
            value = getattr(run, field)
            if value is not None:
                value = value.to_dict() if field == "observation" else asdict(value)
        if value is None:
            return None
        source = json.dumps(value, ensure_ascii=False, allow_nan=False)
        if offset > len(source):
            raise ValueError("Task run page offset exceeds the field length.")
        return _text_page(source, offset, limit, _TEXT_PAGE_BYTES)

    def _visible_task_run(self, run_id: JsonValue) -> TaskRunRecord | None:
        if not isinstance(run_id, str) or not _ATTEMPT_ID.fullmatch(run_id):
            raise ValueError("Task history requires a valid run ID.")
        if self._panel_run_ids is not None and run_id not in self._panel_run_ids:
            return None
        try:
            run = self._read_log.task_run(run_id, _timeout=_QUERY_DB_TIMEOUT)
        except KeyError:
            return None
        if self._panel_run_ids is not None:
            visible = run.finished_at is not None
        else:
            visible = run.experiment_id == self._experiment_id and run.task.task_id == self._task_id
        if not visible or run.observation is None:
            return None
        return run

    def _read_environment(self, method: str, params: dict[str, JsonValue]) -> dict[str, JsonValue]:
        assert self._environment is not None
        offset = params.get("offset", 0)
        if type(offset) is not int or offset < 0:
            raise ValueError("Environment offset must be a non-negative integer.")
        if method == "list_environment_files":
            limit = params.get("limit", 100)
            if params.keys() - {"offset", "limit"} or type(limit) is not int or not 1 <= limit <= 100:
                raise ValueError("List at most 100 environment paths per page.")
            names = sorted(self._environment)
            return {"files": names[offset:offset + limit],
                    "next_offset": offset + limit if offset + limit < len(names) else None}

        path = params.get("path")
        limit = params.get("limit", 48 * 1024)
        if params.keys() - {"path", "offset", "limit"} or type(limit) is not int or not 1 <= limit <= 48 * 1024:
            raise ValueError("Read at most 49152 bytes of an environment file per page.")
        if not isinstance(path, str) or path not in self._environment:
            raise ValueError("The requested file is not in this environment version.")
        data = self._environment[path]
        next_offset = min(offset + limit, len(data))
        return {
            "path": path, "encoding": "base64", "data": base64.b64encode(data[offset:next_offset]).decode("ascii"),
            "next_offset": next_offset if next_offset < len(data) else None, "total_bytes": len(data),
        }

    def _list(self, params: dict[str, JsonValue]) -> list[dict[str, JsonValue]]:
        if params.keys() - {"parent_version_id", "status", "limit"}:
            raise ValueError("Unknown list_attempts parameter.")
        parent = _parent_version(params.get("parent_version_id"))
        raw_status = params.get("status")
        try:
            status = None if raw_status is None else AttemptStatus(raw_status)
        except ValueError:
            raise ValueError("Unknown attempt status.") from None
        if status == AttemptStatus.RUNNING:
            raise ValueError("History exposes only finished attempts.")
        limit = _list_limit(params.get("limit", 5))
        if self._prior_attempt_ids is not None:
            records = []
            for attempt_id in reversed(self._prior_attempt_ids):
                item = self._get_finished(attempt_id)
                if (item is not None and (parent is None or item.parent_version_id == parent)
                        and (status is None or item.status == status)):
                    records.append(_summary(item))
                    if len(records) == limit:
                        break
            return records
        records = self._read_log.list_attempts(
            parent_version_id=parent,
            status=status,
            limit=limit,
            finished_only=True,
            experiment_id=self._experiment_id,
            match_experiment=True,
            _timeout=_QUERY_DB_TIMEOUT,
        )
        return [_summary(record) for record in records]

    def _list_experiences(self, params: dict[str, JsonValue]) -> list[dict[str, JsonValue]]:
        if self._prior_attempt_ids is not None:
            return []
        if params.keys() - {"parent_version_id", "scope", "kind", "limit", "offset"}:
            raise ValueError("Unknown list_experiences parameter.")
        scope = params.get("scope")
        if scope is not None and (not isinstance(scope, str) or not scope.strip()):
            raise ValueError("Experience scope must be a non-empty string.")
        experiences = self._read_log.list_experiences(
            parent_version_id=_parent_version(params.get("parent_version_id")),
            scope=scope,
            kind=params.get("kind"),
            limit=_list_limit(params.get("limit", 5)),
            offset=params.get("offset", 0),
            experiment_id=self._experiment_id,
            match_experiment=True,
            _timeout=_QUERY_DB_TIMEOUT,
        )
        return [
            {
                "attempt_id": item.attempt_id,
                "execution_id": item.execution_id,
                "source_execution_id": item.source_execution_id or item.execution_id,
                "child_version_id": item.child_version_id,
                "parent_version_id": item.parent_version_id,
                "kind": item.experience_kind,
                "effect_id": item.expected_effect.effect_id,
                "scope": _excerpt(item.expected_effect.scope),
                "target": _excerpt(item.expected_effect.target),
                "criterion": _excerpt(item.expected_effect.criterion),
                "observation": _excerpt(item.assessment.observation),
            }
            for item in experiences
        ]

    def _get_experience(self, params: dict[str, JsonValue]) -> dict[str, JsonValue] | None:
        if params.keys() != {"attempt_id", "execution_id", "effect_id"}:
            raise ValueError("An experience requires attempt_id, execution_id and effect_id.")
        item = self._lookup_experience(params)
        if item is None:
            return None
        source_id = item.source_execution_id or item.execution_id
        workers = self._read_log.worker_calls(item.attempt_id, execution_id=source_id)
        result = {
            "attempt_id": item.attempt_id,
            "execution_id": item.execution_id,
            "source_execution_id": source_id,
            "parent_version_id": item.parent_version_id,
            "child_version_id": item.child_version_id,
            "experiment_id": self._experiment_id,
            "kind": item.experience_kind,
            "recorded_at": item.recorded_at,
            "expected_effect": {
                "effect_id": item.expected_effect.effect_id,
                "scope": item.expected_effect.scope,
                "target": item.expected_effect.target,
                "criterion": item.expected_effect.criterion,
            },
            "assessment": {
                "verdict": item.assessment.verdict.value,
                "observation": item.assessment.observation,
            },
            "conditions": [
                {"phase": call.phase, "version_id": call.version_id, "commit": call.commit,
                 "image_id": call.image_id, "timeout_seconds": call.timeout_seconds,
                 "max_output_bytes": call.max_output_bytes, "status": call.status}
                for call in workers
            ],
            "evidence_preview": _text_page(_evidence_text(item), 0, 2048, 8 * 1024),
        }
        if len(_line(result)) > _TEXT_PAGE_BYTES:
            for field in ("scope", "target", "criterion"):
                result["expected_effect"][field] = _excerpt(result["expected_effect"][field])
            result["assessment"]["observation"] = _excerpt(item.assessment.observation)
            result["detail_truncated"] = True
        return result

    def _read_experience_evidence(self, params: dict[str, JsonValue]) -> dict[str, JsonValue] | None:
        if params.keys() - {"attempt_id", "execution_id", "effect_id", "offset", "limit"}:
            raise ValueError("Unknown experience evidence parameter.")
        offset, limit = _page_bounds(params)
        item = self._lookup_experience(params)
        if item is None:
            return None
        text = _evidence_text(item)
        if offset > len(text):
            raise ValueError("Evidence offset exceeds the evidence length.")
        return _text_page(text, offset, limit, _TEXT_PAGE_BYTES)

    def _lookup_experience(self, params: dict[str, JsonValue]) -> RecordedEffect | None:
        if self._prior_attempt_ids is not None:
            return None
        execution_id, effect_id = params.get("execution_id"), params.get("effect_id")
        if not isinstance(execution_id, str) or not execution_id.strip():
            raise ValueError("An experience requires an execution ID.")
        if not isinstance(effect_id, str) or not effect_id.strip():
            raise ValueError("An experience requires an effect ID.")
        record = self._get_finished(params.get("attempt_id"))
        if record is None:
            return None
        return self._read_log.get_experience(
            record.attempt_id, execution_id, effect_id, _timeout=_QUERY_DB_TIMEOUT,
        )

    def _get(self, params: dict[str, JsonValue]) -> dict[str, JsonValue] | None:
        if params.keys() != {"attempt_id"}:
            raise ValueError("get_attempt requires one attempt_id parameter.")
        record = self._get_finished(params["attempt_id"])
        if record is None:
            return None
        if self._prior_attempt_ids is not None:
            return _summary(record)
        detail = asdict(record)
        if record.experiment_id is None:
            detail.pop("experiment_id")
        if record.task_run_id is None:
            detail.pop("task_run_id")
        diagnostics = proposal_diagnostics(self._read_log, record)
        if diagnostics:
            detail["diagnostics"] = diagnostics
        return {**detail, "child_version_id": record.child_version_id}

    def _read_text(self, params: dict[str, JsonValue]) -> dict[str, JsonValue] | None:
        if params.keys() - {"attempt_id", "field", "offset", "limit"}:
            raise ValueError("Unknown read_attempt_text parameter.")
        field = params.get("field", "patch")
        if field not in ("patch", "rationale", "error_message"):
            raise ValueError("History text field must be patch, rationale, or error_message.")
        if self._prior_attempt_ids is not None and field == "patch":
            return None
        offset, limit = _page_bounds(params)
        record = self._get_finished(params.get("attempt_id"))
        if record is None:
            return None
        text = record.error_message if field == "error_message" else (record.proposal or {}).get(field)
        if not isinstance(text, str):
            return None
        if offset > len(text):
            raise ValueError("History text offset exceeds the field length.")
        return _text_page(text, offset, limit, _TEXT_PAGE_BYTES)

    def _read_attempt_evidence(self, params: dict[str, JsonValue]) -> dict[str, JsonValue] | None:
        if self._prior_attempt_ids is not None:
            return None
        field = params.get("field")
        if params.keys() - {"attempt_id", "field", "offset", "limit"} or field not in ("model", "tools"):
            raise ValueError("Attempt evidence pages support model or tools.")
        offset, limit = _page_bounds(params)
        record = self._get_finished(params.get("attempt_id"))
        if record is None:
            return None
        call = _latest_proposal_call(self._read_log, record.attempt_id)
        if field == "model":
            evidence = [
                {"sequence": exchange.sequence, "response": exchange.response}
                for exchange in _proposal_model_calls(self._read_log, call)
            ]
        else:
            evidence = self._read_log.tool_events(call.call_id) if call is not None else ()
        source = json.dumps(evidence, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        if offset > len(source):
            raise ValueError("Attempt evidence offset exceeds the field length.")
        return _text_page(source, offset, limit, _TEXT_PAGE_BYTES)

    def _get_finished(self, attempt_id: JsonValue) -> AttemptRecord | None:
        if not isinstance(attempt_id, str) or not _ATTEMPT_ID.fullmatch(attempt_id):
            raise ValueError("History detail requires one valid attempt ID.")
        if self._prior_attempt_ids is not None and attempt_id not in self._prior_attempt_ids:
            return None
        try:
            record = self._read_log.get(attempt_id, _timeout=_QUERY_DB_TIMEOUT)
        except KeyError:
            return None
        if record.status == AttemptStatus.RUNNING or record.experiment_id != self._experiment_id:
            return None
        return record


def proposal_diagnostics(log: AttemptLog, record: AttemptRecord) -> dict[str, JsonValue]:
    """Summarize facts from a finished proposal attempt for the next work order."""
    if record.status in (AttemptStatus.RUNNING, AttemptStatus.ARCHIVED):
        return {}
    diagnostics: dict[str, JsonValue] = {}
    if record.error_message is not None:
        diagnostics["attempt_error"] = {"type": record.error_type, "message": record.error_message[:320]}
    call = _latest_proposal_call(log, record.attempt_id)
    model_calls = _proposal_model_calls(log, call)
    if model_calls:
        response = model_calls[-1].response
        reply: dict[str, JsonValue] = {"sequence": model_calls[-1].sequence}
        value = response.get("value")
        if isinstance(value, dict):
            message, usage = value.get("message"), value.get("usage")
            content = message.get("content") if isinstance(message, dict) else None
            reply["finish_reason"] = value.get("finish_reason")
            reply["completion_tokens"] = usage.get("completion_tokens") if isinstance(usage, dict) else None
            if isinstance(content, str):
                reply["content_tail"] = content[-320:]
                reply["content_chars"] = len(content)
            tool_calls = message.get("tool_calls") if isinstance(message, dict) else None
            if isinstance(tool_calls, list) and tool_calls:
                reply["tool_call_count"] = len(tool_calls)
                names = []
                for invocation in tool_calls[:8]:
                    function = invocation.get("function") if isinstance(invocation, dict) else None
                    name = function.get("name") if isinstance(function, dict) else None
                    if isinstance(name, str):
                        names.append(name[:64])
                reply["tool_names"] = names
        elif response.get("type") == "model_pending":
            reply["status"] = "pending"
        elif isinstance(response.get("error"), str):
            reply["error"] = response["error"][:320]
        diagnostics["latest_model_reply"] = reply
    events = log.tool_events(call.call_id) if call is not None else ()
    if events:
        diagnostics["latest_tool_event"] = _tool_event_summary(events[-1])
        if events[-1]["phase"] != "failed":
            failure = next((event for event in reversed(events) if event["phase"] == "failed"), None)
            if failure is not None:
                diagnostics["latest_tool_failure"] = _tool_event_summary(failure)
    if model_calls or events:
        diagnostics["read_with"] = "history.read_attempt_evidence"
    return diagnostics


def _latest_proposal_call(log: AttemptLog, attempt_id: str) -> WorkerCall | None:
    return next((
        call for call in reversed(log.worker_calls(attempt_id, _timeout=_QUERY_DB_TIMEOUT))
        if call.phase == "proposal" and call.finished_at is not None
    ), None)


def _proposal_model_calls(log: AttemptLog, call: WorkerCall | None) -> tuple[HistoryExchange, ...]:
    exchanges = log.worker_history_exchanges(call.call_id) if call is not None else ()
    return tuple(exchange for exchange in exchanges if exchange.request.get("method") == MODEL_METHOD)


def _tool_event_summary(event: dict[str, JsonValue]) -> dict[str, JsonValue]:
    summary = {key: event[key] for key in ("id", "tool", "phase") if key in event}
    if event["phase"] == "failed":
        error = event["error"]
        descriptor = error["message"]
        message = descriptor.get("value")
        summary["error_type"] = error["type"]
        if isinstance(message, str):
            summary["message"] = message[:320]
        elif "preview" in descriptor:
            summary["message_preview"] = descriptor["preview"]["head"][:320]
    elif event["phase"] == "succeeded":
        summary["result_size_bytes"] = event["result"]["size_bytes"]
    return summary


def _parent_version(value: JsonValue) -> str | None:
    if value is not None and (not isinstance(value, str) or not _VERSION_ID.fullmatch(value)):
        raise ValueError("parent_version_id must be a full agent version ID.")
    return value


def _page_bounds(params: dict[str, JsonValue]) -> tuple[int, int]:
    offset = params.get("offset", 0)
    if type(offset) is not int or offset < 0:
        raise ValueError("History text offset must be a non-negative integer.")
    limit = params.get("limit", _RESPONSE_LIMIT)
    if type(limit) is not int or not 1 <= limit <= _RESPONSE_LIMIT:
        raise ValueError(f"History text limit must be an integer from 1 to {_RESPONSE_LIMIT}.")
    return offset, limit


def _evidence_text(item: RecordedEffect) -> str:
    return json.dumps(item.assessment.evidence, ensure_ascii=False, allow_nan=False)


def _list_limit(value: JsonValue) -> int:
    if type(value) is not int or not 1 <= value <= _ROW_LIMIT:
        raise ValueError(f"History limit must be an integer from 1 to {_ROW_LIMIT}.")
    return value


def _summary(record: AttemptRecord) -> dict[str, JsonValue]:
    rationale = record.proposal.get("rationale") if record.proposal else None
    return {
        "attempt_id": record.attempt_id,
        "parent_version_id": record.parent_version_id,
        "status": record.status.value,
        "finished_at": record.finished_at,
        "duration_ms": record.duration_ms,
        "child_version_id": record.child_version_id,
        "child_commit": record.child_commit,
        "rationale": _excerpt(rationale),
        "error_type": _excerpt(record.error_type),
        "error_message": _excerpt(record.error_message),
    }


def _limited_detail(detail: dict[str, JsonValue]) -> dict[str, JsonValue]:
    result = {
        **detail,
        "detail_truncated": True,
        "error_type": _excerpt(detail.get("error_type")),
        "error_message": _excerpt(detail.get("error_message")),
    }
    proposal = detail.get("proposal")
    if isinstance(proposal, dict):
        result["proposal"] = {
            "parent_id": proposal.get("parent_id"),
            "rationale": _excerpt(proposal.get("rationale")),
        }
        patch = proposal.get("patch")
        if isinstance(patch, str):
            result["patch_preview"] = _text_page(patch, 0, 2048, 8 * 1024)
    return result


def _excerpt(value: JsonValue) -> str | None:
    return _bounded_prefix(value[:1024], _SUMMARY_TEXT_BYTES) if isinstance(value, str) else None


def _text_page(text: str, offset: int, limit: int, byte_limit: int) -> dict[str, JsonValue]:
    chunk = _bounded_prefix(text[offset:offset + limit], byte_limit)
    end = offset + len(chunk)
    return {
        "text": chunk,
        "offset": offset,
        "next_offset": end if end < len(text) else None,
        "total_chars": len(text),
    }


def _bounded_prefix(text: str, byte_limit: int) -> str:
    if len(_line(text)) <= byte_limit:
        return text
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if len(_line(text[:middle])) <= byte_limit:
            low = middle
        else:
            high = middle - 1
    return text[:low]


def _line(value: JsonValue) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
