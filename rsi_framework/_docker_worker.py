"""Container entry point for strategy calls and optional history requests."""

import json
import sys
from contextlib import redirect_stdout
from dataclasses import asdict
from functools import partial
from traceback import format_exception
from types import ModuleType
from typing import BinaryIO

from .core import (
    AgentVersion,
    CaseFeedback,
    FATAL_IMPROVER_ERROR,
    IMPROVER_STALLED_NO_NEW_EVIDENCE,
    HistoryQueryError,
    ImproverStalledNoNewEvidence,
    ImprovementContext,
    ImprovementWorkOrder,
    JsonValue,
    MODEL_CONTEXT_BUDGET_ERROR,
    ModelContextBudgetError,
    ParentStrategySources,
    PatchProposal,
    Proposal,
    StrategyRef,
    TASK_MODEL_RESPONSE_BYTES,
    TaskRequest,
    TaskWorkOrder,
)
from .model import _install_model
from .task_workspace import install_task_workspace, record_task_return
from .tracing import _capture_steps
from .tools import _install_tools
from .workspace import _install_workspace

_RESPONSE_LIMIT = 128 * 1024


class _HistoryClient:
    def __init__(self, reader: BinaryIO, writer: BinaryIO, *, task_workspace: bool = False) -> None:
        self._reader = reader
        self._writer = writer
        self._sequence = 0
        self._model_response_limit = TASK_MODEL_RESPONSE_BYTES if task_workspace else _RESPONSE_LIMIT

    def list_attempts(
        self,
        *,
        parent_version_id: str | None = None,
        status: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, JsonValue]]:
        return self._query(
            "list_attempts", {"parent_version_id": parent_version_id, "status": status, "limit": limit},
        )

    def get_attempt(self, attempt_id: str) -> dict[str, JsonValue] | None:
        return self._query("get_attempt", {"attempt_id": attempt_id})

    def get_task_run(self, run_id: str) -> dict[str, JsonValue] | None:
        return self._query("get_task_run", {"run_id": run_id})

    def read_task_run(
        self, run_id: str, *, field: str, offset: int = 0, limit: int = 128 * 1024,
        event_id: int | None = None,
    ) -> dict[str, JsonValue] | None:
        params = {"run_id": run_id, "field": field, "offset": offset, "limit": limit}
        if event_id is not None:
            params["event_id"] = event_id
        return self._query("read_task_run", params)

    def list_experiences(
        self,
        *,
        parent_version_id: str | None = None,
        scope: str | None = None,
        kind: str | None = None,
        limit: int = 5,
        offset: int = 0,
    ) -> list[dict[str, JsonValue]]:
        params = {"parent_version_id": parent_version_id, "scope": scope, "kind": kind, "limit": limit}
        if type(offset) is not int or offset != 0:
            params["offset"] = offset
        return self._query("list_experiences", params)

    def get_experience(
        self, attempt_id: str, execution_id: str, effect_id: str,
    ) -> dict[str, JsonValue] | None:
        return self._query(
            "get_experience",
            {"attempt_id": attempt_id, "execution_id": execution_id, "effect_id": effect_id},
        )

    def read_experience_evidence(
        self,
        attempt_id: str,
        execution_id: str,
        effect_id: str,
        *,
        offset: int = 0,
        limit: int = 128 * 1024,
    ) -> dict[str, JsonValue] | None:
        return self._query(
            "read_experience_evidence",
            {"attempt_id": attempt_id, "execution_id": execution_id, "effect_id": effect_id, "offset": offset, "limit": limit},
        )

    def read_attempt_text(
        self,
        attempt_id: str,
        *,
        field: str = "patch",
        offset: int = 0,
        limit: int = 128 * 1024,
    ) -> dict[str, JsonValue] | None:
        return self._query(
            "read_attempt_text",
            {"attempt_id": attempt_id, "field": field, "offset": offset, "limit": limit},
        )

    def read_attempt_evidence(
        self, attempt_id: str, *, field: str, offset: int = 0, limit: int = 128 * 1024,
    ) -> dict[str, JsonValue] | None:
        return self._query(
            "read_attempt_evidence",
            {"attempt_id": attempt_id, "field": field, "offset": offset, "limit": limit},
        )

    def list_files(self, *, offset: int = 0, limit: int = 100) -> dict[str, JsonValue]:
        return self._query("list_environment_files", {"offset": offset, "limit": limit})

    def read_file(
        self, path: str, *, offset: int = 0, limit: int = 48 * 1024,
    ) -> dict[str, JsonValue]:
        return self._query("read_environment_file", {"path": path, "offset": offset, "limit": limit})

    def chat(
        self, messages: list[dict[str, JsonValue]], tools: list[dict[str, JsonValue]] | None, *,
        max_tokens: int | None = None, tool_choice: str | None = None,
    ) -> JsonValue:
        params: dict[str, JsonValue] = {"messages": messages, "tools": tools}
        if max_tokens is not None:
            params["max_tokens"] = max_tokens
        if tool_choice is not None:
            params["tool_choice"] = tool_choice
        return self._query("model_chat", params)

    def _query(self, method: str, params: dict[str, JsonValue]) -> JsonValue:
        self._sequence += 1
        _write_json(self._writer, {
            "type": "history_query", "id": self._sequence, "method": method, "params": params,
        })
        limit = self._model_response_limit if method == "model_chat" else _RESPONSE_LIMIT
        line = self._reader.readline(limit + 1)
        if not line:
            raise HistoryQueryError("The host closed the history channel.")
        if len(line) > limit or not line.endswith(b"\n"):
            raise HistoryQueryError("The host returned an oversized or incomplete history response.")
        response = json.loads(line)
        if response.get("type") != "history_response" or response.get("id") != self._sequence:
            raise HistoryQueryError("The host returned a mismatched history response.")
        if "error" in response:
            if method == "model_chat" and response.get("error_kind") == MODEL_CONTEXT_BUDGET_ERROR:
                raise ModelContextBudgetError(response["error"])
            raise HistoryQueryError(response["error"])
        return response["value"]


def _write_json(writer: BinaryIO, value: JsonValue) -> None:
    encoded = json.dumps(value, allow_nan=False, ensure_ascii=False).encode("utf-8")
    _write_frame(writer, encoded + b"\n")


def _write_frame(writer: BinaryIO, frame: bytes) -> None:
    # The worker runs with unbuffered stdout, which can report a short write.
    remaining = memoryview(frame)
    while remaining:
        written = writer.write(remaining)
        if not written:
            raise OSError("Worker protocol write made no progress.")
        remaining = remaining[written:]
    writer.flush()


def _context_from_json(
    data: dict, history: _HistoryClient | None, *, expose_environment: bool,
) -> ImprovementContext:
    parent = data["parent"]
    sources = data.get("sources")
    order = data.get("work_order")
    return ImprovementContext(
        AgentVersion(
            StrategyRef(**parent["task_strategy"]),
            StrategyRef(**parent["improvement_strategy"]),
            parent["parent_id"],
            parent.get("tools_revision"),
            parent.get("environment_revision"),
        ),
        tuple(CaseFeedback(**record) for record in data["development_feedback"]),
        ParentStrategySources(**sources) if sources is not None else None,
        history,
        history if expose_environment else None,
        ImprovementWorkOrder(**{**order, "task": TaskRequest(**order["task"])}) if order is not None else None,
    )


def _run_improver(module: ModuleType, request: dict, history: _HistoryClient | None) -> JsonValue:
    context = _context_from_json(request["input"], history, expose_environment=request.get("environment_protocol") == 1)
    try:
        exec(compile(request["source"], "<candidate.propose>", "exec"), module.__dict__)
        proposal = module.propose(context)
        if proposal is not None and not isinstance(proposal, (Proposal, PatchProposal)):
            raise TypeError("propose() must return a Proposal, PatchProposal, or None.")
        if proposal is None:
            return None
        result = asdict(proposal)
        if not result["expected_effects"]:
            result.pop("expected_effects")
        if result["decision"] is None:
            result.pop("decision")
        return result
    except ImproverStalledNoNewEvidence as exc:
        return {IMPROVER_STALLED_NO_NEW_EVIDENCE: str(exc)}
    except (HistoryQueryError, OSError, MemoryError):
        raise
    except (Exception, SystemExit) as exc:
        if not request.get("report_improver_failure"):
            raise
        return {FATAL_IMPROVER_ERROR: "".join(format_exception(exc, limit=8))[-4000:].strip()}


def main() -> None:
    reader, writer = sys.stdin.buffer, sys.stdout.buffer
    request = json.loads(reader.readline())
    operation = request["operation"]
    if operation not in ("solve", "propose"):
        raise ValueError(f"Unknown strategy operation: {operation!r}")
    task_workspace = request.get("task_workspace_protocol") == 1
    history = (_HistoryClient(reader, writer, task_workspace=task_workspace)
               if request.get("history_protocol") == 1 else None)
    trace_enabled = request.get("trace_protocol") == 1
    tool_events_enabled = request.get("tool_event_protocol") == 1
    task_files = None
    task_output_limit = 0
    if task_workspace:
        if operation != "solve":
            raise ValueError("Only a task run can request a task workspace.")
        order = request["task_work_order"]
        task_files = order["task"]["task_input"]["files"]
        task_output_limit = order["limits"]["max_output_bytes"]

    def record_tool_event(event: dict[str, JsonValue]) -> None:
        _write_json(writer, event)

    def record_trajectory(kind: str, payload: dict[str, JsonValue]) -> None:
        _write_json(writer, {"type": "task_trajectory", "kind": kind, "payload": payload})

    module = ModuleType("rsi_candidate")
    sys.modules[module.__name__] = module
    with (redirect_stdout(sys.stderr), _capture_steps(partial(_write_frame, writer) if trace_enabled else None),
          _install_model(history.chat if history is not None and request.get("model") is not None else None),
          _install_workspace(request.get("workspace_v1")),
          install_task_workspace(task_files, record_trajectory, task_output_limit),
          _install_tools(request.get("tools", []), record_tool_events=record_tool_event if tool_events_enabled else None)):
        if operation == "solve":
            exec(compile(request["source"], "<candidate.solve>", "exec"), module.__dict__)
            order = request.get("task_work_order")
            if order is not None and callable(getattr(module, "solve_task", None)):
                result = module.solve_task(TaskWorkOrder(
                    **{**order, "task": TaskRequest(**order["task"])}, history=history,
                ))
            else:
                result = module.solve(order["task"]["task_input"] if order is not None else request["input"])
            record_task_return(result)
        else:
            result = _run_improver(module, request, history)
    if history is not None or trace_enabled or tool_events_enabled:
        result = {"type": "result", "value": result}
    _write_json(writer, result)


if __name__ == "__main__":
    main()
