"""Container entry point for strategy calls and optional history requests."""

import json
import sys
from contextlib import redirect_stdout
from dataclasses import asdict
from traceback import format_exception
from types import ModuleType
from typing import BinaryIO

from .core import (
    AgentVersion,
    CaseFeedback,
    FATAL_IMPROVER_ERROR,
    HistoryQueryError,
    ImprovementContext,
    ImprovementWorkOrder,
    JsonValue,
    ParentStrategySources,
    PatchProposal,
    Proposal,
    StrategyRef,
    TaskRequest,
    TaskWorkOrder,
)
from .model import _install_model
from .tracing import _capture_steps
from .tools import _install_tools
from .workspace import _install_workspace

_RESPONSE_LIMIT = 128 * 1024


class _HistoryClient:
    def __init__(self, reader: BinaryIO, writer: BinaryIO) -> None:
        self._reader = reader
        self._writer = writer
        self._sequence = 0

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
    ) -> dict[str, JsonValue] | None:
        return self._query("read_task_run", {"run_id": run_id, "field": field, "offset": offset, "limit": limit})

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

    def chat(self, messages: list[dict[str, JsonValue]], tools: list[dict[str, JsonValue]] | None) -> JsonValue:
        return self._query("model_chat", {"messages": messages, "tools": tools})

    def _query(self, method: str, params: dict[str, JsonValue]) -> JsonValue:
        self._sequence += 1
        _write_json(self._writer, {
            "type": "history_query", "id": self._sequence, "method": method, "params": params,
        })
        line = self._reader.readline(_RESPONSE_LIMIT + 1)
        if not line:
            raise HistoryQueryError("The host closed the history channel.")
        if len(line) > _RESPONSE_LIMIT or not line.endswith(b"\n"):
            raise HistoryQueryError("The host returned an oversized or incomplete history response.")
        response = json.loads(line)
        if response.get("type") != "history_response" or response.get("id") != self._sequence:
            raise HistoryQueryError("The host returned a mismatched history response.")
        if "error" in response:
            raise HistoryQueryError(response["error"])
        return response["value"]


def _write_json(writer: BinaryIO, value: JsonValue) -> None:
    encoded = json.dumps(value, allow_nan=False, ensure_ascii=False).encode("utf-8")
    writer.write(encoded + b"\n")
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
    history = _HistoryClient(reader, writer) if request.get("history_protocol") == 1 else None
    trace_enabled = request.get("trace_protocol") == 1
    tool_events_enabled = request.get("tool_event_protocol") == 1

    def record_tool_event(event: dict[str, JsonValue]) -> None:
        _write_json(writer, event)

    module = ModuleType("rsi_candidate")
    sys.modules[module.__name__] = module
    with (redirect_stdout(sys.stderr), _capture_steps(writer if trace_enabled else None),
          _install_model(history.chat if history is not None and request.get("model") is not None else None),
          _install_workspace(request.get("workspace_v1")),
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
        else:
            result = _run_improver(module, request, history)
    if history is not None or trace_enabled or tool_events_enabled:
        result = {"type": "result", "value": result}
    _write_json(writer, result)


if __name__ == "__main__":
    main()
