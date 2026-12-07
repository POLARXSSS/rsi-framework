"""Versioning and dispatch for separately replaceable agent strategies."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, TypeAlias

JsonValue: TypeAlias = (
    bool | int | float | str | None | list["JsonValue"] | dict[str, "JsonValue"]
)


@dataclass(frozen=True, slots=True)
class StrategyRef:
    """A reference to a specific, immutable revision of a strategy."""

    name: str
    revision: str

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.revision.strip():
            raise ValueError("A strategy reference requires a name and a revision.")


@dataclass(frozen=True, slots=True)
class AgentVersion:
    task_strategy: StrategyRef
    improvement_strategy: StrategyRef
    parent_id: str | None = None
    tools_revision: str | None = None
    environment_revision: str | None = None

    @property
    def version_id(self) -> str:
        payload = {
            "parent_id": self.parent_id,
            "task_strategy": [self.task_strategy.name, self.task_strategy.revision],
            "improvement_strategy": [
                self.improvement_strategy.name,
                self.improvement_strategy.revision,
            ],
        }
        if self.tools_revision is not None:
            payload["tools_revision"] = self.tools_revision
        if self.environment_revision is not None:
            payload["environment_revision"] = self.environment_revision
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def derive(self, proposal: Proposal) -> AgentVersion:
        parent_id = self.version_id
        if proposal.parent_id != parent_id:
            raise ValueError("The proposal targets a different parent version.")
        task = proposal.task_strategy or self.task_strategy
        improvement = proposal.improvement_strategy or self.improvement_strategy
        if task == self.task_strategy and improvement == self.improvement_strategy:
            raise ValueError("The proposal does not change either strategy.")
        return AgentVersion(task, improvement, parent_id, self.tools_revision, self.environment_revision)


@dataclass(frozen=True, slots=True)
class ExpectedEffect:
    """A testable effect declared before the candidate is run."""

    effect_id: str
    scope: str
    target: str
    criterion: str

    def __post_init__(self) -> None:
        for name in ("effect_id", "scope", "target", "criterion"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"An expected effect requires non-empty {name}.")


def _freeze_effects(effects: tuple[ExpectedEffect, ...]) -> tuple[ExpectedEffect, ...]:
    effects = tuple(effects)
    if any(not isinstance(effect, ExpectedEffect) for effect in effects):
        raise ValueError("Expected effects must be ExpectedEffect values.")
    if len({effect.effect_id for effect in effects}) != len(effects):
        raise ValueError("Expected effect IDs must be unique within a proposal.")
    return effects


EDITABLE_AREAS = ("task_strategy", "host", "memory", "tools", "improvement_strategy")


@dataclass(frozen=True, slots=True)
class ImprovementDecision:
    """The objective and change targets selected by the improvement strategy."""

    goal: str
    considered: dict[str, str]
    targets: tuple[str, ...]
    regression_run_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.goal, str) or not self.goal.strip():
            raise ValueError("An improvement decision requires a goal.")
        if not isinstance(self.considered, dict) or any(
            not isinstance(key, str) or not key.strip() or not isinstance(reason, str) or not reason.strip()
            for key, reason in self.considered.items()
        ):
            raise ValueError("Considered areas must map names to reasons.")
        considered = dict(self.considered)
        if set(EDITABLE_AREAS) - considered.keys():
            raise ValueError("An improvement decision must consider each area in the work order.")
        targets = _strings(self.targets, "Improvement targets")
        if not targets or set(targets) - considered.keys():
            raise ValueError("Choose at least one of the considered change targets.")
        object.__setattr__(self, "considered", considered)
        object.__setattr__(self, "targets", targets)
        object.__setattr__(self, "regression_run_ids", _strings(self.regression_run_ids, "Regression run IDs"))


@dataclass(frozen=True, slots=True)
class Proposal:
    """Propose replacements for either or both strategies of a specific parent."""

    parent_id: str
    rationale: str
    task_strategy: StrategyRef | None = None
    improvement_strategy: StrategyRef | None = None
    expected_effects: tuple[ExpectedEffect, ...] = ()
    decision: ImprovementDecision | None = None

    def __post_init__(self) -> None:
        if not self.parent_id.strip() or not self.rationale.strip():
            raise ValueError("A proposal requires a parent ID and a rationale.")
        if self.task_strategy is None and self.improvement_strategy is None:
            raise ValueError("A proposal must specify at least one replacement.")
        object.__setattr__(self, "expected_effects", _freeze_effects(self.expected_effects))
        if self.decision is not None and not isinstance(self.decision, ImprovementDecision):
            raise ValueError("Expected an ImprovementDecision.")


@dataclass(frozen=True, slots=True)
class PatchProposal:
    """A unified diff against a specific parent's editable strategy and tool files."""

    parent_id: str
    rationale: str
    patch: str
    expected_effects: tuple[ExpectedEffect, ...] = ()
    decision: ImprovementDecision | None = None

    def __post_init__(self) -> None:
        if not self.parent_id.strip() or not self.rationale.strip():
            raise ValueError("A proposal requires a parent ID and a rationale.")
        if not self.patch.strip() or "\0" in self.patch:
            raise ValueError("A patch proposal requires a non-empty text diff.")
        object.__setattr__(self, "expected_effects", _freeze_effects(self.expected_effects))
        if self.decision is not None and not isinstance(self.decision, ImprovementDecision):
            raise ValueError("Expected an ImprovementDecision.")

    def check_parent(self, parent: AgentVersion) -> None:
        if self.parent_id != parent.version_id:
            raise ValueError("The proposal targets a different parent version.")


StrategyProposal: TypeAlias = Proposal | PatchProposal


@dataclass(frozen=True, slots=True)
class CaseFeedback:
    case_id: str
    score: float
    diagnostic: str = ""


@dataclass(frozen=True, slots=True)
class ParentStrategySources:
    task: str
    improvement: str
    tools: dict[str, str] | None = None
    tool_manifest: str | None = None


class HistoryQueryError(RuntimeError):
    """The host could not answer a history request."""


class ModelContextBudgetError(HistoryQueryError):
    """The model input leaves insufficient room for the requested completion."""


class ImproverStalledNoNewEvidence(RuntimeError):
    """End an improvement attempt whose repeated reads yield no new evidence."""


MODEL_CONTEXT_BUDGET_ERROR = "model_context_budget_error"
TASK_MODEL_RESPONSE_BYTES = 4 * 1024 * 1024
IMPROVER_STALLED_NO_NEW_EVIDENCE = "stalled_no_new_evidence"
FATAL_IMPROVER_ERROR = "fatal_improver_error"


class HistoryReader(Protocol):
    def get_task_run(self, run_id: str) -> dict[str, JsonValue] | None: ...

    def read_task_run(
        self, run_id: str, *, field: str, offset: int = 0, limit: int = 128 * 1024,
        event_id: int | None = None,
    ) -> dict[str, JsonValue] | None: ...

    def list_attempts(
        self,
        *,
        parent_version_id: str | None = None,
        status: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, JsonValue]]: ...

    def get_attempt(self, attempt_id: str) -> dict[str, JsonValue] | None: ...

    def list_experiences(
        self,
        *,
        parent_version_id: str | None = None,
        scope: str | None = None,
        kind: str | None = None,
        limit: int = 5,
        offset: int = 0,
    ) -> list[dict[str, JsonValue]]: ...

    def get_experience(
        self, attempt_id: str, execution_id: str, effect_id: str,
    ) -> dict[str, JsonValue] | None: ...

    def read_experience_evidence(
        self,
        attempt_id: str,
        execution_id: str,
        effect_id: str,
        *,
        offset: int = 0,
        limit: int = 128 * 1024,
    ) -> dict[str, JsonValue] | None: ...

    def read_attempt_text(
        self,
        attempt_id: str,
        *,
        field: str = "patch",
        offset: int = 0,
        limit: int = 128 * 1024,
    ) -> dict[str, JsonValue] | None: ...

    def read_attempt_evidence(
        self, attempt_id: str, *, field: str, offset: int = 0, limit: int = 128 * 1024,
    ) -> dict[str, JsonValue] | None: ...


class EnvironmentReader(Protocol):
    def list_files(self, *, offset: int = 0, limit: int = 100) -> dict[str, JsonValue]: ...

    def read_file(
        self, path: str, *, offset: int = 0, limit: int = 48 * 1024,
    ) -> dict[str, JsonValue]: ...


def _strings(values: tuple[str, ...], label: str) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple)) or any(
        not isinstance(value, str) or not value.strip() for value in values
    ):
        raise ValueError(f"{label} must be a list of nonempty strings.")
    return tuple(values)


@dataclass(frozen=True, slots=True)
class TaskRequest:
    """Caller-supplied task contract and case input."""

    task_id: str
    goal: str
    task_input: JsonValue
    rules: tuple[str, ...] = ()
    output_format: str = ""

    def __post_init__(self) -> None:
        if any(not isinstance(text, str) or not text.strip() for text in (self.task_id, self.goal)):
            raise ValueError("A task requires a task ID and a goal.")
        if not isinstance(self.output_format, str):
            raise ValueError("The output format must be a string.")
        object.__setattr__(self, "rules", _strings(self.rules, "Task rules"))
        object.__setattr__(self, "task_input", json.loads(json.dumps(self.task_input, allow_nan=False)))

    @property
    def contract_key(self) -> str:
        return self._key([self.task_id, self.goal, self.rules, self.output_format])

    @property
    def case_key(self) -> str:
        return self._key([self.contract_key, self.task_input])

    @staticmethod
    def _key(value: object) -> str:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


class TaskHistoryReader(Protocol):
    def get_task_run(self, run_id: str) -> dict[str, JsonValue] | None: ...

    def read_task_run(
        self, run_id: str, *, field: str, offset: int = 0, limit: int = 128 * 1024,
        event_id: int | None = None,
    ) -> dict[str, JsonValue] | None: ...


@dataclass(frozen=True, slots=True)
class TaskWorkOrder:
    task: TaskRequest
    progress: dict[str, JsonValue]
    materials: tuple[dict[str, JsonValue], ...]
    tools: tuple[dict[str, JsonValue], ...]
    history: TaskHistoryReader | None = None
    experiment_id: str | None = None
    limits: dict[str, JsonValue] | None = None


@dataclass(frozen=True, slots=True)
class ImprovementWorkOrder:
    task: TaskRequest
    feedback: dict[str, JsonValue]
    progress: dict[str, JsonValue]
    materials: tuple[dict[str, JsonValue], ...]
    previous_improvements: tuple[dict[str, JsonValue], ...]
    regression_cases: tuple[dict[str, JsonValue], ...]
    tools: tuple[dict[str, JsonValue], ...]
    editable_areas: tuple[str, ...] = EDITABLE_AREAS
    experiment_id: str | None = None
    limits: dict[str, JsonValue] | None = None


@dataclass(frozen=True, slots=True)
class ImprovementContext:
    parent: AgentVersion
    development_feedback: tuple[CaseFeedback, ...] = ()
    sources: ParentStrategySources | None = None
    history: HistoryReader | None = None
    environment: EnvironmentReader | None = None
    work_order: ImprovementWorkOrder | None = None


class TaskStrategy(Protocol):
    def solve(self, task_input: JsonValue, /) -> JsonValue: ...


class ImprovementStrategy(Protocol):
    def propose(self, context: ImprovementContext, /) -> StrategyProposal | None: ...


class StrategyRuntime:
    """Resolve strategy revisions from an in-process catalog supplied by the host."""

    def __init__(
        self,
        task_strategies: Mapping[StrategyRef, TaskStrategy],
        improvement_strategies: Mapping[StrategyRef, ImprovementStrategy],
    ) -> None:
        self._task_strategies = dict(task_strategies)
        self._improvement_strategies = dict(improvement_strategies)

    def _validate(self, version: AgentVersion) -> None:
        if version.task_strategy not in self._task_strategies:
            raise ValueError(f"Unknown task strategy: {version.task_strategy!r}")
        if version.improvement_strategy not in self._improvement_strategies:
            raise ValueError(
                f"Unknown improvement strategy: {version.improvement_strategy!r}"
            )

    def solve(self, version: AgentVersion, task_input: JsonValue) -> JsonValue:
        self._validate(version)
        return self._task_strategies[version.task_strategy].solve(task_input)

    def propose(self, context: ImprovementContext) -> StrategyProposal | None:
        self._validate(context.parent)
        strategy = self._improvement_strategies[context.parent.improvement_strategy]
        return strategy.propose(context)

    def create_child(self, parent: AgentVersion, proposal: Proposal) -> AgentVersion:
        self._validate(parent)
        child = parent.derive(proposal)
        self._validate(child)
        return child
