"""Structured observations and independently assessed improvement effects."""

from dataclasses import asdict, dataclass
from enum import Enum

from .core import ExpectedEffect, JsonValue


class EffectVerdict(str, Enum):
    MET = "met"
    NOT_MET = "not_met"
    INCONCLUSIVE = "inconclusive"


class EvaluationStatus(str, Enum):
    OBSERVED = "observed"
    ASSESSOR_FAILED = "assessor_failed"
    COMPLETED = "completed"


class TaskFailureKind(str, Enum):
    WORKER_DEADLINE_EXCEEDED = "worker_deadline_exceeded"
    EXECUTION_ERROR = "execution_error"


@dataclass(frozen=True, slots=True)
class EvaluationRun:
    execution_id: str
    child_version_id: str
    recorded_at: str
    status: EvaluationStatus
    finished_at: str | None
    error_type: str | None
    error_message: str | None
    source_execution_id: str | None = None
    assessor_id: str | None = None


@dataclass(frozen=True, slots=True)
class TaskObservation:
    version_id: str
    duration_ms: int
    output: JsonValue = None
    error: str | None = None
    operation: str = "solve"
    history_queries: int | None = None
    patch_status: str | None = None
    trace: tuple[dict[str, JsonValue], ...] = ()
    failure_kind: TaskFailureKind | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "trace", tuple(self.trace))
        if self.failure_kind is not None:
            object.__setattr__(self, "failure_kind", TaskFailureKind(self.failure_kind))

    def to_dict(self) -> dict[str, JsonValue]:
        result = asdict(self)
        if self.failure_kind is None:
            result.pop("failure_kind")
        return result


@dataclass(frozen=True, slots=True)
class TaskAssessment:
    """A trusted verdict on one task execution."""

    verdict: EffectVerdict
    observation: str
    expected: JsonValue = None
    evidence: JsonValue = None

    def __post_init__(self) -> None:
        if not isinstance(self.verdict, EffectVerdict):
            raise ValueError("A task assessment requires an EffectVerdict.")
        if not isinstance(self.observation, str) or not self.observation.strip():
            raise ValueError("A task assessment requires an observation.")


@dataclass(frozen=True, slots=True)
class EffectAssessment:
    effect_id: str
    verdict: EffectVerdict
    observation: str
    evidence: dict[str, JsonValue]

    def __post_init__(self) -> None:
        if not isinstance(self.effect_id, str) or not self.effect_id.strip():
            raise ValueError("An assessment requires an expected effect ID.")
        if not isinstance(self.verdict, EffectVerdict):
            raise ValueError("An assessment requires an EffectVerdict.")
        if not isinstance(self.observation, str) or not self.observation.strip():
            raise ValueError("An assessment requires an observation.")
        if not isinstance(self.evidence, dict) or not self.evidence:
            raise ValueError("An assessment requires supporting evidence.")


@dataclass(frozen=True, slots=True)
class RecordedEffect:
    attempt_id: str
    execution_id: str
    parent_version_id: str
    child_version_id: str
    recorded_at: str
    expected_effect: ExpectedEffect
    assessment: EffectAssessment
    source_execution_id: str | None = None

    @property
    def experience_kind(self) -> str | None:
        if self.assessment.verdict == EffectVerdict.INCONCLUSIVE:
            return None
        return "success" if self.assessment.verdict == EffectVerdict.MET else "failure"
