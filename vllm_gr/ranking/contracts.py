# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Platform-neutral contracts for the independent dense-ranking pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields
from enum import Enum
from typing import Any, Protocol


class RankingError(Exception):
    """Base error for a ranking call."""


class RankingValidationError(RankingError, ValueError):
    """The caller supplied a request that cannot enter a ranking batch."""


class RankingBudgetError(RankingValidationError):
    """The validated batch exceeds the instance budget."""


class RankingBusyError(RankingError):
    """The single in-flight slot is occupied; the caller may retry."""


class RankingExecutionError(RankingError):
    """A submitted batch failed; no partial result is published."""


class RankingStatus(str, Enum):
    OK = "ok"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class RankingRequest:
    """One caller-owned ranking request in a fixed batch."""

    request_id: str
    features: Any
    candidate_ids: Sequence[int]

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise RankingValidationError("request_id must be a non-empty string")
        candidates = self.candidate_ids
        if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
            raise RankingValidationError("candidate_ids must be a sequence of integers")
        object.__setattr__(self, "candidate_ids", tuple(candidates))


@dataclass(frozen=True, slots=True)
class RankingParams:
    """Per-call options. The first version intentionally has no knobs."""


@dataclass(frozen=True, slots=True)
class RankingResources:
    """Resource shape reported by a model adapter before submission."""

    batch_size: int
    total_candidates: int
    total_tokens: int
    max_request_tokens: int
    feature_bytes: int = 0
    workspace_bytes: int = 0

    @property
    def padded_tokens(self) -> int:
        return self.batch_size * self.max_request_tokens

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or value < 0:
                raise RankingValidationError(f"invalid resource {field.name}={value!r}")
        if not self.max_request_tokens <= self.total_tokens <= self.padded_tokens:
            raise RankingValidationError("inconsistent total_tokens and max_request_tokens")


@dataclass(frozen=True, slots=True)
class RankingBudget:
    """Optional hard limits for one independent ranking instance."""

    max_batch_size: int | None = None
    max_total_candidates: int | None = None
    max_total_tokens: int | None = None
    max_request_tokens: int | None = None
    max_padded_tokens: int | None = None
    max_feature_bytes: int | None = None
    max_workspace_bytes: int | None = None

    def __post_init__(self) -> None:
        for field in fields(self):
            limit = getattr(self, field.name)
            if limit is not None and (type(limit) is not int or limit < 0):
                raise RankingBudgetError(f"{field.name} must be a nonnegative integer or None")

    def check(self, resources: RankingResources) -> None:
        """Reject an over-budget batch; never split it transparently."""
        checks = (
            ("batch_size", resources.batch_size, self.max_batch_size),
            ("total_candidates", resources.total_candidates, self.max_total_candidates),
            ("total_tokens", resources.total_tokens, self.max_total_tokens),
            ("max_request_tokens", resources.max_request_tokens, self.max_request_tokens),
            ("padded_tokens", resources.padded_tokens, self.max_padded_tokens),
            ("feature_bytes", resources.feature_bytes, self.max_feature_bytes),
            ("workspace_bytes", resources.workspace_bytes, self.max_workspace_bytes),
        )
        for name, value, limit in checks:
            if limit is not None and value > limit:
                raise RankingBudgetError(
                    f"ranking {name}={value} exceeds the configured limit {limit}"
                )


@dataclass(frozen=True, slots=True)
class RankingPrepared:
    """Model-specific inputs and resource accounting returned by an adapter."""

    inputs: Any
    resources: RankingResources


@dataclass(frozen=True, slots=True)
class RankingBatch:
    """One immutable fixed batch: request order, candidate offsets and inputs."""

    request_ids: tuple[str, ...]
    candidate_ids: tuple[int, ...]
    offsets: tuple[int, ...]
    inputs: Any
    resources: RankingResources

    @property
    def candidate_offsets(self) -> tuple[int, ...]:
        return self.offsets

    @property
    def num_requests(self) -> int:
        return len(self.request_ids)

    @property
    def num_candidates(self) -> int:
        return len(self.candidate_ids)


@dataclass(frozen=True, slots=True)
class RankingBatchResult:
    """Scores in the batch candidate order, optionally with cancelled rows."""

    request_ids: tuple[str, ...]
    candidate_ids: tuple[int, ...]
    offsets: tuple[int, ...]
    scores: tuple[float, ...]
    cancelled_rows: frozenset[int] = frozenset()


@dataclass(frozen=True, slots=True)
class RankingOutput:
    """Public per-request result. Cancelled rows keep order and carry no scores."""

    request_id: str
    candidate_ids: tuple[int, ...]
    scores: tuple[float, ...] | None
    status: RankingStatus = RankingStatus.OK


class RankingInputAdapter(Protocol):
    """Model-specific validation and prepared-input construction."""

    def validate(self, request: RankingRequest) -> None: ...

    def prepare(self, requests: Sequence[RankingRequest]) -> RankingPrepared: ...


class RankingExecutor(Protocol):
    """Runs one immutable batch and returns its complete score vector."""

    def submit_once(self, batch: RankingBatch) -> Any: ...

    def wait_final(self, session: Any) -> RankingBatchResult: ...
