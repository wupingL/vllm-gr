# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Synchronous executor and handle for a fixed ranking batch."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from dataclasses import replace
from numbers import Real
from typing import Any

import torch

from vllm_gr.ranking.contracts import (
    RankingBatch,
    RankingBatchResult,
    RankingExecutionError,
)
from vllm_gr.ranking.worker import RankingWorker


class RankingSession:
    """A single consumer may claim a result after cancelling zero or more rows."""

    def __init__(self, batch: RankingBatch) -> None:
        self._batch = batch
        self._cancelled: set[int] = set()
        self._closed = False
        self._result: RankingBatchResult | None = None
        self._on_close: Callable[[RankingSession], None] | None = None
        self._lock = threading.Lock()

    @property
    def batch(self) -> RankingBatch:
        return self._batch

    def cancel(self, row: int) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("ranking session is closed")
            if self._result is None:
                raise RuntimeError("ranking result is already claimed")
            if type(row) is not int or not 0 <= row < self.batch.num_requests:
                raise IndexError(f"row {row!r} is outside the ranking batch")
            self._cancelled.add(row)

    def claim_result(self) -> RankingBatchResult:
        with self._lock:
            if self._closed or self._result is None:
                raise RankingExecutionError("ranking session is closed or already claimed")
            result, self._result = self._result, None
            if self._cancelled:
                return replace(result, cancelled_rows=frozenset(self._cancelled))
            return result

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def close(self) -> None:
        """Discard an unclaimed result and give its slot back to the pipeline."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._result = None
            callback, self._on_close = self._on_close, None
        if callback is not None:
            callback(self)


def _coerce_scores(scores: Any, expected: int) -> tuple[float, ...]:
    if torch.is_tensor(scores):
        if scores.ndim == 2 and scores.shape[1] == 1:
            scores = scores[:, 0]
        if scores.ndim != 1 or not scores.is_floating_point():
            raise RankingExecutionError("expected a floating-point score vector or column")
        scores = scores.detach().cpu().tolist()
    if not isinstance(scores, (tuple, list)) or len(scores) != expected:
        raise RankingExecutionError(f"expected exactly {expected} candidate scores")
    for value in scores:
        if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value):
            raise RankingExecutionError("ranking worker returned a missing or non-finite score")
    return tuple(float(value) for value in scores)


class LocalRankingExecutor:
    """Execute and finish the blocking host copy before handing out a session."""

    def __init__(self, worker: RankingWorker) -> None:
        self._worker = worker

    def submit_once(self, batch: RankingBatch) -> RankingSession:
        session = RankingSession(batch)
        try:
            scores = self._worker.execute_ranking(batch)
            session._result = RankingBatchResult(
                request_ids=batch.request_ids,
                candidate_ids=batch.candidate_ids,
                offsets=batch.offsets,
                scores=_coerce_scores(scores, batch.num_candidates),
            )
            return session
        except BaseException as error:
            session.close()
            if isinstance(error, RankingExecutionError) or not isinstance(error, Exception):
                raise
            raise RankingExecutionError(f"ranking execution failed: {error}") from error

    def wait_final(self, session: RankingSession) -> RankingBatchResult:
        return session.claim_result()
