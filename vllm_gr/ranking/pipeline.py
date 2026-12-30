# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Admission and atomic delivery for one fixed batch at a time."""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from copy import deepcopy
from numbers import Real
from typing import Any

from vllm_gr.ranking.contracts import (
    RankingBatch,
    RankingBatchResult,
    RankingBudget,
    RankingBudgetError,
    RankingBusyError,
    RankingExecutionError,
    RankingExecutor,
    RankingInputAdapter,
    RankingOutput,
    RankingParams,
    RankingRequest,
    RankingStatus,
    RankingValidationError,
)
from vllm_gr.ranking.executor import RankingSession


def _batch_size(requests: Sequence[RankingRequest]) -> int:
    if isinstance(requests, (str, bytes, bytearray)) or not isinstance(requests, Sequence):
        raise RankingValidationError("requests must be a non-string sequence of RankingRequest")
    try:
        return len(requests)
    except Exception as error:
        raise RankingValidationError("cannot determine ranking batch size") from error


def _snapshot_requests(requests: Sequence[RankingRequest]) -> tuple[RankingRequest, ...]:
    try:
        source = tuple(requests)
    except Exception as error:
        raise RankingValidationError("cannot read ranking requests") from error
    # Share the copy memo to preserve aliases across rows in the private snapshot.
    memo: dict[int, Any] = {}
    rows = []
    for index, request in enumerate(source):
        if not isinstance(request, RankingRequest):
            raise RankingValidationError(f"row {index} is not a RankingRequest")
        try:
            snapshot = deepcopy(request, memo)
        except Exception as error:
            raise RankingValidationError(
                f"row {index} ({request.request_id!r}): cannot snapshot ranking request"
            ) from error
        if not isinstance(snapshot, RankingRequest):
            raise RankingValidationError(f"row {index} snapshot is not a RankingRequest")
        rows.append(snapshot)
    return tuple(rows)


def _validate_result(batch: RankingBatch, result: RankingBatchResult) -> None:
    """Validate against the submitted snapshot before constructing even one output."""
    if not isinstance(result, RankingBatchResult):
        raise RankingExecutionError("missing ranking batch result")
    if result.request_ids != batch.request_ids:
        raise RankingExecutionError("ranking result request order does not match the batch")
    if result.candidate_ids != batch.candidate_ids:
        raise RankingExecutionError("ranking result candidate ids do not match the batch")
    if result.offsets != batch.offsets:
        raise RankingExecutionError("ranking result offsets do not match the batch")
    if not isinstance(result.scores, tuple) or len(result.scores) != batch.num_candidates:
        raise RankingExecutionError("ranking score count does not match the batch")
    if not isinstance(result.cancelled_rows, frozenset) or any(
        type(row) is not int or not 0 <= row < batch.num_requests for row in result.cancelled_rows
    ):
        raise RankingExecutionError("ranking result contains an invalid cancelled row")
    for row, key in enumerate(batch.request_ids):
        if row in result.cancelled_rows:
            continue
        start, end = batch.offsets[row : row + 2]
        for score in result.scores[start:end]:
            if not isinstance(score, Real) or isinstance(score, bool) or not math.isfinite(score):
                raise RankingExecutionError(f"missing or non-finite score for request {key!r}")


class RankingPipeline:
    """One slot, owned by submit, an outstanding handle, or its sole waiter."""

    def __init__(
        self,
        adapter: RankingInputAdapter,
        executor: RankingExecutor,
        *,
        budget: RankingBudget | None = None,
        available_bytes: int | None = None,
    ) -> None:
        self._adapter = adapter
        self._executor = executor
        self._budget = budget or RankingBudget()
        self._available_bytes = available_bytes
        self._condition = threading.Condition()
        self._closed = False
        self._busy = False
        self._active: tuple[Any, RankingBatch] | None = None

    @property
    def busy(self) -> bool:
        with self._condition:
            return self._busy

    def shutdown(self) -> None:
        """Stop admission. A submitter or waiter must finish before worker teardown."""
        with self._condition:
            self._closed = True
            self._condition.wait_for(lambda: not self._busy or self._active is not None)
            active, self._active = self._active, None
        if active is not None:
            self._release(active[0])

    def _release(self, session: Any) -> None:
        try:
            if session is not None:
                session.close()
        finally:
            with self._condition:
                self._busy = False
                self._condition.notify_all()

    def _discard(self, session: RankingSession) -> None:
        # Only an unclaimed handle can be discarded directly. A waiter or
        # shutdown that has already claimed it owns the slot until cleanup.
        with self._condition:
            if self._active is not None and session is self._active[0]:
                self._active = None
                self._busy = False
                self._condition.notify_all()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Ranking pipeline is shut down")

    def prepare_request(self, requests: Sequence[RankingRequest]) -> RankingBatch:
        """Take a private snapshot, including mutable features from third-party adapters."""
        size = _batch_size(requests)
        if size == 0:
            raise RankingValidationError("cannot submit an empty ranking batch")
        limit = self._budget.max_batch_size
        if limit is not None and size > limit:
            raise RankingBudgetError(
                f"ranking batch_size={size} exceeds the configured limit {limit}"
            )
        rows = _snapshot_requests(requests)
        ids: dict[str, int] = {}
        candidate_ids: list[int] = []
        offsets = [0]
        for index, request in enumerate(rows):
            key = request.request_id
            if key in ids:
                raise RankingValidationError(
                    f"row {index} duplicates request_id {key!r} at row {ids[key]}"
                )
            ids[key] = index
            if not request.candidate_ids:
                raise RankingValidationError(f"row {index} ({key!r}) has no candidate ids")
            try:
                self._adapter.validate(request)
            except ValueError as error:
                raise RankingValidationError(f"row {index} ({key!r}): {error}") from error
            candidate_ids.extend(request.candidate_ids)
            offsets.append(len(candidate_ids))

        prepared = self._adapter.prepare(rows)
        resources = prepared.resources
        if resources.batch_size != len(rows) or resources.total_candidates != len(candidate_ids):
            raise RankingValidationError(
                "ranking adapter resources do not match the request snapshot"
            )
        self._budget.check(resources)
        required = resources.feature_bytes + resources.workspace_bytes
        if self._available_bytes is not None and required > self._available_bytes:
            raise RankingBudgetError(
                f"ranking working_bytes={required} exceeds available device bytes {self._available_bytes}"
            )
        return RankingBatch(
            request_ids=tuple(ids),
            candidate_ids=tuple(candidate_ids),
            offsets=tuple(offsets),
            inputs=prepared.inputs,
            resources=resources,
        )

    def submit(
        self, requests: Sequence[RankingRequest], params: RankingParams | None = None
    ) -> Any:
        """Reserve the slot before preparing inputs. Never queue or split a batch."""
        if params is not None and not isinstance(params, RankingParams):
            raise TypeError("params must be RankingParams or None")
        with self._condition:
            self._ensure_open()
            if self._busy:
                raise RankingBusyError("a ranking batch is already in flight, retry later")
            self._busy = True
        session = None
        try:
            batch = self.prepare_request(requests)
            with self._condition:
                self._ensure_open()
            session = self._executor.submit_once(batch)
            if session is None:
                raise RankingExecutionError("ranking executor returned no session")
            with self._condition:
                self._ensure_open()
                if isinstance(session, RankingSession):
                    session._on_close = self._discard
                self._active = (session, batch)
                self._condition.notify_all()
                return session
        except BaseException:
            # Until publication, rollback after a successful submit belongs here.
            self._release(session)
            raise

    def build_output(self, batch: RankingBatch, result: RankingBatchResult) -> list[RankingOutput]:
        """Slice a fully validated result. Cancellations never shift later rows."""
        outputs = []
        for row, key in enumerate(batch.request_ids):
            start, end = batch.offsets[row : row + 2]
            cancelled = row in result.cancelled_rows
            outputs.append(
                RankingOutput(
                    request_id=key,
                    candidate_ids=batch.candidate_ids[start:end],
                    scores=None if cancelled else result.scores[start:end],
                    status=RankingStatus.CANCELLED if cancelled else RankingStatus.OK,
                )
            )
        return outputs

    def wait(self, session: Any) -> list[RankingOutput]:
        with self._condition:
            self._ensure_open()
            if self._active is None or session is not self._active[0]:
                raise RankingExecutionError("not the active ranking session")
            _, batch = self._active
            self._active = None
        try:
            result = self._executor.wait_final(session)
            _validate_result(batch, result)
            return self.build_output(batch, result)
        finally:
            self._release(session)

    def run(
        self,
        requests: Sequence[RankingRequest],
        params: RankingParams | None = None,
    ) -> list[RankingOutput]:
        if _batch_size(requests) == 0:
            with self._condition:
                self._ensure_open()
            if params is not None and not isinstance(params, RankingParams):
                raise TypeError("params must be RankingParams or None")
            return []
        return self.wait(self.submit(requests, params))
