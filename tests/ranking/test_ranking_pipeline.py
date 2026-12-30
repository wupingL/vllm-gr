# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Admission, result integrity and ownership of a fixed ranking batch."""

from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from threading import Event
from typing import Any, NamedTuple
from unittest.mock import Mock

import pytest
import torch

from vllm_gr.entrypoints.ranking import Ranker, RankingParams, RankingRequest
from vllm_gr.ranking.contracts import (
    RankingBudget,
    RankingBudgetError,
    RankingBusyError,
    RankingExecutionError,
    RankingPrepared,
    RankingResources,
    RankingStatus,
    RankingValidationError,
)
from vllm_gr.ranking.executor import LocalRankingExecutor, RankingSession
from vllm_gr.ranking.pipeline import RankingPipeline
from vllm_gr.ranking.worker import TorchRankingWorker

pytestmark = pytest.mark.cpu_test


class Adapter:
    def validate(self, request: RankingRequest) -> None:
        if request.features is None:
            raise ValueError("missing features")

    def prepare(self, requests: Sequence[RankingRequest]) -> RankingPrepared:
        sizes = [len(request.candidate_ids) for request in requests]
        return RankingPrepared(
            inputs=tuple(request.features for request in requests),
            resources=RankingResources(
                batch_size=len(sizes),
                total_candidates=sum(sizes),
                total_tokens=sum(sizes),
                max_request_tokens=max(sizes),
                feature_bytes=4 * sum(sizes),
                workspace_bytes=8 * max(sizes),
            ),
        )


def _rows() -> list[RankingRequest]:
    return [RankingRequest("A", "a", [42, 17, 42]), RankingRequest("B", "b", [8])]


def _worker() -> Mock:
    worker = Mock(spec=["execute_ranking", "close"])
    worker.execute_ranking.side_effect = lambda batch: tuple(
        float(i) for i in range(batch.num_candidates)
    )
    return worker


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("field", "value"),
    [
        ("batch_size", 2),
        ("total_candidates", 4),
        ("total_tokens", 4),
        ("max_request_tokens", 3),
        ("padded_tokens", 6),
        ("feature_bytes", 16),
        ("workspace_bytes", 24),
    ],
)
def test_exact_limit_and_one_unit_over(field: str, value: int) -> None:
    key = field if field == "max_request_tokens" else f"max_{field}"
    worker = _worker()
    for limit in [value - 1, value]:
        pipeline = RankingPipeline(
            Adapter(), LocalRankingExecutor(worker), budget=RankingBudget(**{key: limit})
        )
        if limit < value:
            with pytest.raises(RankingBudgetError, match=rf"{field}={value}.*{limit}"):
                pipeline.run(_rows())
            worker.execute_ranking.assert_not_called()
            assert not pipeline.busy
            assert pipeline.run(_rows()[1:])[0].scores == (0.0,)
            worker.execute_ranking.reset_mock()
        else:
            assert pipeline.run(_rows())[1].scores == (3.0,)
            worker.execute_ranking.assert_called_once()


@pytest.mark.l1  # type: ignore[misc]
def test_total_workspace_and_features_must_fit_available_memory() -> None:
    worker = _worker()
    executor = Mock(wraps=LocalRankingExecutor(worker))
    # 16 bytes of features and 24 bytes of scratch would each fit on their own.
    pipeline = RankingPipeline(Adapter(), executor, available_bytes=39)
    with pytest.raises(RankingBudgetError, match="working_bytes=40.*39"):
        pipeline.run(_rows())
    executor.submit_once.assert_not_called()
    worker.execute_ranking.assert_not_called()
    assert pipeline.run(_rows()[1:])[0].scores == (0.0,)
    exact = RankingPipeline(Adapter(), executor, available_bytes=40)
    assert exact.run(_rows())[1].scores == (3.0,)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.parametrize("device", [None, "meta"])  # type: ignore[misc]
def test_worker_places_nested_tensors_without_mutating_snapshot(device: str | None) -> None:
    class Entry(NamedTuple):
        label: str
        ids: torch.Tensor

    @dataclass(frozen=True, slots=True)
    class Payload:
        entries: defaultdict[str, list[Entry]]
        mask: torch.Tensor = field(
            init=False, default_factory=lambda: torch.ones(3, dtype=torch.bool)
        )

    payload = Payload(defaultdict(list, {"items": [Entry("history", torch.arange(3))]}))
    forward = Mock(return_value=torch.tensor([0.5]))
    worker = TorchRankingWorker(forward, device=device)
    with Ranker(adapter=Adapter(), worker=worker) as ranker:
        session = ranker.submit([RankingRequest("A", payload, [42])])
        (snapshot,) = session.batch.inputs
        (moved,) = forward.call_args.args[0]
        assert isinstance(moved, Payload)
        assert moved.entries.default_factory is list
        (entry,) = moved.entries["items"]
        assert isinstance(entry, Entry) and entry.label == "history"
        assert entry.ids.device.type == moved.mask.device.type == (device or "cpu")
        assert entry.ids.dtype == torch.int64 and moved.mask.dtype == torch.bool
        if device is None:
            assert moved is snapshot
        for original in (payload, snapshot):
            assert original.mask.device.type == "cpu"
            assert original.entries["items"][0].ids.device.type == "cpu"
        assert ranker.wait(session)[0].scores == (0.5,)


@pytest.mark.l2  # type: ignore[misc]
def test_worker_host_copy_failure_discards_batch_and_allows_retry() -> None:
    # A meta tensor has a valid output shape but no storage to copy to the host.
    forward = Mock(side_effect=[torch.empty(4, device="meta"), torch.arange(4.0)])
    with Ranker(adapter=Adapter(), worker=TorchRankingWorker(forward)) as ranker:
        with pytest.raises(RankingExecutionError, match="meta tensor"):
            ranker.rank(_rows())
        assert not ranker.busy
        assert ranker.rank(_rows())[1].scores == (3.0,)
    assert forward.call_count == 2


@pytest.mark.l1  # type: ignore[misc]
def test_rejected_rows_never_submit_and_slot_can_be_reused() -> None:
    a, b = _rows()
    executor = Mock(wraps=LocalRankingExecutor(_worker()))
    pipeline = RankingPipeline(Adapter(), executor)
    assert pipeline.run([]) == []
    with pytest.raises(TypeError, match="RankingParams"):
        pipeline.run([a], params={"temperature": 0})
    for bad, message in [
        (None, "row 1"),
        (a, "duplicate.*A"),
        (replace(b, features=None), "row 1.*B.*missing features"),
        (replace(b, candidate_ids=[]), "row 1.*B.*candidate"),
    ]:
        with pytest.raises(RankingValidationError, match=message):
            pipeline.run([a, bad])
        assert not pipeline.busy
    executor.submit_once.assert_not_called()
    assert pipeline.run([a, b], RankingParams())[0].scores == (0.0, 1.0, 2.0)
    executor.submit_once.assert_called_once()
    executor.wait_final.assert_called_once()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("counter", ["batch_size", "total_candidates"])  # type: ignore[misc]
def test_inconsistent_adapter_accounting_never_reaches_executor(counter: str) -> None:
    adapter = Mock(wraps=Adapter())
    prepared = adapter.prepare(_rows())
    adapter.prepare = Mock(
        return_value=replace(prepared, resources=replace(prepared.resources, **{counter: 3}))
    )
    executor = Mock()
    pipeline = RankingPipeline(adapter, executor)
    with pytest.raises(RankingValidationError):
        pipeline.run(_rows())
    executor.submit_once.assert_not_called()
    assert not pipeline.busy


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "changes",
    [
        {"request_ids": ("A",)},
        {"request_ids": ("B", "A")},
        {"candidate_ids": (42, 42, 17, 8)},
        {"offsets": (0, 2, 4)},
        {"offsets": (0, 4, 3)},
        {"scores": ()},
        {"scores": (1.0, 2.0, 3.0)},
        {"scores": (1.0, 2.0, 3.0, None)},
        {"scores": (1.0, 2.0, 3.0, float("nan"))},
        {"scores": (1.0, 2.0, 3.0, float("inf"))},
        {"cancelled_rows": frozenset({2})},
    ],
)
def test_all_live_rows_are_checked_before_build_output(
    monkeypatch: pytest.MonkeyPatch, changes: dict[str, Any]
) -> None:
    executor = LocalRankingExecutor(_worker())
    pipeline = RankingPipeline(Adapter(), executor)
    build = Mock(wraps=pipeline.build_output)
    monkeypatch.setattr(pipeline, "build_output", build)
    wait = executor.wait_final
    session = pipeline.submit(_rows())
    with monkeypatch.context() as patch:
        patch.setattr(executor, "wait_final", lambda handle: replace(wait(handle), **changes))
        with pytest.raises(RankingExecutionError):
            pipeline.wait(session)
    build.assert_not_called()
    assert session.closed and not pipeline.busy
    assert pipeline.run(_rows())[1].scores == (3.0,)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "failure",
    [
        RuntimeError("copy interrupted"),
        None,
        (1.0, 2.0, 3.0, None),
        torch.zeros((2, 2)),
        torch.zeros((1, 4)),
        torch.zeros(3),
        torch.tensor([1.0, 2.0, 3.0, float("-inf")]),
    ],
)
def test_accepted_failure_before_handle_rolls_back_once(
    monkeypatch: pytest.MonkeyPatch, failure: object
) -> None:
    worker = _worker()
    worker.execute_ranking.side_effect = [failure, torch.arange(4.0).view(4, 1)]
    executor = Mock(wraps=LocalRankingExecutor(worker))
    pipeline = RankingPipeline(Adapter(), executor)
    closed: list[RankingSession] = []
    close = RankingSession.close

    def record_close(session: RankingSession) -> None:
        closed.append(session)
        close(session)

    monkeypatch.setattr(RankingSession, "close", record_close)
    with pytest.raises(RankingExecutionError):
        pipeline.run(_rows())
    executor.wait_final.assert_not_called()
    assert not pipeline.busy
    assert len(closed) == 1 and closed[0].closed
    assert pipeline.run(_rows())[1].scores == (3.0,)
    assert len(closed) == 2 and closed[1].closed
    executor.wait_final.assert_called_once_with(closed[1])


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.parametrize("cancelled", [(0,), (1,), (0, 1)])  # type: ignore[misc]
def test_cancel_never_compacts_or_skips_wait(cancelled: tuple[int, ...]) -> None:
    worker = _worker()
    executor = Mock(wraps=LocalRankingExecutor(worker))
    pipeline = RankingPipeline(Adapter(), executor)
    session = pipeline.submit(_rows())
    assert session.batch.offsets == (0, 3, 4)
    for index in cancelled:
        session.cancel(index)
    for invalid in (-1, 2, True):
        with pytest.raises(IndexError):
            session.cancel(invalid)
    with pytest.raises(RankingBusyError):
        pipeline.run(_rows())
    outputs = pipeline.wait(session)
    executor.submit_once.assert_called_once()
    worker.execute_ranking.assert_called_once()
    executor.wait_final.assert_called_once_with(session)
    assert session.closed and not pipeline.busy
    assert [row.request_id for row in outputs] == ["A", "B"]
    assert [row.candidate_ids for row in outputs] == [(42, 17, 42), (8,)]
    for index, row in enumerate(outputs):
        if index in cancelled:
            assert row.status is RankingStatus.CANCELLED and row.scores is None
        else:
            assert row.status is RankingStatus.OK
            assert row.scores == ((0.0, 1.0, 2.0), (3.0,))[index]
    with pytest.raises(RuntimeError):
        session.cancel(0)
    session.close()


@pytest.mark.l2  # type: ignore[misc]
def test_claim_seals_cancellations_and_foreign_wait_cannot_free_slot() -> None:
    executor = LocalRankingExecutor(_worker())
    pipeline = RankingPipeline(Adapter(), executor)
    old = pipeline.submit(_rows())
    pipeline.wait(old)
    active = pipeline.submit(_rows())
    foreign = executor.submit_once(active.batch)
    result = executor.wait_final(foreign)
    with pytest.raises(RuntimeError, match="claimed"):
        foreign.cancel(0)
    assert not result.cancelled_rows
    for other in (foreign, old):
        with pytest.raises(RankingExecutionError):
            pipeline.wait(other)
        assert pipeline.busy
    assert not foreign.closed
    foreign.close()
    assert pipeline.wait(active)[1].scores == (3.0,)


@pytest.mark.l2  # type: ignore[misc]
def test_abandoned_delivery_releases_slot_and_cannot_discard_a_later_batch() -> None:
    worker = _worker()
    with Ranker(adapter=Adapter(), worker=worker) as ranker:
        abandoned = ranker.submit(_rows())
        abandoned.close()
        abandoned.close()
        assert abandoned.closed and not ranker.busy
        assert ranker.rank(_rows())[1].scores == (3.0,)
        active = ranker.submit(_rows())
        abandoned.close()
        assert ranker.busy
        with pytest.raises(RankingExecutionError):
            ranker.wait(abandoned)
        assert ranker.wait(active)[0].scores == (0.0, 1.0, 2.0)
        assert not ranker.busy
    worker.close.assert_called_once_with()


@pytest.mark.l2  # type: ignore[misc]
def test_shutdown_releases_outstanding_session_once() -> None:
    worker = _worker()
    ranker = Ranker(adapter=Adapter(), worker=worker)
    session = ranker.submit(_rows())
    assert ranker.busy
    ranker.shutdown()
    ranker.shutdown()
    assert session.closed and not ranker.busy
    worker.close.assert_called_once_with()
    with pytest.raises(RuntimeError, match="shut down"):
        ranker.rank(_rows())


@pytest.mark.l3  # type: ignore[misc]
def test_shutdown_retries_failed_worker_close_without_reopening_admission() -> None:
    worker = _worker()
    worker.close.side_effect = [RuntimeError("worker close failed"), None]
    ranker = Ranker(adapter=Adapter(), worker=worker)
    session = ranker.submit(_rows())
    with pytest.raises(RuntimeError, match="worker close failed"):
        ranker.shutdown()
    assert session.closed and not ranker.busy
    worker.close.assert_called_once_with()
    with pytest.raises(RuntimeError, match="shut down"):
        ranker.submit(_rows())
    worker.execute_ranking.assert_called_once()
    ranker.shutdown()
    ranker.shutdown()
    assert worker.close.call_count == 2


@pytest.mark.l3  # type: ignore[misc]
def test_concurrent_shutdown_waits_for_one_worker_close() -> None:
    worker = _worker()
    ranker = Ranker(adapter=Adapter(), worker=worker)
    entered, release, second_started, closed = Event(), Event(), Event(), Event()

    def close() -> None:
        entered.set()
        assert release.wait(timeout=5)
        closed.set()

    def second_shutdown() -> None:
        second_started.set()
        ranker.shutdown()
        assert closed.is_set()

    worker.close.side_effect = close
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(ranker.shutdown)
        try:
            assert entered.wait(timeout=5)
            second = pool.submit(second_shutdown)
            assert second_started.wait(timeout=5)
            assert not first.done() and not second.done()
        finally:
            release.set()
        first.result(timeout=5)
        second.result(timeout=5)
    worker.close.assert_called_once_with()


@pytest.mark.l3  # type: ignore[misc]
@pytest.mark.parametrize("stage", ["prepare", "execute_ranking", "wait_final", "close"])  # type: ignore[misc]
def test_concurrent_admission_and_shutdown_drain_in_flight_call(
    monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    adapter, worker = Adapter(), _worker()
    ranker = Ranker(adapter=adapter, worker=worker)
    entered, release, closing, closed = Event(), Event(), Event(), Event()
    target = {
        "prepare": adapter,
        "execute_ranking": worker,
        "wait_final": LocalRankingExecutor,
        "close": RankingSession,
    }[stage]
    original = getattr(target, stage)

    def block(*args: Any) -> Any:
        entered.set()
        assert release.wait(timeout=5)
        assert not closed.is_set()
        return original(*args)

    def shutdown() -> None:
        closing.set()
        ranker.shutdown()

    worker.close.side_effect = closed.set
    monkeypatch.setattr(target, stage, block)
    with ThreadPoolExecutor(max_workers=2) as pool:
        caller = pool.submit(ranker.rank, _rows())
        try:
            assert entered.wait(timeout=5)
            with pytest.raises(RankingBusyError):
                ranker.submit(_rows())
            closer = pool.submit(shutdown)
            assert closing.wait(timeout=5)
            assert not closed.wait(timeout=0.1)
        finally:
            release.set()
        if stage in ("prepare", "execute_ranking"):
            with pytest.raises(RuntimeError, match="shut down"):
                caller.result(timeout=5)
        else:
            assert caller.result(timeout=5)[1].scores == (3.0,)
        closer.result(timeout=5)
    if stage == "prepare":
        worker.execute_ranking.assert_not_called()
    assert closed.is_set() and not ranker.busy
    worker.close.assert_called_once_with()
