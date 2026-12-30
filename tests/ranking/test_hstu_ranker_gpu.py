# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Single-device acceptance checks using a local checkpoint and training reference."""

import gc
import json
import math
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import pytest
import torch

from vllm_gr.entrypoints.ranking import (
    HSTUFeatures,
    Ranker,
    RankingOutput,
    RankingRequest,
    RankingStatus,
)
from vllm_gr.models.embedding.hstu import LocalHSTUEmbeddingProvider
from vllm_gr.models.model.hstu import HSTUDenseModule
from vllm_gr.ranking.contracts import RankingBudget, RankingBudgetError
from vllm_gr.ranking.worker import TorchRankingWorker

pytestmark = [pytest.mark.gpu_test, pytest.mark.model_test, pytest.mark.slow]


@pytest.fixture  # type: ignore[misc]
def model() -> str:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA and the matching HSTU attention extension")
    path = os.environ.get("VLLM_GR_HSTU_MODEL", "")
    if not path:
        pytest.skip("set VLLM_GR_HSTU_MODEL to a local checkpoint with trained tables")
    return path


def _requests() -> list[RankingRequest]:
    return [
        RankingRequest("A", HSTUFeatures(uid=7, history=[(11, 1), (18, 2)]), [42, 17, 42]),
        RankingRequest("B", HSTUFeatures(uid=9, history=[(21, 4)]), [8]),
    ]


def _check_outputs(requests: list[RankingRequest], outputs: list[RankingOutput]) -> None:
    for request, output in zip(requests, outputs, strict=True):
        assert output.request_id == request.request_id
        assert output.candidate_ids == tuple(request.candidate_ids)
        assert output.status is RankingStatus.OK
        assert output.scores is not None and len(output.scores) == len(request.candidate_ids)
        assert all(math.isfinite(score) for score in output.scores)


@pytest.mark.l3  # type: ignore[misc]
def test_hstu_eager_exact_capacity_and_recovery(model: str) -> None:
    budget = RankingBudget(
        max_batch_size=2,
        max_total_candidates=4,
        max_request_tokens=6,
        max_total_tokens=9,
        max_padded_tokens=12,
    )
    a, b = _requests()
    with Ranker(model=model, budget=budget, allow_mixed_batches=True) as ranker:
        extra = RankingRequest("B", b.features, [8, 9])
        with pytest.raises(RankingBudgetError):
            ranker.rank([a, extra])
        _check_outputs([a, b], ranker.rank([a, b]))


@pytest.mark.l4  # type: ignore[misc]
def test_hstu_fixed_batch_observations(
    model: str,
    loops: int,
    monkeypatch: pytest.MonkeyPatch,
    record_property: Callable[[str, str], None],
) -> None:
    """Descriptive measurements for the fixed A/B fixture. No throughput gate."""
    requests = _requests()
    budget = RankingBudget(max_total_candidates=4)
    with Ranker(model=model, budget=budget, allow_mixed_batches=True) as ranker:
        _check_outputs(requests, ranker.rank(requests))
        rejected = 0
        try:
            ranker.rank([requests[0], RankingRequest("B", requests[1].features, [8, 9])])
        except RankingBudgetError as error:
            assert "total_candidates" in str(error)
            rejected += 1
        assert rejected == 1

        # Each synchronous public call includes the device-to-host transfer.
        torch.accelerator.synchronize()
        resident = torch.accelerator.memory_allocated()
        torch.accelerator.reset_peak_memory_stats()
        samples = []
        for _ in range(max(100, loops)):
            start = perf_counter_ns()
            outputs = ranker.rank(requests)
            samples.append((perf_counter_ns() - start) / 1e6)
            _check_outputs(requests, outputs)
        peak = torch.accelerator.max_memory_allocated()
        assert 0 < resident <= peak

        # Synchronization at stage boundaries perturbs execution. Measure a
        # separate call and leave its timings out of the distribution above.
        stages: dict[str, float] = {}

        def observe(owner: type, method: str) -> None:
            original = getattr(owner, method)

            def timed(*args: Any, **kwargs: Any) -> Any:
                assert method not in stages
                torch.accelerator.synchronize()
                start = perf_counter_ns()
                result = original(*args, **kwargs)
                torch.accelerator.synchronize()
                stages[method] = (perf_counter_ns() - start) / 1e6
                return result

            patch.setattr(owner, method, timed)

        with monkeypatch.context() as patch:
            observe(LocalHSTUEmbeddingProvider, "lookup")
            observe(HSTUDenseModule, "forward_ranking")
            observe(TorchRankingWorker, "_copy_scores_to_host")
            _check_outputs(requests, ranker.rank(requests))
        assert list(stages) == ["lookup", "forward_ranking", "_copy_scores_to_host"]

    ordered = sorted(samples)
    total_ms = sum(samples)
    observations = {
        "accepted_batches": len(samples),
        "rejected_batches": rejected,
        "batch_size": len(requests),
        "total_ms": total_ms,
        "p50_ms": ordered[math.ceil(len(samples) * 0.50) - 1],
        "p99_ms": ordered[math.ceil(len(samples) * 0.99) - 1],
        "requests_per_second": len(samples) * len(requests) * 1000 / total_ms,
        "resident_bytes": resident,
        "peak_bytes": peak,
        "separate_synchronized_stages_ms": stages,
    }
    record_property("hstu_eager_observations", json.dumps(observations))


def _top_positions(scores: Sequence[float], k: int) -> list[int]:
    return sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:k]


@pytest.mark.l4  # type: ignore[misc]
def test_hstu_matches_training_reference_by_batch_composition(
    model: str, record_property: Callable[[str, str], None]
) -> None:
    """Use a separate training baseline per composition, including reversed rows."""
    path = os.environ.get("VLLM_GR_HSTU_REFERENCE", "")
    if not path:
        pytest.skip("set VLLM_GR_HSTU_REFERENCE to a fixed training reference JSON")
    reference = json.loads(Path(path).read_text(encoding="utf-8"))
    requests = _requests()
    if "requests" in reference:
        requests = [
            RankingRequest(
                key, HSTUFeatures(uid=row["uid"], history=row["history"]), row["candidate_ids"]
            )
            for key, row in zip("AB", reference["requests"], strict=True)
        ]
    by_key = {row.request_id: row for row in requests}
    k = reference["top_k"]
    assert type(k) is int and k > 0
    atol, rtol = reference["atol"], reference["rtol"]
    assert all(math.isfinite(limit) and limit >= 0 for limit in (atol, rtol))
    with Ranker(model=model, allow_mixed_batches=True) as ranker:
        order = "".join(by_key)
        for keys, cancel in [
            ("A", False),
            ("B", False),
            (order, False),
            (order[::-1], False),
            (order, True),
        ]:
            batch = [by_key[key] for key in keys]
            session = ranker.submit(batch)
            if cancel:
                session.cancel(0)
            results = ranker.wait(session)
            expected = reference["scores"][keys]
            assert len(expected) == sum(len(row.candidate_ids) for row in batch)
            offset = 0
            for index, (request, output) in enumerate(zip(batch, results, strict=True)):
                assert output.request_id == request.request_id
                assert output.candidate_ids == tuple(request.candidate_ids)
                stop = offset + len(request.candidate_ids)
                scores = expected[offset:stop]
                offset = stop
                if cancel and index == 0:
                    assert output.status is RankingStatus.CANCELLED and output.scores is None
                    continue
                assert output.status is RankingStatus.OK
                assert output.scores is not None
                observed_top = _top_positions(output.scores, k)
                expected_top = _top_positions(scores, k)
                record_property(
                    f"hstu_{keys}_{'cancel' if cancel else 'full'}_{request.request_id}",
                    json.dumps(
                        {
                            "absolute_errors": [
                                abs(value - target)
                                for value, target in zip(output.scores, scores, strict=True)
                            ],
                            "top_positions": observed_top,
                            "expected_top_positions": expected_top,
                            "scaling_seqlen": 1
                            + max(len(r.features.history) for r in batch)
                            + max(len(r.candidate_ids) for r in batch),
                        }
                    ),
                )
                assert output.scores == pytest.approx(scores, abs=atol, rel=rtol)
                assert observed_top == expected_top


@pytest.mark.l5  # type: ignore[misc]
def test_hstu_repeated_load_and_close_releases_device_allocations(
    model: str, loops: int, record_property: Callable[[str, str], None]
) -> None:
    """Measure live allocations separately from cached device reservations."""
    # Initialize CUDA and the stream's BLAS workspace without loading any model weights.
    probe = torch.ones((32, 32), device="cuda", dtype=torch.float16)
    torch.mm(probe, probe)
    torch.addmm(probe[0], probe, probe)
    del probe
    torch.accelerator.synchronize()
    gc.collect()
    baseline = torch.accelerator.memory_allocated()
    record_property("hstu_pre_load_bytes", str(baseline))
    # Allow up to 1 MiB for small lazy runtime buffers, independent of checkpoint size.
    runtime_allowance = 1 << 20
    samples = []
    for _ in range(max(3, loops)):
        torch.accelerator.reset_peak_memory_stats()
        with Ranker(model=model) as ranker:
            warm = torch.accelerator.memory_allocated()
            assert len(ranker.rank(_requests()[:1])) == 1
            torch.accelerator.synchronize()
            peak = torch.accelerator.max_memory_allocated()
        ranker.shutdown()
        gc.collect()
        torch.accelerator.synchronize()
        samples.append((warm, peak, torch.accelerator.memory_allocated()))
    record_property("hstu_warm_peak_closed_bytes", json.dumps(samples))
    assert all(closed < warm <= peak for warm, peak, closed in samples)
    for _, _, closed in samples:
        assert closed <= baseline + runtime_allowance, (baseline, samples)
    assert samples[-1][2] <= samples[0][2], samples
