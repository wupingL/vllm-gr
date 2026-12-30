# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Exercise the public Ranker with HSTU and an unrelated, attention-free model."""

import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from vllm_gr.entrypoints.ranking import (
    HSTUFeatures,
    Ranker,
    RankingParams,
    RankingRequest,
)
from vllm_gr.models import registry
from vllm_gr.models.config.hstu import HSTUConfig
from vllm_gr.models.registry import GRModelRegistry, ModelRegistration
from vllm_gr.ranking.contracts import (
    RankingPrepared,
    RankingResources,
    RankingValidationError,
)
from vllm_gr.ranking.executor import LocalRankingExecutor, RankingSession
from vllm_gr.ranking.worker import TorchRankingWorker

pytestmark = pytest.mark.cpu_test


class TripleConfig:
    @classmethod
    def from_pretrained(cls, model: str, *, local_files_only: bool) -> SimpleNamespace:
        assert local_files_only
        return SimpleNamespace(**json.loads((Path(model) / "config.json").read_text()))


class TripleAdapter:
    """This model has a triple history, no UID and no feature tables."""

    def __init__(self, config: SimpleNamespace) -> None:
        self.config = config

    def validate(self, request: RankingRequest) -> None:
        if any(len(event) != 3 for event in request.features):
            raise ValueError("expected event triples")

    def prepare(self, requests: Sequence[RankingRequest]) -> RankingPrepared:
        rows = tuple(
            (tuple(tuple(event) for event in row.features), tuple(row.candidate_ids))
            for row in requests
        )
        sizes = [len(history) + len(ids) for history, ids in rows]
        return RankingPrepared(
            inputs=rows,
            resources=RankingResources(
                batch_size=len(rows),
                total_candidates=sum(len(ids) for _, ids in rows),
                total_tokens=sum(sizes),
                max_request_tokens=max(sizes),
            ),
        )


class TripleModel(torch.nn.Module):  # type: ignore[misc]
    def __init__(self, config: SimpleNamespace) -> None:
        super().__init__()
        self.bias = config.bias

    def forward_ranking(
        self, inputs: Sequence[tuple[Sequence[tuple[int, int, int]], Sequence[int]]]
    ) -> torch.Tensor:
        return torch.tensor(
            [
                float(self.bias + sum(event[2] for event in history) + item + position)
                for history, ids in inputs
                for position, item in enumerate(ids)
            ]
        )


def _write_config(path: Path, family: str = "hstu", architecture: str = "HSTUForCausalLM") -> str:
    config = {"model_type": family, "architectures": [architecture], "bias": 10}
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return str(path)


@pytest.fixture  # type: ignore[misc]
def triples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(registry, "MODEL_REGISTRY", registry.MODEL_REGISTRY.copy())
    profile = ModelRegistration(
        hf_model_type="triples",
        architecture="TripleModel",
        mode_type="ranking",
        config_cls=TripleConfig,
        model_cls=f"{__name__}:TripleModel",
        input_adapter=f"{__name__}:TripleAdapter",
    )
    GRModelRegistry.register(profile)
    return _write_config(tmp_path, "triples", "TripleModel")


@pytest.mark.l1  # type: ignore[misc]
def test_registration_is_idempotent_and_tasks_come_from_mode(triples: str) -> None:
    profile = GRModelRegistry.resolve(triples)
    GRModelRegistry.register(profile)
    with pytest.raises(ValueError, match="conflict"):
        GRModelRegistry.register(replace(profile, mode_type="generate"))
    assert GRModelRegistry.get_supported_tasks(triples) == ("ranking",)
    hf = SimpleNamespace(model_type="hstu", architectures=["HSTUForCausalLM"])
    assert GRModelRegistry.get_supported_tasks(hf) == ("ranking",)
    assert GRModelRegistry.resolve(hf).hf_model_type == "hstu"
    assert vars(hf) == {"model_type": "hstu", "architectures": ["HSTUForCausalLM"]}
    assert (
        GRModelRegistry.get_supported_tasks(
            {"model_type": "llama", "architectures": ["LlamaForCausalLM"]}
        )
        == ()
    )


@pytest.mark.l1  # type: ignore[misc]
def test_unsupported_checkpoint_never_loads_weights(
    triples: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = GRModelRegistry.resolve(triples)
    GRModelRegistry.register(replace(profile, architecture="TextModel", mode_type="generate"))
    load = Mock(side_effect=AssertionError("weights loaded before capability check"))
    monkeypatch.setattr(sys.modules[__name__], "TripleModel", load)
    for family, architecture in [
        ("missing", "TripleModel"),
        ("triples", "HSTUForCausalLM"),
        ("hstu", "TripleModel"),
        ("triples", "TextModel"),
    ]:
        with pytest.raises(ValueError):
            Ranker(model=_write_config(tmp_path, family, architecture))
    ambiguous = {"model_type": "triples", "architectures": ["TripleModel", "TextModel"]}
    (tmp_path / "config.json").write_text(json.dumps(ambiguous), encoding="utf-8")
    with pytest.raises(ValueError, match="architectures"):
        Ranker(model=tmp_path)
    load.assert_not_called()


@pytest.mark.l3  # type: ignore[misc]
def test_registered_model_and_worker_share_bound_cuda_device(
    triples: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    current = Mock(side_effect=[2, 5])
    move = Mock()
    monkeypatch.setattr(torch.accelerator, "current_device_index", current)
    monkeypatch.setattr(TripleModel, "to", move)
    with Ranker(model=triples, device="cuda") as ranker:
        move.assert_called_once_with(torch.device("cuda", 2))
        assert isinstance(ranker._worker, TorchRankingWorker)
        assert ranker._worker._device == torch.device("cuda", 2)
        assert ranker.rank([RankingRequest("A", [(1, 2, 3)], [1])])[0].scores == (14.0,)
    current.assert_called_once_with()


@pytest.mark.l3  # type: ignore[misc]
def test_registered_model_needs_no_native_runner_or_attention(
    triples: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for module in (
        "vllm.v1.engine.core",
        "vllm.v1.core.sched.scheduler",
        "vllm.v1.worker.gpu_model_runner",
        "vllm.v1.sample.sampler",
        "vllm_gr.v1.attention.backends.cuda.hstu_attn",
        "vllm_gr.models.model.hstu",
        "vllm_gr.ranking.hstu_worker",
    ):
        monkeypatch.setitem(sys.modules, module, None)
    events: list[str] = []

    def trace(cls: type, method: str) -> None:
        original = getattr(cls, method)

        def run(*args: Any, **kwargs: Any) -> Any:
            events.append(method)
            return original(*args, **kwargs)

        monkeypatch.setattr(cls, method, run)

    trace(LocalRankingExecutor, "submit_once")
    trace(TripleModel, "forward_ranking")
    trace(LocalRankingExecutor, "wait_final")
    trace(RankingSession, "close")
    with Ranker(model=triples) as ranker:
        assert ranker.rank([]) == []
        with pytest.raises(RankingValidationError, match="row 0.*triples"):
            ranker.rank([RankingRequest("bad", [(1, 2)], [1])])
        assert events == []
        requests = [
            RankingRequest("B", [(1, 2, 3)], [42, 17, 42]),
            RankingRequest("A", [(2, 4, 8), (3, 4, 5)], [7]),
        ]
        result = ranker.rank(requests, RankingParams(), use_tqdm=False)
        assert [row.request_id for row in result] == ["B", "A"]
        assert result[0].candidate_ids == (42, 17, 42)
        assert result[0].scores == (55.0, 31.0, 57.0)
        assert result[1].scores == (30.0,)
    assert events == ["submit_once", "forward_ranking", "wait_final", "close"]


@pytest.mark.l3  # type: ignore[misc]
def test_hstu_snapshot_and_layout_are_consistent_through_cancellation(tmp_path: Path) -> None:
    model = _write_config(tmp_path)
    config = HSTUConfig()
    worker = Mock()
    worker.execute_ranking.return_value = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    history = [(11, 1), (18, 2)]
    candidates = [42, 17, 42]
    requests = [
        RankingRequest("A", HSTUFeatures(uid=7, history=history), candidates),
        RankingRequest("B", HSTUFeatures(uid=9, history=[(21, 4)]), [8]),
    ]
    with Ranker(model=model, config=config, worker=worker, allow_mixed_batches=True) as ranker:
        config.action_weights.clear()
        session = ranker.submit(requests)
        requests.reverse()
        history.clear()
        candidates.clear()
        batch = session.batch
        assert batch.request_ids == ("A", "B")
        assert batch.candidate_ids == (42, 17, 42, 8)
        assert batch.inputs.item_ids == (11, 18, 42, 17, 42, 21, 8)
        assert batch.inputs.feature_offsets == (0, 5, 7)
        assert batch.inputs.backbone_offsets == (0, 6, 9)
        assert batch.inputs.candidate_offsets == batch.offsets == (0, 3, 4)
        assert (batch.resources.total_tokens, batch.resources.padded_tokens) == (9, 12)
        session.cancel(0)
        a, b = ranker.wait(session)
        assert a.scores is None and a.candidate_ids == (42, 17, 42)
        assert b.request_id == "B" and b.candidate_ids == (8,) and b.scores == (4.0,)
    worker.execute_ranking.assert_called_once_with(batch)


@pytest.mark.l3  # type: ignore[misc]
def test_hstu_rejects_invalid_rows_and_unverified_batch_shapes_before_forward(
    tmp_path: Path,
) -> None:
    worker = Mock()
    worker.execute_ranking.return_value = [0.5]
    model = _write_config(tmp_path)
    good = RankingRequest("A", HSTUFeatures(uid=7, history=[(11, 1)]), [42])
    with Ranker(model=model, config=HSTUConfig(), worker=worker) as ranker:
        for uid in (1.25, -1, 1024):
            bad = RankingRequest("B", HSTUFeatures(uid=uid, history=[(21, 4)]), [8])
            with pytest.raises(RankingValidationError, match="row 1.*B.*uid"):
                ranker.rank([good, bad])
        with pytest.raises(RankingValidationError):
            ranker.rank([good, replace(good, request_id="B", candidate_ids=[4, 5])])
        worker.execute_ranking.assert_not_called()
        assert ranker.rank([good])[0].scores == (0.5,)
    worker.execute_ranking.assert_called_once()


@pytest.mark.l3  # type: ignore[misc]
def test_ranker_preserves_native_and_beam_entrypoints(
    triples: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = pytest.importorskip("vllm.entrypoints.llm").LLM
    from vllm_gr.entrypoints import beam_search
    from vllm_gr.entrypoints.llm import GRLLM

    assert not issubclass(Ranker, llm)
    methods = ("generate", "beam_search", "embed", "score")
    bindings = {(cls, name): getattr(cls, name) for cls in [llm, GRLLM] for name in methods}
    ordinary = object.__new__(llm)
    beam = object.__new__(GRLLM)
    beam.llm_engine = SimpleNamespace(
        vllm_config=SimpleNamespace(
            additional_config={"vllm_gr": {"gr": {"beam_width": [2], "candidate_width": [2]}}}
        )
    )
    monkeypatch.setattr(GRLLM, "_create_beam_search_client", lambda self: "client")
    monkeypatch.setattr(beam_search, "run_beam_search", lambda client, call: call.prompts)

    def check_routes() -> None:
        for (cls, name), original in bindings.items():
            assert getattr(cls, name) is original
        for name in ("generate", "embed", "score"):
            assert getattr(ordinary, name).__func__ is getattr(beam, name).__func__
        assert beam.beam_search([[1]], object()) == [[1]]

    check_routes()
    with Ranker(model=triples) as ranker:
        assert ranker.rank([RankingRequest("A", [(1, 2, 3)], [1])])[0].scores == (14.0,)
        check_routes()
    check_routes()
