# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Host checkpoint and warmup checks. Only CUDA tests run the real attention kernel."""

import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

from vllm_gr.entrypoints.ranking import HSTUFeatures, Ranker, RankingRequest
from vllm_gr.models.config.hstu import HSTUConfig
from vllm_gr.models.model import hstu
from vllm_gr.ranking.hstu_worker import (
    HSTURankingWorker,
    _load_checkpoint,
    _validate_metadata,
)
from vllm_gr.ranking.worker import TorchRankingWorker

pytestmark = pytest.mark.cpu_test


def _config(synthetic: list[str]) -> HSTUConfig:
    return HSTUConfig(
        architectures=["HSTUForCausalLM"],
        embedding_version="v1",
        synthetic_tables=synthetic,
        hidden_size=8,
        num_hidden_layers=1,
        head_dim=4,
        num_attention_heads=2,
        num_position_buckets=16,
        num_time_buckets=8,
        preprocessor_hidden_dim=8,
        action_embedding_dim=2,
        task_config={
            "embedding_configs": [
                dict(table_name=name, vocab_size=8, dim=4, version="v1")
                for name in ("item", "user", "category")
            ]
        },
    )


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("synthetic", [[], ["category"]])  # type: ignore[misc]
def test_hstu_checkpoint_metadata_must_match_even_with_opt_in(synthetic: list[str]) -> None:
    config = _config(synthetic)
    metadata = {"embedding_version": "v1", "synthetic_tables": json.dumps(synthetic)}
    _validate_metadata(config, metadata, allow_synthetic_tables=bool(synthetic))
    if synthetic:
        with pytest.raises(ValueError):
            _validate_metadata(config, metadata, allow_synthetic_tables=False)
    for mismatch in [
        {"embedding_version": "v2"},
        {"synthetic_tables": '["item"]'},
        {"synthetic_tables": "malformed"},
    ]:
        with pytest.raises(ValueError):
            _validate_metadata(config, metadata | mismatch, allow_synthetic_tables=True)


@pytest.mark.l1  # type: ignore[misc]
def test_unversioned_checkpoint_requires_explicit_opt_in() -> None:
    config = HSTUConfig()
    with pytest.raises(ValueError):
        _validate_metadata(config, {}, allow_synthetic_tables=False)
    _validate_metadata(config, {}, allow_synthetic_tables=True)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.parametrize("override", ["config", "adapter"])  # type: ignore[misc]
def test_real_hstu_loader_rejects_checkpoint_geometry_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: str
) -> None:
    config = _config([])
    (tmp_path / "config.json").write_text(json.dumps(config.to_dict()), encoding="utf-8")
    loader = Mock(side_effect=AssertionError("loaded HSTU with mismatched inputs"))
    monkeypatch.setattr("vllm_gr.ranking.hstu_worker.load_hstu_worker", loader)
    value = HSTUConfig() if override == "config" else Mock()
    with pytest.raises(ValueError, match="explicit worker"):
        Ranker(model=tmp_path, **{override: value})
    loader.assert_not_called()


@pytest.mark.l2  # type: ignore[misc]
def test_unsupported_device_rejected_before_opening_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config([])
    (tmp_path / "config.json").write_text(json.dumps(config.to_dict()), encoding="utf-8")
    loader = Mock(side_effect=AssertionError("opened weights on unsupported platform"))
    monkeypatch.setattr("vllm_gr.ranking.hstu_worker._load_checkpoint", loader)
    with pytest.raises(ValueError, match="cuda"):
        Ranker(model=tmp_path, device="cpu")
    loader.assert_not_called()


@pytest.mark.l3  # type: ignore[misc]
def test_checkpoint_roundtrip_and_one_lookup_per_fixed_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(["item", "user", "category"])
    (tmp_path / "config.json").write_text(json.dumps(config.to_dict()), encoding="utf-8")
    # Fill even normally uninitialized parameters, without relying on a seed.
    weights = hstu.HSTUForCausalLM(config).state_dict()
    for index, tensor in enumerate(weights.values(), start=1):
        if tensor.is_floating_point():
            tensor.fill_(index / 100)
    metadata = {"embedding_version": "v1", "synthetic_tables": json.dumps(config.synthetic_tables)}
    save_file(weights, tmp_path / "model.safetensors", metadata=metadata)
    target = torch.device("cpu")
    with pytest.raises(ValueError, match="synthetic"):
        _load_checkpoint(str(tmp_path), config, target, torch.float32, allow_synthetic_tables=False)
    loaded = _load_checkpoint(
        str(tmp_path), config, target, torch.float32, allow_synthetic_tables=True
    )
    assert not loaded.training
    torch.testing.assert_close(loaded.state_dict(), weights, rtol=0, atol=0)
    lookup = Mock(wraps=loaded.provider.lookup)
    dense = Mock(wraps=loaded.model.forward_ranking)
    attention = Mock(side_effect=lambda q, k, v, metadata, scale: v)
    monkeypatch.setattr(loaded.provider, "lookup", lookup)
    monkeypatch.setattr(loaded.model, "forward_ranking", dense)
    monkeypatch.setattr(hstu, "_attention", attention)
    worker = TorchRankingWorker(loaded.forward_ranking, device=target)
    with Ranker(model=tmp_path, worker=worker, allow_mixed_batches=True) as ranker:
        results = ranker.rank(
            [
                RankingRequest("A", HSTUFeatures(1, [(1, 1)] * 8), [3]),
                RankingRequest("B", HSTUFeatures(2, [(4, 2)] * 2), [5] * 7),
            ]
        )
    lookup.assert_called_once()
    dense.assert_called_once()
    attention.assert_called_once()
    metadata_arg = attention.call_args.args[3]
    assert metadata_arg.max_seq_len == 10 and metadata_arg.scaling_seqlen == 16
    assert [len(row.scores) for row in results] == [1, 7]
    weights.pop("_embedding_collection._item_embedding.weight")
    save_file(weights, tmp_path / "model.safetensors", metadata=metadata)
    with pytest.raises(ValueError, match="missing.*item_embedding"):
        _load_checkpoint(str(tmp_path), config, target, torch.float32, allow_synthetic_tables=True)


@pytest.mark.l2  # type: ignore[misc]
def test_hstu_warmup_disables_and_restores_ambient_cuda_autocast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Exercise real CUDA autocast state, keeping device operations and scores on the host.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.accelerator, "device_index", lambda index: nullcontext())
    memory = Mock(return_value=(2000, 3000))
    monkeypatch.setattr(torch.accelerator, "get_memory_info", memory)
    observed = []
    scores = iter([1.0, float("nan")])

    def forward(inputs: object) -> torch.Tensor:
        observed.append(torch.is_autocast_enabled("cuda"))
        return torch.tensor([next(scores)])

    module = Mock(forward_ranking=forward)
    worker = HSTURankingWorker(module, torch.device("cuda", 0))
    config = _config([])
    with torch.autocast("cuda", dtype=torch.float16):
        assert torch.is_autocast_enabled("cuda")
        worker.warmup(config)
        assert torch.is_autocast_enabled("cuda")
        with pytest.raises(RuntimeError, match="non-finite"):
            worker.warmup(config)
        assert torch.is_autocast_enabled("cuda")
    assert observed == [False, False]
    memory.assert_called_once()
    worker.close()


@pytest.mark.l2  # type: ignore[misc]
def test_worker_warmup_is_private_and_measures_memory_after_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config([])
    worker = HSTURankingWorker(hstu.HSTUForCausalLM(config), torch.device("cpu"))
    execute = Mock(side_effect=[torch.tensor([float("nan")]), torch.tensor([1.0])])
    memory = Mock(return_value=(2000, 3000))
    monkeypatch.setattr(worker, "execute_ranking", execute)
    monkeypatch.setattr(torch.accelerator, "get_memory_info", memory)
    with pytest.raises(RuntimeError, match="non-finite"):
        worker.warmup(config)
    memory.assert_not_called()
    assert worker.warmup(config) is None
    assert worker.available_bytes == 2000
    memory.assert_called_once()
    batch = execute.call_args.args[0]
    batch.inputs.validate_metadata()
    assert batch.num_candidates == 1 and batch.num_requests == 1
    worker.close()
