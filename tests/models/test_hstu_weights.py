# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Exercise HSTU loading and input assembly without creating a distributed group."""

import os
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import load_file
from torch import nn

from vllm_gr.models.config.hstu import HSTUConfig

pytestmark = pytest.mark.cpu_test


@pytest.fixture
def hstu():
    pytest.importorskip("vllm")
    from vllm_gr.models.model import hstu

    return hstu


def _model(hstu):
    model = hstu.HSTUForCausalLM.__new__(hstu.HSTUForCausalLM)
    nn.Module.__init__(model)
    model.config = HSTUConfig(
        task_config={
            "embedding_configs": [
                {"table_name": name, "vocab_size": size, "dim": 2}
                for name, size in (("item", 10), ("user", 4), ("category", 3))
            ]
        }
    )
    model.fc = nn.Linear(2, 3, bias=False)
    model.register_buffer("mask", torch.zeros(2))
    return model


@pytest.mark.l1
def test_default_buffer_and_unknown(hstu, monkeypatch):
    model = _model(hstu)
    monkeypatch.setattr(hstu, "get_tensor_model_parallel_world_size", lambda: 1)
    warn = Mock()
    monkeypatch.setattr(hstu.logger, "warning", warn)
    weight = torch.arange(6.0).reshape(3, 2)
    loaded = model.load_weights(
        iter([("", weight), ("extra", weight), ("fc.weight", weight), ("mask", torch.ones(2))])
    )
    assert loaded == {"fc.weight", "mask"}
    assert torch.equal(model.fc.weight, weight) and model.mask.tolist() == [1, 1]
    assert warn.call_count == 1 and "extra" in warn.call_args.args
    assert model.load_weights([]) == set()


@pytest.mark.l1
def test_dummy_weights(hstu, monkeypatch):
    model = _model(hstu)
    model.config.use_random_model = True
    init = Mock()
    monkeypatch.setattr(hstu, "initialize_single_dummy_weight", init)
    assert model.load_weights([("unexpected", torch.ones(1))]) is None
    assert [c.kwargs["name"] for c in init.call_args_list] == ["fc.weight", "mask"]


@pytest.mark.l1
@pytest.mark.parametrize("tp", [1, 2, 4])
def test_projection_layouts(hstu, monkeypatch, tp):
    class Merged(nn.Linear):
        output_sizes = [4] * 4

    class Row(nn.Linear):
        pass

    model = _model(hstu)
    model.uvqk = Merged(2, 16)
    model.proj = Row(12, 2, bias=False)
    monkeypatch.setattr(hstu, "MergedColumnParallelLinear", Merged)
    monkeypatch.setattr(hstu, "RowParallelLinear", Row)
    monkeypatch.setattr(hstu, "get_tensor_model_parallel_world_size", lambda: tp)
    data = {
        "uvqk.weight": torch.arange(32.0).view(16, 2),
        "uvqk.bias": torch.arange(16.0),
        "proj.weight": torch.arange(24.0).view(2, 12),
    }
    params = dict(model.named_parameters())
    for name in data:
        params[name].weight_loader = Mock()
    assert model.load_weights(data.items()) == set(data)
    for name in ("uvqk.weight", "uvqk.bias"):
        calls = params[name].weight_loader.call_args_list
        assert len(calls) == 4
        for idx, call in enumerate(calls):
            param, shard, shard_id = call.args
            assert param is params[name] and shard_id == idx and shard.is_contiguous()
            assert torch.equal(shard, data[name][idx * 4 : (idx + 1) * 4])
    if tp == 1:
        assert torch.equal(model.proj.weight, data["proj.weight"])
        model.proj.weight.weight_loader.assert_not_called()
    else:
        expected = data["proj.weight"].view(2, 3, tp, -1).transpose(1, 2).reshape(2, 12)
        model.proj.weight.weight_loader.assert_called_once()
        assert torch.equal(model.proj.weight.weight_loader.call_args.args[1], expected)


@pytest.mark.l1
def test_prepare_inputs(hstu):
    model = _model(hstu)
    model._embedding_collection = hstu.HSTUEmbedding(model.config)
    emb = model._embedding_collection
    ids = torch.tensor([1, 11, 2, 13, 7, 8, 3, 10, 4])
    batch = model._prepare_batch_inputs(
        ids, torch.tensor([0, 1, 2, 3, 4, 5, 0, 1, 2]), [0, 6, 9], [2, 1], (9, 12)
    )
    assert batch.sequence_lengths == [4, 2] and batch.target_counts == [2, 1]
    assert batch.candidate_ids.tolist() == [7, 8, 4]
    assert batch.actions.tolist() == [[1, 3, 0, 0], [0, 0, 0, 0]]
    assert batch.timestamps.tolist() == [[0, 2, 2, 2], [0, 0, 0, 0]]
    items = torch.tensor([[1, 2, 7, 8], [3, 4, 0, 0]])
    assert torch.equal(batch.item_embeddings, emb.embed_items(items))
    assert torch.equal(batch.category_embeddings, emb.embed_categories(items % 3))
    assert torch.equal(batch.user_embeddings, emb.embed_users(torch.tensor([1, 0])))
    assert emb.embed_candidates(batch.candidate_ids).shape == (3, 4)
    with pytest.raises(ValueError, match="pairs"):
        model._prepare_batch_inputs(ids, torch.arange(9), [0, 5], [2], (9,))


@pytest.mark.l1
def test_scatter_candidates_only(hstu, monkeypatch):
    from vllm_gr.v1.attention.backends import hstu_attn

    model = _model(hstu)
    model.model_config = NS(dtype=torch.float16)
    model._embedding_collection = hstu.HSTUEmbedding(model.config)
    context = NS(attn_metadata={})
    monkeypatch.setattr(hstu, "get_forward_context", lambda: context)
    ids = torch.tensor([1, 11, 2, 13, 7, 8, 3, 10, 4, 0])
    blank = model(ids, torch.arange(10))
    assert blank.shape == (10, 1) and blank.dtype == torch.float16 and blank.count_nonzero() == 0
    state = hstu_attn.build_hstu_ranking_metadata(
        torch.tensor([0, 6, 9]), torch.tensor([2, 1]), (9, 12), 1, ids.device
    )
    meta = NS()
    hstu_attn.attach_hstu_ranking_metadata(meta, state)
    context.attn_metadata = {"layer": meta}
    model.model = Mock(return_value=torch.zeros(3, 2))
    model._dense_module = Mock(return_value=torch.tensor([[0.25], [0.5], [0.75]]))
    result = model(ids, torch.arange(10))
    assert result.flatten().tolist() == [0, 0, 0, 0, 0.25, 0.5, 0, 0, 0.75, 0]
    assert model.compute_logits(result) is result


# Per-layer tensors of the MLCommons checkpoint that `HSTUForCausalLM` does
# not declare: the model keeps the bias of the fused UVQK projection only, so
# every other norm and projection bias in the checkpoint has no target.  The
# contextual projection is a `ReplicatedLinear` without bias, so a checkpoint
# that carries `_batched_contextual_linear_bias` has no destination for it
# either.  They are reviewed, and reported rather than silently dropped, by the
# test below.
_CHECKPOINT_ONLY = (
    "_input_layernorm.bias",
    "_linear_proj.bias",
    "_output_layernorm.bias",
)
_CHECKPOINT_ONLY_NAMES = ("model._input_preprocessor._batched_contextual_linear.bias",)


def _load_tp1_model(hstu, config, monkeypatch):
    """Build the real HSTU module for one tensor-parallel rank on the host."""
    monkeypatch.setattr(hstu, "current_platform", NS(device_type="cuda"))
    monkeypatch.setattr(hstu, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(hstu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(hstu, "get_model_attention_backend", lambda _config: object())

    class Attention:
        def __init__(self, *args, **kwargs):
            del args, kwargs

    monkeypatch.setattr(hstu, "Attention", Attention)
    vllm_config = NS(model_config=NS(hf_config=config, dtype=torch.bfloat16))
    # vLLM builds modules under the model dtype: dropout the fp32 default so
    # plain `torch.nn` submodules (the three lookup tables) match the rest.
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        return hstu.HSTUForCausalLM(vllm_config=vllm_config)
    finally:
        torch.set_default_dtype(previous)


@pytest.mark.l3
@pytest.mark.gpu_test
@pytest.mark.npu_test
@pytest.mark.timeout(600)
def test_real_weight_load_tp1(monkeypatch):
    """Load one converted directory into a TP=1 model and compare every tensor.

    Set ``HSTU_MODEL_PATH`` to the directory ``convert_hstu.py`` wrote.  The
    model is built for a single tensor-parallel rank, so the merged U/V/Q/K
    projection must reach its four contiguous row blocks unchanged and the
    three lookup tables must land verbatim.
    """
    model_dir = os.getenv("HSTU_MODEL_PATH")
    if not model_dir:
        pytest.skip("set HSTU_MODEL_PATH to a converted HSTU directory")
    hstu = pytest.importorskip("vllm_gr.models.model.hstu")

    config = hstu.HSTUConfig.from_pretrained(model_dir)
    assert not config.use_random_model, "loading a dummy-initialised model proves nothing"
    weights = load_file(os.path.join(model_dir, "model.safetensors"))
    model = _load_tp1_model(hstu, config, monkeypatch)

    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    missing = set(parameters) - set(weights)
    assert not missing, f"converted checkpoint misses {sorted(missing)}"
    unexpected = set(weights) - set(parameters) - set(buffers)
    unreviewed = sorted(
        name
        for name in unexpected
        if name not in _CHECKPOINT_ONLY_NAMES
        and not (name.startswith("model.layers.") and name.endswith(_CHECKPOINT_ONLY))
    )
    assert not unreviewed, f"converted checkpoint has model-external tensors {unreviewed}"

    dtype = next(iter(parameters.values())).dtype
    assert dtype == torch.bfloat16, f"model dtype is {dtype}"
    for name, value in weights.items():
        if name in parameters:
            assert parameters[name].shape == value.shape, f"{name} shape mismatch"

    loaded = model.load_weights(weights.items())
    # Every parameter is loaded; the reviewed checkpoint-only tensors are the
    # ones the loader must report as having no destination.
    assert loaded == set(parameters), "load_weights skipped: " + str(
        sorted(set(parameters) - (loaded or set()))
    )

    # Values match after the loader's cast into the model dtype.
    for name, parameter in parameters.items():
        expected = weights[name].to(parameter.dtype)
        torch.testing.assert_close(parameter.detach(), expected, rtol=0, atol=0)
    for table in ("item", "user", "category"):
        key = f"_embedding_collection._{table}_embedding.weight"
        assert key in weights
        target = parameters[key]
        assert torch.equal(target.detach(), weights[key].to(target.dtype))

    # U, V, Q, K are one merged projection and one row range each at TP=1; the
    # loader must not permute them, so the parameter keeps the checkpoint rows.
    for layer in range(config.num_hidden_layers):
        key = f"model.layers.{layer}._linear_uvqk.weight"
        assert torch.equal(parameters[key].detach(), weights[key].to(dtype))
        assert weights[key].shape[0] == 4 * config.head_dim * config.num_attention_heads
