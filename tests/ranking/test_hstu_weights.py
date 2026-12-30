# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disallow_untyped_decorators=False

"""Stream converted HSTU tensors into final storage and reject incomplete checkpoints."""

from dataclasses import replace

import pytest
import torch

from vllm_gr.models.adapters.hstu import HSTUFeatures, HSTUInputAdapter
from vllm_gr.models.config.hstu import HSTUConfig
from vllm_gr.models.embedding.hstu import LocalHSTUEmbeddingProvider
from vllm_gr.models.model.hstu import HSTUForCausalLM, _repack_stu_output_weight
from vllm_gr.ranking.contracts import RankingRequest

pytestmark = [pytest.mark.cpu_test, pytest.mark.l2]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_meta_load_binds_existing_tables_and_preserves_uvqk_order(
    tiny_hstu_config: HSTUConfig, hstu_checkpoint: dict[str, torch.Tensor], dtype: torch.dtype
) -> None:
    with torch.device("meta"):
        model = HSTUForCausalLM(tiny_hstu_config)
    model.to_empty(device="cpu").to(dtype=dtype)
    loaded = model.load_weights(iter(hstu_checkpoint.items()))
    state = model.state_dict()
    assert loaded == set(state)
    for name, tensor in hstu_checkpoint.items():
        target = state[name.replace("_dense_module.", "model._prediction_head.")]
        assert torch.equal(target, tensor.to(target.dtype))
    assert isinstance(model.provider, LocalHSTUEmbeddingProvider)
    for table in ("item", "user", "category"):
        key = f"_embedding_collection._{table}_embedding.weight"
        assert model.provider.tables[table].data_ptr() == state[key].data_ptr()
    assert state["model.layers.0._linear_uvqk.weight"].shape == (4 * 2 * 64, 16)


@pytest.mark.parametrize("table", ["item", "user", "category"])
def test_missing_table_prevents_publication(
    tiny_hstu_config: HSTUConfig, hstu_checkpoint: dict[str, torch.Tensor], table: str
) -> None:
    model = HSTUForCausalLM(tiny_hstu_config)
    model.load_weights(hstu_checkpoint.items())
    del hstu_checkpoint[f"_embedding_collection._{table}_embedding.weight"]
    with pytest.raises(ValueError, match=f"missing HSTU.*{table}"):
        model.load_weights(hstu_checkpoint.items())
    assert model.provider is None


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("model.layers.0._linear_uvqk.weight", torch.zeros(511, 16), "expected shape"),
        ("model.layers.0._linear_uvqk.weight", torch.zeros(512, 15), "expected shape"),
        ("model.layers.0._linear_uvqk.bias", torch.zeros(513), "expected shape"),
        ("model.layers.0._linear_proj.weight", torch.zeros(16, 385), "expected shape"),
        ("_embedding_collection._item_embedding.weight", torch.zeros(65, 4), "expected shape"),
        (
            "_embedding_collection._item_embedding.weight",
            torch.zeros(64, 4, dtype=torch.long),
            "floating",
        ),
        (
            "model._input_preprocessor._action_encoder._combined_action_weights",
            torch.tensor([1, 2, 8]),
            "action_weights",
        ),
        ("model._output_postprocessor._period_units", torch.tensor([[0, 1]]), "positive integers"),
        (
            "model._output_postprocessor._units_per_period",
            torch.tensor([[1.0, 2.5]]),
            "positive integers",
        ),
        ("unknown", torch.ones(2), "unknown"),
    ],
)
def test_bad_weight_rejected_before_provider_binding(
    tiny_hstu_config: HSTUConfig, key: str, value: torch.Tensor, match: str
) -> None:
    model = HSTUForCausalLM(tiny_hstu_config)
    with pytest.raises(ValueError, match=match):
        model.load_weights([(key, value)])
    assert model.provider is None


def test_duplicate_checkpoint_aliases_cannot_overwrite_tensors(
    tiny_hstu_config: HSTUConfig, hstu_checkpoint: dict[str, torch.Tensor]
) -> None:
    model = HSTUForCausalLM(tiny_hstu_config)
    key = "_dense_module._item_embedding_mlp.0.weight"
    hstu_checkpoint[key.replace("_dense_module.", "model._prediction_head.")] = hstu_checkpoint[key]
    with pytest.raises(ValueError, match="duplicate"):
        model.load_weights(hstu_checkpoint.items())


def test_random_model_does_not_bypass_missing_weights(tiny_hstu_config: HSTUConfig) -> None:
    tiny_hstu_config.use_random_model = True
    with pytest.raises(ValueError, match="use_random_model"):
        HSTUForCausalLM(tiny_hstu_config).load_weights([])


def test_missing_ids_never_wrap_to_valid_rows(
    tiny_hstu_config: HSTUConfig, hstu_checkpoint: dict[str, torch.Tensor]
) -> None:
    model = HSTUForCausalLM(tiny_hstu_config)
    model.load_weights(hstu_checkpoint.items())
    inputs = (
        HSTUInputAdapter(tiny_hstu_config)
        .prepare(
            [
                RankingRequest("A", HSTUFeatures(uid=1, history=[]), [1]),
            ]
        )
        .inputs
    )
    assert model.provider is not None
    for bad in [replace(inputs, item_ids=(-1,)), replace(inputs, user_ids=(16,))]:
        with pytest.raises(ValueError, match="outside"):
            model.provider.lookup(bad)


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_projection_layouts(tp: int) -> None:
    weight = torch.arange(24.0).view(2, 12)
    expected = weight.view(2, 3, tp, -1).transpose(1, 2).reshape(2, 12)
    assert torch.equal(_repack_stu_output_weight(weight, tp), expected)


@pytest.mark.parametrize("width", range(13, 18))
def test_repack_stu_output_weight_rejects_non_divisible_width(width: int) -> None:
    with pytest.raises(ValueError, match="input width divisible"):
        _repack_stu_output_weight(torch.zeros(2, width), tp_size=2)
