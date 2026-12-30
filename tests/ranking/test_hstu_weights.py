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
from vllm_gr.models.model import hstu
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


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_strided_weight_validation_uses_bounded_chunks(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    limit = 32
    monkeypatch.setattr(hstu, "_WEIGHT_CHUNK_ELEMENTS", limit)
    weight = torch.linspace(-0.25, 0.25, 7 * 19, dtype=torch.float32).view(7, 19).t()
    assert not weight.is_contiguous() and weight.numel() > limit
    target = torch.empty(weight.shape, dtype=dtype)
    checked: list[int] = []
    isfinite = torch.isfinite

    def record_isfinite(chunk: torch.Tensor) -> torch.Tensor:
        checked.append(chunk.numel())
        assert chunk.dtype == dtype
        storage = chunk.untyped_storage()
        if dtype == weight.dtype:
            # Flattening the transposed table would allocate new storage.
            assert storage.data_ptr() == weight.untyped_storage().data_ptr()
        else:
            # Small slices of a full-table cast would still share its allocation.
            assert storage.nbytes() <= limit * chunk.element_size()
        return isfinite(chunk)

    monkeypatch.setattr(torch, "isfinite", record_isfinite)
    hstu._copy_float_weight(target, weight, "_embedding_collection._item_embedding.weight")
    assert sum(checked) == weight.numel()
    assert max(checked) <= limit
    assert torch.equal(target, weight.to(dtype))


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


@pytest.mark.parametrize(
    ("dtype", "value"),
    [
        (torch.float16, 70000.0),
        (torch.float16, float("nan")),
        (torch.float16, float("inf")),
        (torch.float16, float("-inf")),
        (torch.bfloat16, float("nan")),
        (torch.bfloat16, float("inf")),
        (torch.bfloat16, float("-inf")),
    ],
)
def test_nonfinite_item_weight_after_cast_rejects_load_and_allows_retry(
    tiny_hstu_config: HSTUConfig,
    hstu_checkpoint: dict[str, torch.Tensor],
    dtype: torch.dtype,
    value: float,
) -> None:
    _check_item_weight_rejection_and_retry(tiny_hstu_config, hstu_checkpoint, dtype, value, (0, 0))


def test_float16_overflow_in_final_item_chunk_rejects_load_and_allows_retry(
    tiny_hstu_config: HSTUConfig,
    hstu_checkpoint: dict[str, torch.Tensor],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(hstu, "_WEIGHT_CHUNK_ELEMENTS", 32)
    item = hstu_checkpoint["_embedding_collection._item_embedding.weight"]
    assert item.numel() > hstu._WEIGHT_CHUNK_ELEMENTS
    _check_item_weight_rejection_and_retry(
        tiny_hstu_config, hstu_checkpoint, torch.float16, 70000.0, (-1, -1)
    )


def _check_item_weight_rejection_and_retry(
    tiny_hstu_config: HSTUConfig,
    hstu_checkpoint: dict[str, torch.Tensor],
    dtype: torch.dtype,
    value: float,
    index: tuple[int, int],
) -> None:
    model = HSTUForCausalLM(tiny_hstu_config).to(dtype=dtype)
    key = "_embedding_collection._item_embedding.weight"
    invalid = hstu_checkpoint.copy()
    invalid[key] = hstu_checkpoint[key].to(dtype=torch.float32, copy=True)
    invalid[key][index] = value

    with pytest.raises(ValueError, match="finite") as exc:
        model.load_weights(invalid.items())
    assert key in str(exc.value)
    assert str(dtype) in str(exc.value)
    assert model.provider is None

    model.load_weights(hstu_checkpoint.items())
    assert isinstance(model.provider, LocalHSTUEmbeddingProvider)
    assert torch.equal(model.provider.tables["item"], hstu_checkpoint[key].to(dtype))


def test_bfloat16_accepts_finite_item_weight_outside_float16_range(
    tiny_hstu_config: HSTUConfig, hstu_checkpoint: dict[str, torch.Tensor]
) -> None:
    model = HSTUForCausalLM(tiny_hstu_config).to(dtype=torch.bfloat16)
    key = "_embedding_collection._item_embedding.weight"
    hstu_checkpoint[key] = hstu_checkpoint[key].float()
    hstu_checkpoint[key][0, 0] = 70000.0
    model.load_weights(hstu_checkpoint.items())
    assert isinstance(model.provider, LocalHSTUEmbeddingProvider)
    actual = model.provider.tables["item"][0, 0]
    assert torch.isfinite(actual)
    assert actual == torch.tensor(70000.0, dtype=torch.bfloat16)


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
