# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Check name, layout and file conversion independently of the vendor runtimes."""

import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from tools.model_converters import convert_hstu as converter

pytestmark = pytest.mark.cpu_test
ROOT = "_hstu_transducer."
LAYER = ROOT + "_stu_module._stu_layers.3."


@pytest.mark.l1
@pytest.mark.parametrize(
    ("source", "target", "transform"),
    [
        (LAYER + "_uvqk_weight", "model.layers.3._linear_uvqk.weight", "transpose"),
        (LAYER + "_output_weight", "model.layers.3._linear_proj.weight", "transpose"),
        (LAYER + "_uvqk_beta", "model.layers.3._linear_uvqk.bias", "vector"),
        (LAYER + "_input_norm_weight", "model.layers.3._input_layernorm.weight", "vector"),
        (LAYER + "_output_norm_bias", "model.layers.3._output_layernorm.bias", "vector"),
        (
            ROOT + "_input_preprocessor._batched_contextual_linear_weights",
            "model._input_preprocessor._batched_contextual_linear.weight",
            "squeeze",
        ),
        (
            ROOT + "_input_preprocessor._batched_contextual_linear_bias",
            "model._input_preprocessor._batched_contextual_linear.bias",
            "squeeze_bias",
        ),
        (ROOT + "_positional_encoder.w", "model._positional_encoder.w", "copy"),
        (ROOT + "_output_postprocessor.w", "model._output_postprocessor.w", "copy"),
        ("_item_embedding_mlp.0.weight", "_dense_module._item_embedding_mlp.0.weight", "copy"),
        ("_multitask_module.w", "_dense_module._multitask_module.w", "copy"),
        *[
            (f"_{t}_embedding.weight", f"_embedding_collection._{t}_embedding.weight", "copy")
            for t in ("item", "user", "category")
        ],
    ],
)
def test_convert_entry(source: str, target: str, transform: str) -> None:
    x = torch.arange(6.0, requires_grad=True)
    matrix = x.view(2, 3)
    tensor, expected = {
        "transpose": (matrix, matrix.T),
        "vector": (x, x),
        "copy": (matrix, matrix),
        "squeeze": (matrix[None], matrix),
        "squeeze_bias": (x[None], x),
    }[transform]
    converted = converter.convert_dense_dict({source: tensor})
    assert set(converted) == {target}
    actual = converted[target]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.is_contiguous() and not actual.requires_grad
    assert actual.data_ptr() != tensor.data_ptr()


@pytest.mark.l1
@pytest.mark.parametrize(
    ("keys", "error"),
    [
        (["other"], "unrecognised"),
        ([LAYER + "_mystery_weight"], "unknown STU"),
        ([LAYER + "_uvqk_beta", LAYER + "_uvqk_bias"], "maps two tensors"),
    ],
)
def test_bad_names(keys, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        converter.convert_dense_dict(dict.fromkeys(keys, torch.zeros(1)))


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, checkpoint: dict) -> Path:
    src, dst = tmp_path / "ckpt.pt", tmp_path / "converted"
    torch.save(checkpoint, src)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "convert_hstu",
            "--checkpoint",
            str(src),
            "--output-dir",
            str(dst),
            "--item-vocab-size",
            "13",
            "--user-vocab-size",
            "7",
            "--category-vocab-size",
            "3",
            "--max-seq-len",
            "64",
        ],
    )
    converter.main()
    return dst


@pytest.mark.l2
@pytest.mark.parametrize("count", [None, -1, 85, 87])
def test_checkpoint_validation(tmp_path, monkeypatch, count) -> None:
    data = {} if count is None else {"dense_dict": [] if count < 0 else dict.fromkeys(range(count))}
    with pytest.raises(ValueError, match="dense_dict" if count in (None, -1) else "expected 86"):
        _run(tmp_path, monkeypatch, data)
    assert not (tmp_path / "converted").exists()


@pytest.mark.l2
def test_conversion_artifacts(tmp_path, monkeypatch) -> None:
    # Synthetic keys exercise file IO and initialization only, not model completeness.
    dense = {ROOT + f"_positional_encoder.w{i}": torch.tensor([i]) for i in range(86)}
    path = _run(tmp_path, monkeypatch, {"dense_dict": dense})
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    assert config["model_type"] == "hstu" and config["architectures"] == ["HSTUForCausalLM"]
    assert config["max_seq_len"] == 64 and config["vocab_size"] == 45
    assert not config["use_random_model"] and config["torch_dtype"] == "bfloat16"
    assert [
        config[k] for k in ("hidden_size", "num_hidden_layers", "num_attention_heads", "head_dim")
    ] == [512, 5, 4, 128]
    weights = load_file(path / "model.safetensors")
    assert len(weights) == 89
    for i in range(86):
        assert weights[f"model._positional_encoder.w{i}"].item() == i
    _run(tmp_path, monkeypatch, {"dense_dict": dense})
    second = load_file(path / "model.safetensors")
    for table, size in (("item", 13), ("user", 7), ("category", 3)):
        key = f"_embedding_collection._{table}_embedding.weight"
        assert weights[key].shape == (size, 512)
        assert torch.equal(weights[key], second[key])
        assert weights[key].std().item() == pytest.approx(0.02, abs=0.002)
