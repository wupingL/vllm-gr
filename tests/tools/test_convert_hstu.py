# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Check name, layout and file conversion independently of the vendor runtimes."""

import hashlib
import json
import math
import os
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
            "squeeze_transpose",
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
        "squeeze_transpose": (matrix[None], matrix.T),
        "squeeze_bias": (x[None], x),
    }[transform]
    converted = converter.convert_dense_dict({source: tensor})
    assert set(converted) == {target}
    actual = converted[target]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.is_contiguous() and not actual.requires_grad
    assert actual.data_ptr() != tensor.data_ptr()


@pytest.mark.l1
def test_contextual_projection_matches_reference() -> None:
    """Conversion keeps the MLCommons projection ``x @ W + b``.

    torchrec stores the batched contextual weight as [1, in, out] and the
    reference preprocessor computes ``x @ W + b``, while ``ReplicatedLinear``
    computes ``x @ weight.T + b``.  The user and hidden widths are both 512,
    so a shape check passes even when the projection is transposed; a
    non-symmetric weight is what makes the two layouts differ.
    """
    generator = torch.Generator().manual_seed(0)
    width = 512
    weight = torch.randn(width, width, generator=generator)
    bias = torch.randn(width, generator=generator)
    assert not torch.equal(weight, weight.T), "the weight must be non-symmetric"

    converted = converter.convert_dense_dict(
        {
            ROOT + "_input_preprocessor._batched_contextual_linear_weights": weight[None],
            ROOT + "_input_preprocessor._batched_contextual_linear_bias": bias[None],
        }
    )
    name = "model._input_preprocessor._batched_contextual_linear"
    converted_weight = converted[name + ".weight"]
    converted_bias = converted[name + ".bias"]
    # The layout rewrite is exact; only the matmul below needs a tolerance.
    torch.testing.assert_close(converted_weight, weight.T, rtol=0, atol=0)
    torch.testing.assert_close(converted_bias, bias, rtol=0, atol=0)

    x = torch.randn(3, width, generator=generator)
    expected = x @ weight + bias
    actual = torch.nn.functional.linear(x, converted_weight, converted_bias)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    # The untransposed layout is what this guard has to keep failing.
    untransposed = torch.nn.functional.linear(x, weight, bias)
    assert not torch.allclose(untransposed, expected)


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


def _run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    checkpoint: dict,
    *,
    item: int = 13,
    user: int = 7,
    category: int = 3,
    max_seq_len: int = 64,
    name: str = "ckpt.pt",
    out: str = "converted",
) -> Path:
    src, dst = tmp_path / name, tmp_path / out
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
            str(item),
            "--user-vocab-size",
            str(user),
            "--category-vocab-size",
            str(category),
            "--max-seq-len",
            str(max_seq_len),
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


# ---------------------------------------------------------------------------
# P0-01: the whole dense checkpoint, against an independently written map.
#
# The geometry below is the one `convert_hstu.main` writes into `config.json`
# (hidden 512, 5 layers, 4 heads of 128, preprocessor 256, 5 action slots of 8,
# 8192 position buckets, 2049 time buckets, one task).  Sizes come from the
# model definition, not from the converter, so a geometry change shows up here.
#
# torchrec stores a bias for every projection and normalisation, while
# `HSTUForCausalLM` declares only the biases it feeds to the kernel.  Those
# checkpoint-only tensors are listed too: they are part of the 86 tensors the
# converter must accept, and `test_real_weight_load_tp1` is what proves the
# converted name set the model actually consumes.
_HIDDEN = 512
_HEADS = 4
_HEAD_DIM = 128
_LINEAR_DIM = _HEADS * _HEAD_DIM
_LAYERS = 5
_PREPROCESSOR = 256
_ACTION_SLOTS = 5
_ACTION_DIM = 8
_ACTION_FLAT = _ACTION_SLOTS * _ACTION_DIM
_POSITION_BUCKETS = 8192
_TIME_BUCKETS = 2048 + 1
_PRE = ROOT + "_input_preprocessor."
_TABLES = ("item", "user", "category")
_DENSE_TENSORS = 86
# Per-layer norm and projection biases: the checkpoint carries them, the model
# declares no such parameter, so a converted directory is three tensors wider
# per layer than the model needs.
_CHECKPOINT_ONLY_BIASES = ("_input_layernorm.bias", "_linear_proj.bias", "_output_layernorm.bias")
_CHECKPOINT_ONLY = 15


def _mlp(
    source: str,
    target: str,
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    *,
    output_norm: bool = True,
) -> list[tuple[str, str, str, tuple[int, ...]]]:
    """One torchrec SwishLayerNormMLP: projection, norm, projection, norm."""
    entries = [
        (source + "0.weight", target + "0.weight", "copy", (hidden_dim, input_dim)),
        (source + "0.bias", target + "0.bias", "copy", (hidden_dim,)),
        (source + "1.weight", target + "1.weight", "copy", (hidden_dim,)),
        (source + "1.bias", target + "1.bias", "copy", (hidden_dim,)),
        (source + "2.weight", target + "2.weight", "copy", (output_dim, hidden_dim)),
        (source + "2.bias", target + "2.bias", "copy", (output_dim,)),
    ]
    if output_norm:
        entries += [
            (source + "3.weight", target + "3.weight", "copy", (output_dim,)),
            (source + "3.bias", target + "3.bias", "copy", (output_dim,)),
        ]
    return entries


def _dense_schema() -> list[tuple[str, str, str, tuple[int, ...]]]:
    """Every dense tensor of the MLCommons HSTU model and its converted name.

    Written from the checkpoint schema and the model geometry: the STU layers
    move under ``model.layers.<i>`` and swap ``_uvqk``/``_output`` for
    ``_linear_uvqk``/``_linear_proj``, the batched contextual linear loses its
    leading batch dimension and is transposed to [out, in], and the two dense
    heads move under ``_dense_module``.  Everything else only gains a
    ``model.`` prefix.
    """
    entries: list[tuple[str, str, str, tuple[int, ...]]] = [
        *_mlp(
            _PRE + "_content_embedding_mlp.",
            "model._input_preprocessor._content_embedding_mlp.",
            _HIDDEN,
            _PREPROCESSOR,
            _HIDDEN,
        ),
        *_mlp(
            _PRE + "_additional_embedding_mlp.",
            "model._input_preprocessor._additional_embedding_mlp.",
            _HIDDEN,
            _PREPROCESSOR,
            _HIDDEN,
        ),
        *_mlp(
            _PRE + "_action_embedding_mlp.",
            "model._input_preprocessor._action_embedding_mlp.",
            _ACTION_FLAT,
            _PREPROCESSOR,
            _HIDDEN,
        ),
        (
            _PRE + "_action_encoder._action_embedding_table",
            "model._input_preprocessor._action_encoder._action_embedding_table",
            "copy",
            (_ACTION_SLOTS, _ACTION_DIM),
        ),
        (
            _PRE + "_action_encoder._target_action_embedding_table",
            "model._input_preprocessor._action_encoder._target_action_embedding_table",
            "copy",
            (1, _ACTION_FLAT),
        ),
        (
            _PRE + "_batched_contextual_linear_weights",
            "model._input_preprocessor._batched_contextual_linear.weight",
            "squeeze_transpose",
            (1, _HIDDEN, _HIDDEN),
        ),
        (
            ROOT + "_positional_encoder._position_embeddings_weight",
            "model._positional_encoder._position_embeddings_weight",
            "copy",
            (_POSITION_BUCKETS, _HIDDEN),
        ),
        (
            ROOT + "_positional_encoder._timestamp_embeddings_weight",
            "model._positional_encoder._timestamp_embeddings_weight",
            "copy",
            (_TIME_BUCKETS, _HIDDEN),
        ),
        (
            ROOT + "_output_postprocessor._time_feature_combiner.weight",
            "model._output_postprocessor._time_feature_combiner.weight",
            "copy",
            (_HIDDEN, _HIDDEN + 4),
        ),
        (
            ROOT + "_output_postprocessor._time_feature_combiner.bias",
            "model._output_postprocessor._time_feature_combiner.bias",
            "copy",
            (_HIDDEN,),
        ),
        (
            ROOT + "_output_postprocessor._layer_norm.weight",
            "model._output_postprocessor._layer_norm.weight",
            "copy",
            (_HIDDEN,),
        ),
    ]
    for layer in range(_LAYERS):
        source = f"{ROOT}_stu_module._stu_layers.{layer}."
        target = f"model.layers.{layer}."
        entries += [
            (
                source + "_input_norm_weight",
                target + "_input_layernorm.weight",
                "copy",
                (_HIDDEN,),
            ),
            (source + "_input_norm_bias", target + "_input_layernorm.bias", "copy", (_HIDDEN,)),
            (
                source + "_uvqk_weight",
                target + "_linear_uvqk.weight",
                "transpose",
                (_HIDDEN, 4 * _LINEAR_DIM),
            ),
            (source + "_uvqk_beta", target + "_linear_uvqk.bias", "copy", (4 * _LINEAR_DIM,)),
            (
                source + "_output_weight",
                target + "_linear_proj.weight",
                "transpose",
                (3 * _LINEAR_DIM, _HIDDEN),
            ),
            (source + "_output_bias", target + "_linear_proj.bias", "copy", (_HIDDEN,)),
            (
                source + "_output_norm_weight",
                target + "_output_layernorm.weight",
                "copy",
                (_LINEAR_DIM,),
            ),
            (
                source + "_output_norm_bias",
                target + "_output_layernorm.bias",
                "copy",
                (_LINEAR_DIM,),
            ),
        ]
    entries += [
        *_mlp(
            "_item_embedding_mlp.",
            "_dense_module._item_embedding_mlp.",
            2 * _HIDDEN,
            _HIDDEN,
            _HIDDEN,
        ),
        *_mlp(
            "_multitask_module._prediction_module.",
            "_dense_module._multitask_module._prediction_module.",
            _HIDDEN,
            _HIDDEN,
            1,
            output_norm=False,
        ),
    ]
    return entries


def _inverse(tensor: torch.Tensor, transform: str) -> torch.Tensor:
    """Undo one checkpoint layout rewrite without calling the converter."""
    if transform == "transpose":
        return tensor.T
    if transform == "squeeze_transpose":
        return tensor.squeeze(0).T
    assert transform == "copy", transform
    return tensor


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _real_dense_checkpoint() -> Path | None:
    """A trusted MLCommons ``non_sparse.ckpt`` when the host provides one."""
    for variable in ("HSTU_DENSE_CHECKPOINT", "HSTU_CHECKPOINT"):
        value = os.getenv(variable)
        if value:
            return Path(value)
    return None


@pytest.mark.l3
def test_real_checkpoint_conversion(tmp_path, monkeypatch, capsys) -> None:
    """Convert the full dense checkpoint and trace every tensor back.

    Without a trusted checkpoint this synthesizes the complete 86-tensor
    inventory with the real shapes and a distinct value per tensor.  Set
    ``HSTU_DENSE_CHECKPOINT`` to the downloaded ``non_sparse.ckpt`` to run the
    same traceability check on the real values instead.
    """
    schema = _dense_schema()
    sources = [entry[0] for entry in schema]
    assert len(set(sources)) == len(sources)
    assert len(schema) == _DENSE_TENSORS, "the checkpoint holds 86 dense tensors"
    assert len({target for _source, target, _t, _shape in schema}) == _DENSE_TENSORS

    real = _real_dense_checkpoint()
    if real is None:
        dense = {
            source: torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape) * (index + 2)
            for index, (source, _target, _transform, shape) in enumerate(schema)
        }
        origin = "synthetic"
    else:
        checkpoint = torch.load(real, map_location="cpu", weights_only=False)
        dense = checkpoint["dense_dict"]
        origin = str(real.resolve())
        assert not set(schema) - set(dense), "schema tensor missing from the checkpoint"

    path = _run(tmp_path, monkeypatch, {"dense_dict": dense}, name="non_sparse.pt")
    printed = capsys.readouterr().out.split()
    assert printed[1] == str(_DENSE_TENSORS + 3)

    weights = load_file(path / "model.safetensors")
    expected = {target for _source, target, _transform, _shape in schema}
    tables = {f"_embedding_collection._{table}_embedding.weight" for table in _TABLES}
    assert len(weights) == _DENSE_TENSORS + 3 == len(expected) + 3
    if real is None:
        assert set(weights) == expected | tables

    checked = []
    for source, target, transform, shape in schema:
        if source not in dense:
            continue
        checked.append(source)
        assert dense[source].shape == shape
        expected_value = _inverse(dense[source], transform)
        assert weights[target].shape == expected_value.shape
        assert weights[target].dtype == dense[source].dtype
        torch.testing.assert_close(weights[target], expected_value, rtol=0, atol=0)
    if real is None:
        assert len(checked) == _DENSE_TENSORS

    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    assert config["architectures"] == ["HSTUForCausalLM"] and config["model_type"] == "hstu"
    assert not config["use_random_model"] and config["torch_dtype"] == "bfloat16"
    assert config["max_seq_len"] == 64 and config["num_position_buckets"] == _POSITION_BUCKETS
    assert config["num_time_buckets"] == _TIME_BUCKETS - 1
    assert config["contextual_seq_len"] == 1 and config["action_embedding_dim"] == _ACTION_DIM
    assert config["action_weights"] == [1, 2, 4, 8, 16]
    assert config["vocab_size"] == 13 + 32
    assert [
        config[key]
        for key in ("hidden_size", "num_hidden_layers", "num_attention_heads", "head_dim")
    ] == [_HIDDEN, _LAYERS, _HEADS, _HEAD_DIM]
    table_configs = config["task_config"]["embedding_configs"]
    assert [(t["table_name"], t["vocab_size"], t["dim"]) for t in table_configs] == [
        ("item", 13, _HIDDEN),
        ("user", 7, _HIDDEN),
        ("category", 3, _HIDDEN),
    ]

    # The three lookup tables are absent from the checkpoint, so the converter
    # generates them: record where each table came from and prove the values
    # are a deterministic function of the documented seed and deviation.  The
    # checkpoint-only biases are recorded as well, so the difference between
    # the converted key set and the model parameter set stays visible.
    checkpoint_only = sorted(
        target
        for _source, target, _t, _shape in schema
        if target.startswith("model.layers.") and target.endswith(_CHECKPOINT_ONLY_BIASES)
    )
    provenance = {
        "checkpoint": {
            "path": origin,
            "sha256": _digest(tmp_path / "non_sparse.pt") if real is None else _digest(real),
            "tensors": _DENSE_TENSORS,
            "tables_present": sorted(name for name in dense if "_embedding.weight" in name),
        },
        "outputs": {name: _digest(path / name) for name in ("config.json", "model.safetensors")},
        "conversion": {
            "item_vocab_size": 13,
            "user_vocab_size": 7,
            "category_vocab_size": 3,
            "max_seq_len": 64,
            "action_weights": [1, 2, 4, 8, 16],
            "source": "synthetic" if real is None else origin,
        },
        "tables": {table: {"source": "generated", "seed": 0, "std": 0.02} for table in _TABLES},
        "loaded": len(weights),
        "checked": len(checked),
        "checkpoint_only": checkpoint_only,
        "unmatched_sources": sorted(set(dense) - set(schema)),
    }
    for digest in (provenance["checkpoint"]["sha256"], *provenance["outputs"].values()):
        assert len(digest) == 64 and int(digest, 16) >= 0
    if real is None:
        assert provenance["checkpoint"]["tables_present"] == []
    assert len(checkpoint_only) == _CHECKPOINT_ONLY

    second = _run(
        tmp_path, monkeypatch, {"dense_dict": dense}, name="second.pt", out="converted-second"
    )
    repeated = load_file(second / "model.safetensors")
    for table, size in (("item", 13), ("user", 7), ("category", 3)):
        key = f"_embedding_collection._{table}_embedding.weight"
        assert weights[key].shape == (size, _HIDDEN)
        assert torch.equal(weights[key], repeated[key])
        assert weights[key].std().item() == pytest.approx(0.02, abs=0.002)

    (path / "conversion_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    recorded = json.loads((path / "conversion_provenance.json").read_text(encoding="utf-8"))
    assert recorded["outputs"]["model.safetensors"] == _digest(path / "model.safetensors")


# ---------------------------------------------------------------------------
# Conversion risks that are cheap to keep: a trained table is replaced, the
# 86-tensor count alone is not a completeness proof, and a degenerate table
# size survives conversion but cannot become a model.
_PLACEHOLDERS = 86


def _placeholder_dense(count: int = _PLACEHOLDERS) -> dict:
    return {ROOT + f"_positional_encoder.w{i}": torch.tensor([float(i)]) for i in range(count)}


@pytest.mark.l2
def test_trained_embedding_tables_are_rebuilt(tmp_path, monkeypatch) -> None:
    """CVT-11: a checkpoint that already carries a lookup table loses it.

    The converter always regenerates the item, user and category tables, so a
    trained item table is overwritten and the output holds 88 tensors instead
    of 89.  The provenance record is what makes the substitution visible.
    """
    dense = _placeholder_dense(_PLACEHOLDERS - 1)
    trained = torch.full((13, 512), 0.5)
    dense["_item_embedding.weight"] = trained
    assert len(dense) == _PLACEHOLDERS

    path = _run(tmp_path, monkeypatch, {"dense_dict": dense})
    weights = load_file(path / "model.safetensors")
    key = "_embedding_collection._item_embedding.weight"
    assert len(weights) == _PLACEHOLDERS + 2, (
        "the two missing tables are added, the item one is not"
    )
    assert weights[key].shape == (13, 512)
    assert not torch.equal(weights[key], trained), "the trained table was preserved"
    assert weights[key].std().item() == pytest.approx(0.02, abs=0.002)


@pytest.mark.l2
def test_count_only_validation_accepts_wrong_keys(tmp_path, monkeypatch) -> None:
    """CVT-12: 86 tensors is not proof of completeness.

    A stray STU layer index passes the count check and is written to a layer
    the model does not have, so the converted file covers none of the five
    declared layers.  Only a key-set diff against the model catches this.
    """
    dense = _placeholder_dense(_PLACEHOLDERS - 1)
    dense[ROOT + "_stu_module._stu_layers.9._uvqk_weight"] = torch.zeros(4, 4)
    assert len(dense) == _PLACEHOLDERS

    path = _run(tmp_path, monkeypatch, {"dense_dict": dense})
    weights = load_file(path / "model.safetensors")
    assert len(weights) == _PLACEHOLDERS + 3
    assert "model.layers.9._linear_uvqk.weight" in weights
    declared = {f"model.layers.{layer}._linear_uvqk.weight" for layer in range(5)}
    assert set(weights) & declared == set(), "the file cannot satisfy the model"


@pytest.mark.l2
def test_invalid_conversion_parameters(tmp_path, monkeypatch) -> None:
    """CVT-13: which stage rejects a degenerate table size.

    A zero item table is written by the converter (a [0, 512] table and a
    config vocabulary of 32) and only the config layer rejects it; a negative
    size fails inside torch, and a missing checkpoint fails before writing.
    """
    from vllm_gr.models.config.hstu import HSTUConfig

    dense = _placeholder_dense()
    zero = _run(tmp_path, monkeypatch, {"dense_dict": dense}, item=0, name="zero.pt", out="zero")
    weights = load_file(zero / "model.safetensors")
    assert weights["_embedding_collection._item_embedding.weight"].shape == (0, 512)
    config = json.loads((zero / "config.json").read_text(encoding="utf-8"))
    assert config["vocab_size"] == 32
    with pytest.raises(ValueError, match="positive vocab_size"):
        HSTUConfig.from_pretrained(str(zero))

    with pytest.raises(RuntimeError, match="negative dimension"):
        _run(tmp_path, monkeypatch, {"dense_dict": dense}, item=-1, name="neg.pt", out="neg")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "convert_hstu",
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--output-dir",
            str(tmp_path / "missing-out"),
        ],
    )
    with pytest.raises(FileNotFoundError):
        converter.main()
    assert not (tmp_path / "missing-out").exists()
