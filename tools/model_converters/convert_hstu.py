#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Convert an MLCommons HSTU checkpoint for the standalone Ranker.

The MLCommons checkpoint keeps ``dense_dict`` under the module names of the
original torchrec implementation (``_hstu_transducer._stu_module._stu_layers``,
``_item_embedding_mlp``, ...).  This converter rewrites every tensor to the
parameter name that ``vllm_gr.models.model.hstu.HSTUForCausalLM`` exposes, so
the resulting ``model.safetensors`` can be loaded by the model directly, with
no name translation table on the loading side. Supply the training tables as
``_{item,user,category}_embedding.weight`` in ``dense_dict``. For development
only, --allow-synthetic-tables fills missing tables with seeded random values.
The config and weight file both record the table version and synthetic names.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from io import BufferedReader
from pathlib import Path

import torch
from safetensors.torch import save_file

_TRANSDUCER_ROOT = "_hstu_transducer."
_STU_LAYERS_ROOT = "_stu_module._stu_layers."
_DENSE_HEADS = ("_item_embedding_mlp.", "_multitask_module.")
_EMBEDDING_TABLES = ("item", "user", "category")

# torchrec spells the STU sub-modules `_uvqk` / `_output` / `_..._norm` and
# stores linear weights transposed ([in, out]); vLLM-GR spells them
# `_linear_uvqk` / `_linear_proj` / `_..._layernorm` and stores weights as
# [out, in].
_STU_MODULES = {
    "_input_norm": "_input_layernorm",
    "_output_norm": "_output_layernorm",
    "_uvqk": "_linear_uvqk",
    "_output": "_linear_proj",
}
# torchrec calls the uvqk bias `_beta`, vLLM-GR calls it `bias`.
_STU_SUFFIXES = {"beta": "bias"}
_EMBEDDING_DIM = 512
_NUM_LAYERS = 5
_HIDDEN_SIZE = 512
_HEADS = 4
_HEAD_DIM = 128
_LINEAR_DIM = _HEADS * _HEAD_DIM
_PREPROCESSOR_DIM = 256
_ACTION_SLOTS = 5
_ACTION_DIM = 8
_ACTION_FLAT = _ACTION_SLOTS * _ACTION_DIM
_POSITION_BUCKETS = 8192
_TIME_BUCKETS = 2049
_ACTION_WEIGHTS = "_hstu_transducer._input_preprocessor._action_encoder._combined_action_weights"
_INTEGER_BUFFERS = (
    _ACTION_WEIGHTS,
    "_hstu_transducer._output_postprocessor._period_units",
    "_hstu_transducer._output_postprocessor._units_per_period",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--item-vocab-size", type=int, default=4096)
    parser.add_argument("--user-vocab-size", type=int, default=1024)
    parser.add_argument("--category-vocab-size", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument(
        "--embedding-version",
        help="Training table revision. Defaults to checkpoint embedding_version or its SHA-256.",
    )
    parser.add_argument(
        "--allow-synthetic-tables",
        action="store_true",
        help="Allow seeded random tables for development only. Never use for accuracy checks.",
    )
    args = parser.parse_args()
    for name in ("item_vocab_size", "user_vocab_size", "category_vocab_size", "max_seq_len"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    return args


def _convert_stu_layer(rest: str, tensor: torch.Tensor) -> tuple[str, torch.Tensor]:
    """``_stu_module._stu_layers.<i>._uvqk_weight`` -> ``model.layers.<i>._linear_uvqk.weight``."""
    layer, _, parameter = rest.removeprefix(_STU_LAYERS_ROOT).partition(".")
    stem, _, suffix = parameter.rpartition("_")
    module = _STU_MODULES.get(stem)
    if module is None:
        raise ValueError(f"unknown STU parameter {parameter!r}")
    if tensor.dim() == 2:
        # torchrec keeps linear weights as [in, out].
        tensor = tensor.T
    return f"model.layers.{layer}.{module}.{_STU_SUFFIXES.get(suffix, suffix)}", tensor


def _convert_entry(name: str, tensor: torch.Tensor) -> tuple[str, torch.Tensor]:
    """Rewrite one checkpoint tensor name to its vLLM-GR parameter name."""
    if name.startswith(_TRANSDUCER_ROOT):
        rest = name.removeprefix(_TRANSDUCER_ROOT)
        if rest.startswith(_STU_LAYERS_ROOT):
            return _convert_stu_layer(rest, tensor)
        if rest.startswith("_input_preprocessor._batched_contextual_linear_"):
            # torchrec keeps a leading batch dim on the batched linear and
            # stores its weight as [in, out]; the MLCommons preprocessor
            # computes x @ W + b while ReplicatedLinear applies x @ weight.T + b.
            # The weight is therefore transposed after the leading batch dim
            # is dropped; the bias is only squeezed.
            target = "model._input_preprocessor._batched_contextual_linear"
            if rest.endswith("_weights"):
                return f"{target}.weight", tensor.squeeze(0).T
            return f"{target}.bias", tensor.squeeze(0)
        # `_input_preprocessor`, `_positional_encoder` and `_output_postprocessor`
        # keep their names; only the transducer root moves under `model.`.
        return f"model.{rest}", tensor

    for table in _EMBEDDING_TABLES:
        prefix = f"_{table}_embedding."
        if name.startswith(prefix):
            rest = name.removeprefix(prefix)
            return f"_embedding_collection._{table}_embedding.{rest}", tensor

    for head in _DENSE_HEADS:
        if name.startswith(head):
            return f"_dense_module.{name}", tensor

    raise ValueError(f"unrecognised checkpoint tensor {name!r}")


def convert_dense_dict(dense: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    weights: dict[str, torch.Tensor] = {}
    for name, tensor in dense.items():
        target, converted = _convert_entry(name, tensor.detach())
        if target in weights:
            raise ValueError(f"checkpoint maps two tensors onto {target!r}")
        weights[target] = converted.contiguous().clone()
    return weights


def _expected_dense_keys() -> frozenset[str]:
    """Return the 86 checkpoint keys of the MLCommons HSTU dense model."""
    transducer = f"{_TRANSDUCER_ROOT}_input_preprocessor."
    keys: set[str] = set()
    for mlp in ("content_embedding_mlp", "additional_embedding_mlp", "action_embedding_mlp"):
        for index in (0, 1, 2, 3):
            keys.update(f"{transducer}_{mlp}.{index}.{name}" for name in ("weight", "bias"))
    keys.update(
        {
            f"{transducer}_action_encoder._action_embedding_table",
            f"{transducer}_action_encoder._combined_action_weights",
            f"{transducer}_action_encoder._target_action_embedding_table",
            f"{transducer}_batched_contextual_linear_bias",
            f"{transducer}_batched_contextual_linear_weights",
        }
    )
    postprocessor = f"{_TRANSDUCER_ROOT}_output_postprocessor."
    keys.update(
        {
            f"{postprocessor}_layer_norm.bias",
            f"{postprocessor}_layer_norm.weight",
            f"{postprocessor}_period_units",
            f"{postprocessor}_time_feature_combiner.bias",
            f"{postprocessor}_time_feature_combiner.weight",
            f"{postprocessor}_units_per_period",
        }
    )
    keys.update(
        {
            f"{_TRANSDUCER_ROOT}_positional_encoder._position_embeddings_weight",
            f"{_TRANSDUCER_ROOT}_positional_encoder._timestamp_embeddings_weight",
        }
    )
    for layer in range(_NUM_LAYERS):
        prefix = f"{_TRANSDUCER_ROOT}_stu_module._stu_layers.{layer}."
        keys.update(
            {
                prefix + "_input_norm_bias",
                prefix + "_input_norm_weight",
                prefix + "_output_norm_bias",
                prefix + "_output_norm_weight",
                prefix + "_output_weight",
                prefix + "_uvqk_beta",
                prefix + "_uvqk_weight",
            }
        )
    for index in (0, 1, 2, 3):
        keys.update((f"_item_embedding_mlp.{index}.weight", f"_item_embedding_mlp.{index}.bias"))
    for index in (0, 1, 2):
        keys.update(
            (
                f"_multitask_module._prediction_module.{index}.weight",
                f"_multitask_module._prediction_module.{index}.bias",
            )
        )
    return frozenset(keys)


def _validate_dense_keys(dense: dict[str, torch.Tensor]) -> None:
    """Reject a checkpoint whose key set is not the MLCommons dense schema.

    The three lookup tables are optional because the MLCommons checkpoint does
    not carry them: a caller may supply them, and the converter then preserves
    the provided tables instead of regenerating them.
    """
    expected = _expected_dense_keys()
    allowed = expected | {f"_{table}_embedding.weight" for table in _EMBEDDING_TABLES}
    keys = set(dense)
    missing = sorted(expected - keys)
    unexpected = sorted(str(name) for name in keys - allowed)
    if missing or unexpected:
        raise ValueError(
            "expected 86 dense tensors with the MLCommons HSTU schema; "
            f"missing {len(missing)}: {missing[:5]}; "
            f"unexpected {len(unexpected)}: {unexpected[:5]}"
        )


def _mlp_dense_shapes(
    source: str,
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    *,
    output_norm: bool = True,
) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {
        source + "0.weight": (hidden_dim, input_dim),
        source + "0.bias": (hidden_dim,),
        source + "1.weight": (hidden_dim,),
        source + "1.bias": (hidden_dim,),
        source + "2.weight": (output_dim, hidden_dim),
        source + "2.bias": (output_dim,),
    }
    if output_norm:
        shapes.update(
            {
                source + "3.weight": (output_dim,),
                source + "3.bias": (output_dim,),
            }
        )
    return shapes


def _expected_dense_shapes() -> dict[str, tuple[int, ...]]:
    """Shapes of the 86 dense tensors in the MLCommons HSTU checkpoint."""
    pre = f"{_TRANSDUCER_ROOT}_input_preprocessor."
    shapes = _mlp_dense_shapes(
        pre + "_content_embedding_mlp.", _HIDDEN_SIZE, _PREPROCESSOR_DIM, _HIDDEN_SIZE
    )
    shapes.update(
        _mlp_dense_shapes(
            pre + "_additional_embedding_mlp.",
            _HIDDEN_SIZE,
            _PREPROCESSOR_DIM,
            _HIDDEN_SIZE,
        )
    )
    shapes.update(
        _mlp_dense_shapes(
            pre + "_action_embedding_mlp.",
            _ACTION_FLAT,
            _PREPROCESSOR_DIM,
            _HIDDEN_SIZE,
        )
    )
    shapes.update(
        {
            pre + "_action_encoder._action_embedding_table": (_ACTION_SLOTS, _ACTION_DIM),
            pre + "_action_encoder._combined_action_weights": (_ACTION_SLOTS,),
            pre + "_action_encoder._target_action_embedding_table": (1, _ACTION_FLAT),
            pre + "_batched_contextual_linear_weights": (1, _HIDDEN_SIZE, _HIDDEN_SIZE),
            pre + "_batched_contextual_linear_bias": (1, _HIDDEN_SIZE),
        }
    )
    positional = f"{_TRANSDUCER_ROOT}_positional_encoder."
    shapes.update(
        {
            positional + "_position_embeddings_weight": (_POSITION_BUCKETS, _HIDDEN_SIZE),
            positional + "_timestamp_embeddings_weight": (_TIME_BUCKETS, _HIDDEN_SIZE),
        }
    )
    post = f"{_TRANSDUCER_ROOT}_output_postprocessor."
    shapes.update(
        {
            post + "_time_feature_combiner.weight": (_HIDDEN_SIZE, _HIDDEN_SIZE + 4),
            post + "_time_feature_combiner.bias": (_HIDDEN_SIZE,),
            post + "_layer_norm.weight": (_HIDDEN_SIZE,),
            post + "_layer_norm.bias": (_HIDDEN_SIZE,),
            post + "_period_units": (1, 2),
            post + "_units_per_period": (1, 2),
        }
    )
    for layer in range(_NUM_LAYERS):
        layer_root = f"{_TRANSDUCER_ROOT}_stu_module._stu_layers.{layer}."
        shapes.update(
            {
                layer_root + "_input_norm_weight": (_HIDDEN_SIZE,),
                layer_root + "_input_norm_bias": (_HIDDEN_SIZE,),
                layer_root + "_uvqk_weight": (_HIDDEN_SIZE, 4 * _LINEAR_DIM),
                layer_root + "_uvqk_beta": (4 * _LINEAR_DIM,),
                layer_root + "_output_weight": (3 * _LINEAR_DIM, _HIDDEN_SIZE),
                layer_root + "_output_norm_weight": (_LINEAR_DIM,),
                layer_root + "_output_norm_bias": (_LINEAR_DIM,),
            }
        )
    shapes.update(
        _mlp_dense_shapes("_item_embedding_mlp.", 2 * _HIDDEN_SIZE, _HIDDEN_SIZE, _HIDDEN_SIZE)
    )
    shapes.update(
        _mlp_dense_shapes(
            "_multitask_module._prediction_module.",
            _HIDDEN_SIZE,
            _HIDDEN_SIZE,
            1,
            output_norm=False,
        )
    )
    return shapes


def _validate_dense_shapes(dense: dict[str, torch.Tensor]) -> None:
    """Reject tensors that do not have the MLCommons dense checkpoint shape."""
    for name, tensor in dense.items():
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"expected a tensor for {name!r}")
        if name not in _INTEGER_BUFFERS and not tensor.is_floating_point():
            raise ValueError(f"checkpoint {name!r} must be floating point")
    mismatches = [
        f"{name}: got {tuple(dense[name].shape)}, expected {shape}"
        for name, shape in _expected_dense_shapes().items()
        if tuple(dense[name].shape) != shape
    ]
    if mismatches:
        raise ValueError(
            "dense tensor shape does not match the HSTU geometry: " + "; ".join(mismatches[:3])
        )


def _embedding_version(checkpoint: dict, args: argparse.Namespace, handle: BufferedReader) -> str:
    stored_version = checkpoint.get("embedding_version")
    if stored_version is not None and args.embedding_version is not None:
        if stored_version != args.embedding_version:
            raise ValueError("--embedding-version does not match the checkpoint")
    version = args.embedding_version if args.embedding_version is not None else stored_version
    if version is None:
        handle.seek(0)
        return "sha256:" + hashlib.file_digest(handle, "sha256").hexdigest()
    if not isinstance(version, str) or not version.strip():
        raise ValueError("embedding_version must be a nonempty string")
    return version


def _write_checkpoint(
    directory: Path,
    weights: dict[str, torch.Tensor],
    config_json: str,
    metadata: dict[str, str],
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    config = directory / "config.json"
    model = directory / "model.safetensors"
    stage = Path(tempfile.mkdtemp(dir=directory, prefix=".hstu-"))
    # A relative symlink may be dangling in staging. Precompute both backup
    # paths and discover them without following link targets so a completed
    # rename is recovered even if an interruption prevents the assignment.
    old_config = stage / "previous.json"
    old_model = stage / "previous.safetensors"
    model_published = False
    try:
        (stage / config.name).write_text(config_json, encoding="utf-8")
        save_file(weights, stage / model.name, metadata=metadata)

        # Withdraw the config first and publish it last so it never describes
        # the other revision's weights on disk.
        if config.is_symlink() or config.is_file():
            config.replace(old_config)
        if model.is_symlink() or model.is_file():
            model.replace(old_model)
        (stage / model.name).replace(model)
        model_published = True
        (stage / config.name).replace(config)
    except BaseException:
        if old_model.is_symlink() or old_model.exists():
            old_model.replace(model)
        elif model_published:
            model.unlink()
        if old_config.is_symlink() or old_config.exists():
            old_config.replace(config)
        # Keep backups available if restoring either file also failed.
        shutil.rmtree(stage)
        raise
    shutil.rmtree(stage)


def main() -> None:
    args = parse_args()
    with args.checkpoint.open("rb") as handle:
        checkpoint = torch.load(handle, map_location="cpu", weights_only=True)
        dense = checkpoint.get("dense_dict") if isinstance(checkpoint, dict) else None
        if not isinstance(dense, dict):
            raise ValueError("checkpoint does not contain dense_dict")
        _validate_dense_keys(dense)
        _validate_dense_shapes(dense)
        version = _embedding_version(checkpoint, args, handle)

    declared = checkpoint.get("synthetic_tables", [])
    if (
        not isinstance(declared, list)
        or any(name not in _EMBEDDING_TABLES for name in declared)
        or len(set(declared)) != len(declared)
    ):
        raise ValueError("synthetic_tables must list unique known HSTU table names")
    synthetic_tables = [
        name
        for name in _EMBEDDING_TABLES
        if name in declared or f"_{name}_embedding.weight" not in dense
    ]
    if synthetic_tables and not args.allow_synthetic_tables:
        raise ValueError(
            f"missing or synthetic embedding tables: {', '.join(synthetic_tables)}. "
            "Supply all three training tables or pass --allow-synthetic-tables for development."
        )
    for name in _INTEGER_BUFFERS:
        values = dense[name]
        if values.is_complex() or values.dtype == torch.bool:
            raise ValueError(f"expected positive integer values for {name}")
        integers = values.long()
        if not torch.equal(integers, values) or (integers <= 0).any():
            raise ValueError(f"expected positive integer values for {name}")
        dense[name] = integers
    action_weights = dense[_ACTION_WEIGHTS].tolist()
    if len(set(action_weights)) != _ACTION_SLOTS or any(bit & (bit - 1) for bit in action_weights):
        raise ValueError("expected distinct single-bit integer action weights")
    action_vocab_size = 1 << max(action_weights).bit_length()
    weights = convert_dense_dict(dense)
    embedding_configs = []
    generator = torch.Generator().manual_seed(0)
    for table_name, vocab_size in (
        ("item", args.item_vocab_size),
        ("user", args.user_vocab_size),
        ("category", args.category_vocab_size),
    ):
        embedding_config = {
            "table_name": table_name,
            "version": version,
            "vocab_size": vocab_size,
            "dim": _EMBEDDING_DIM,
        }
        embedding_configs.append(embedding_config)
        name = f"_embedding_collection._{table_name}_embedding.weight"
        shape = (vocab_size, _EMBEDDING_DIM)
        if name in weights:
            actual = tuple(weights[name].shape)
            if actual != shape:
                raise ValueError(
                    f"checkpoint {name!r} has shape {actual}; "
                    f"--{table_name}-vocab-size {vocab_size} requires {shape}"
                )
            continue
        weights[name] = torch.empty(shape).normal_(
            mean=0.0,
            std=0.02,
            generator=generator,
        )
    config = {
        "architectures": ["HSTUForCausalLM"],
        "model_type": "hstu",
        "use_random_model": False,
        "embedding_version": version,
        "synthetic_tables": synthetic_tables,
        "max_seq_len": args.max_seq_len,
        "hidden_size": 512,
        "num_hidden_layers": 5,
        "num_attention_heads": 4,
        "head_dim": 128,
        "num_position_buckets": 8192,
        "num_time_buckets": 2048,
        "contextual_seq_len": 1,
        "preprocessor_hidden_dim": 256,
        "action_embedding_dim": 8,
        "action_weights": action_weights,
        "layernorm_epsilon": 1e-6,
        "vocab_size": args.item_vocab_size + action_vocab_size,
        "torch_dtype": "bfloat16",
        "task_config": {
            "embedding_configs": embedding_configs,
        },
    }
    _write_checkpoint(
        args.output_dir,
        weights,
        json.dumps(config, indent=2) + "\n",
        metadata={
            "embedding_version": version,
            "synthetic_tables": json.dumps(synthetic_tables),
        },
    )
    print(f"converted {len(weights)} tensors")
    print(f"embedding_version={version}")
    if synthetic_tables:
        print(f"Synthetic tables (development only): {', '.join(synthetic_tables)}")
    print(f"wrote {args.output_dir / 'model.safetensors'}")
    print(f"wrote {args.output_dir / 'config.json'}")


if __name__ == "__main__":
    main()
