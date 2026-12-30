# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disallow_untyped_decorators=False

"""Verify the MLCommons mapping and explicit provenance of all three tables."""

import hashlib
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
from safetensors import safe_open

from tools.model_converters import convert_hstu as converter

pytestmark = pytest.mark.cpu_test
_TABLES = {"item": 13, "user": 7, "category": 3}
_LAYER = "_hstu_transducer._stu_module._stu_layers.3."
_ACTION = "_hstu_transducer._input_preprocessor._action_encoder._combined_action_weights"


@pytest.mark.l1
@pytest.mark.parametrize(
    ("source", "target", "batched"),
    [
        (_LAYER + "_uvqk_weight", "model.layers.3._linear_uvqk.weight", False),
        (_LAYER + "_output_weight", "model.layers.3._linear_proj.weight", False),
        (
            "_hstu_transducer._input_preprocessor._batched_contextual_linear_weights",
            "model._input_preprocessor._batched_contextual_linear.weight",
            True,
        ),
    ],
)
def test_linear_layout(source: str, target: str, batched: bool) -> None:
    matrix = torch.arange(6.0).view(2, 3)
    converted = converter.convert_dense_dict({source: matrix[None] if batched else matrix})
    assert set(converted) == {target}
    assert converted[target].is_contiguous()
    torch.testing.assert_close(converted[target], matrix.T)


@pytest.mark.l1
def test_duplicate_projection_target_is_rejected() -> None:
    with pytest.raises(ValueError, match="maps two tensors"):
        converter.convert_dense_dict(
            {_LAYER + "_uvqk_beta": torch.ones(3), _LAYER + "_uvqk_bias": torch.zeros(3)}
        )


def _checkpoint() -> dict[str, Any]:
    # Expanded scalar views keep the source fixture small. The converter writes
    # real contiguous tensors and the success tests reopen the safetensors file.
    dense = {
        key: torch.tensor(1.0, dtype=torch.float16).expand(shape)
        for key, shape in converter._expected_dense_shapes().items()
    }
    assert len(dense) == 86
    dense[_ACTION] = torch.tensor([1, 2, 4, 8, 32])
    for size, (name, rows) in enumerate(_TABLES.items(), start=1):
        dense[f"_{name}_embedding.weight"] = torch.full((rows, 512), float(size))
    return {"dense_dict": dense}


def _convert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, checkpoint: dict[str, Any], *options: str
) -> Path:
    source = tmp_path / "source.pt"
    target = tmp_path / "converted"
    torch.save(checkpoint, source)
    args = ["convert_hstu", "--checkpoint", str(source), "--output-dir", str(target)]
    for name, rows in _TABLES.items():
        args.extend([f"--{name}-vocab-size", str(rows)])
    monkeypatch.setattr(sys, "argv", [*args, *options])
    converter.main()
    return target


@pytest.mark.l2
@pytest.mark.parametrize("synthesize", [False, True])
def test_checkpoint_preserves_supplied_tables_and_records_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    synthesize: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checkpoint = _checkpoint()
    dense = checkpoint["dense_dict"]
    if synthesize:
        del dense["_user_embedding.weight"]
        del dense["_category_embedding.weight"]
        options = ["--allow-synthetic-tables"]
        synthetic = ["user", "category"]
    else:
        checkpoint["embedding_version"] = "train-15"
        options = []
        synthetic = []
    directory = _convert(tmp_path, monkeypatch, checkpoint, *options)
    if synthesize:
        digest = hashlib.sha256((tmp_path / "source.pt").read_bytes()).hexdigest()
        version = "sha256:" + digest
    else:
        version = "train-15"
    assert ("Synthetic tables (development only)" in capsys.readouterr().out) == synthesize
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    assert config["architectures"] == ["HSTUForCausalLM"] and config["model_type"] == "hstu"
    assert config["action_weights"] == [1, 2, 4, 8, 32]
    assert config["vocab_size"] == 13 + 64
    assert config["embedding_version"] == version
    assert config["synthetic_tables"] == synthetic
    assert config["task_config"]["embedding_configs"] == [
        {"table_name": name, "vocab_size": rows, "dim": 512, "version": version}
        for name, rows in _TABLES.items()
    ]
    generator = torch.Generator().manual_seed(0)
    with safe_open(directory / "model.safetensors", framework="pt") as weights:
        assert len(weights.keys()) == 89
        assert weights.metadata()["embedding_version"] == version
        assert json.loads(weights.metadata()["synthetic_tables"]) == synthetic
        for name, rows in _TABLES.items():
            expected = (
                torch.empty(rows, 512).normal_(std=0.02, generator=generator)
                if name in synthetic
                else dense[f"_{name}_embedding.weight"]
            )
            actual = weights.get_tensor(f"_embedding_collection._{name}_embedding.weight")
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.l2
def test_automatic_version_hashes_the_loaded_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with (
        patch.object(torch, "load", wraps=torch.load) as load,
        patch.object(hashlib, "file_digest", wraps=hashlib.file_digest) as digest,
    ):
        _convert(tmp_path, monkeypatch, _checkpoint())
    assert load.call_args.args[0] is digest.call_args.args[0]


@pytest.mark.l2
@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize("failure", ["write", "publish"])
def test_config_failure_preserves_previous_deployment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overwrite: bool, failure: str
) -> None:
    checkpoint = _checkpoint()
    checkpoint["embedding_version"] = "train-15"
    target = tmp_path / "converted"
    config = target / "config.json"
    weights = target / "model.safetensors"
    if overwrite:
        _convert(tmp_path, monkeypatch, checkpoint, "--max-seq-len", "128")
        original = (config.read_bytes(), weights.read_bytes())
    checkpoint["dense_dict"]["_item_embedding.weight"].fill_(9)

    write_text = Path.write_text
    replace = Path.replace

    def fail_write(path: Path, *args: Any, **kwargs: Any) -> int:
        if path.name == "config.json":
            raise OSError("config write failed")
        return write_text(path, *args, **kwargs)

    def fail_publish(path: Path, destination: Path) -> Path:
        if destination == config and path.name == "config.json":
            assert weights.is_file()
            raise OSError("config publish failed")
        return replace(path, destination)

    if failure == "write":
        monkeypatch.setattr(Path, "write_text", fail_write)
    else:
        monkeypatch.setattr(Path, "replace", fail_publish)
    with pytest.raises(OSError, match=f"config {failure} failed"):
        _convert(tmp_path, monkeypatch, checkpoint, "--max-seq-len", "256")
    if overwrite:
        assert (config.read_bytes(), weights.read_bytes()) == original
    else:
        assert not config.exists() and not weights.exists()


@pytest.mark.l2
@pytest.mark.parametrize(
    "symlinks",
    [("config.json", "model.safetensors"), ("config.json",), ("model.safetensors",)],
    ids=["both", "config-only", "weights-only"],
)
def test_config_publish_failure_restores_relative_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, symlinks: tuple[str, ...]
) -> None:
    config = tmp_path / "config.json"
    weights = tmp_path / "model.safetensors"
    originals = {config: b"previous config", weights: b"previous weights"}
    release = Path("releases/v1")
    (tmp_path / release).mkdir(parents=True)
    for path, data in originals.items():
        if path.name in symlinks:
            (tmp_path / release / path.name).write_bytes(data)
            try:
                path.symlink_to(release / path.name)
            except (OSError, NotImplementedError) as exc:
                pytest.skip(f"Cannot create relative file symlinks on this host: {exc}")
        else:
            path.write_bytes(data)

    replace = Path.replace

    def fail_publish(path: Path, destination: Path) -> Path:
        if destination == config and path.name == config.name:
            assert weights.read_bytes() != originals[weights]
            raise OSError("config publish failed")
        return replace(path, destination)

    monkeypatch.setattr(Path, "replace", fail_publish)
    with pytest.raises(OSError, match="config publish failed"):
        converter._write_checkpoint(tmp_path, {"weight": torch.ones(1)}, "{}", {})

    for path, data in originals.items():
        assert path.is_symlink() == (path.name in symlinks)
        if path.name in symlinks:
            assert path.readlink() == release / path.name
        assert path.read_bytes() == data


@pytest.mark.l2
@pytest.mark.parametrize("backup_name", ["previous.json", "previous.safetensors"])
@pytest.mark.parametrize("symlink_backed", [False, True], ids=["files", "symlinks"])
def test_interrupted_backup_rename_restores_previous_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backup_name: str,
    symlink_backed: bool,
) -> None:
    config = tmp_path / "config.json"
    weights = tmp_path / "model.safetensors"
    originals = {config: b"previous config", weights: b"previous weights"}
    release = Path("releases/v1")
    if symlink_backed:
        (tmp_path / release).mkdir(parents=True)
    for path, data in originals.items():
        if symlink_backed:
            (tmp_path / release / path.name).write_bytes(data)
            try:
                path.symlink_to(release / path.name)
            except (OSError, NotImplementedError) as exc:
                pytest.skip(f"Cannot create relative file symlinks on this host: {exc}")
        else:
            path.write_bytes(data)

    replace = Path.replace

    def interrupt_after_backup(path: Path, destination: Path) -> Path:
        result = replace(path, destination)
        if destination.name == backup_name:
            raise KeyboardInterrupt("interrupted after backup rename")
        return result

    monkeypatch.setattr(Path, "replace", interrupt_after_backup)
    with pytest.raises(KeyboardInterrupt, match="interrupted after backup rename"):
        converter._write_checkpoint(tmp_path, {"weight": torch.ones(1)}, "{}", {})

    for path, data in originals.items():
        assert path.is_symlink() == symlink_backed
        if symlink_backed:
            assert path.readlink() == release / path.name
        assert path.read_bytes() == data


@pytest.mark.l3
def test_converted_checkpoint_loads_every_model_tensor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.models.adapters.hstu import HSTUFeatures, HSTUInputAdapter
    from vllm_gr.models.config.hstu import HSTUConfig
    from vllm_gr.models.model.hstu import HSTUForCausalLM
    from vllm_gr.ranking.contracts import RankingRequest

    directory = _convert(tmp_path, monkeypatch, _checkpoint(), "--embedding-version", "train-7")
    config = HSTUConfig.from_pretrained(directory, local_files_only=True)
    assert config.embedding_version == "train-7"
    model = HSTUForCausalLM(config)
    with safe_open(directory / "model.safetensors", framework="pt") as weights:
        loaded = model.load_weights((name, weights.get_tensor(name)) for name in weights.keys())
    assert len(loaded) == 89
    assert model.provider is not None
    row = RankingRequest("row", HSTUFeatures(6, ((5, 32),)), (8, 3, 8))
    inputs = HSTUInputAdapter(config).prepare([row]).inputs
    features = model.provider.lookup(inputs)
    torch.testing.assert_close(features.item_embeddings.float(), torch.ones(4, 512))
    torch.testing.assert_close(features.user_embeddings.float(), torch.full((1, 512), 2.0))
    torch.testing.assert_close(features.category_embeddings.float(), torch.full((4, 512), 3.0))


@pytest.mark.l2
@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("missing_table", "allow-synthetic-tables"),
        ("declared_synthetic", "allow-synthetic-tables"),
        ("bad_version", "does not match the checkpoint"),
        ("bad_shape", "shape"),
        ("bad_dtype", "must be floating point"),
        ("bad_action", "single-bit"),
        ("fractional_action", "positive integer"),
        ("missing_key", "missing 1"),
        ("dense_shape", "shape"),
    ],
)
def test_invalid_checkpoint_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, error: str
) -> None:
    checkpoint = _checkpoint()
    dense = checkpoint["dense_dict"]
    if case == "missing_table":
        del dense["_category_embedding.weight"]
    elif case == "declared_synthetic":
        checkpoint["synthetic_tables"] = ["item"]
    elif case == "bad_version":
        checkpoint["embedding_version"] = "different"
    elif case == "bad_shape":
        dense["_user_embedding.weight"] = torch.zeros(6, 512)
    elif case == "bad_dtype":
        dense["_user_embedding.weight"] = torch.ones(7, 512, dtype=torch.int32)
    elif case == "bad_action":
        dense[_ACTION] = torch.tensor([1, 2, 4, 8, 3])
    elif case == "fractional_action":
        dense[_ACTION] = torch.tensor([1, 2, 4, 8, 4.5])
    elif case == "missing_key":
        del dense[_LAYER + "_uvqk_weight"]
    elif case == "dense_shape":
        dense[_LAYER + "_uvqk_weight"] = torch.zeros(512, 256)
    with pytest.raises(ValueError, match=error):
        _convert(tmp_path, monkeypatch, checkpoint, "--embedding-version", "train-15")
    assert not (tmp_path / "converted").exists()
