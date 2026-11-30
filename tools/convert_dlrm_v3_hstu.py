# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Export the dense portion of a trusted MLCommons DLRM-v3 checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from vllm_gr.models.dlrm_v3_hstu import DLRM_V3_HSTU_SCORING, MLCOMMONS_REVISION


def convert(source: Path, destination: Path, *, sparse_seed: int, trusted_pickle: bool):
    import torch
    from safetensors.torch import save_file

    from vllm_gr.models.dlrm_v3_hstu.config import DLRMv3HSTUConfig

    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")
    with source.open("rb") as stream:
        checkpoint_id = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=not trusted_pickle)
    dense = checkpoint["dense_dict"]
    sparse_keys = set(checkpoint.get("sparse_tensor_keys", ()))
    tensors = {
        name: value.detach().clone().contiguous()
        for name, value in dense.items()
        if name not in sparse_keys and "_embedding_collection." not in name
    }
    if not tensors:
        raise ValueError("The checkpoint has no DLRM-v3 dense tensors")
    del checkpoint, dense
    config = DLRMv3HSTUConfig(
        sparse_seed=sparse_seed,
        dense_checkpoint_id=checkpoint_id,
        dtype="bfloat16",
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".dlrm-v3-", dir=destination.parent) as scratch:
        export = Path(scratch) / "export"
        export.mkdir()
        save_file(tensors, export / "model.safetensors", metadata={"format": "pt"})
        config.save_pretrained(export)
        manifest = {
            "architecture": DLRM_V3_HSTU_SCORING.architecture,
            "mlcommons_revision": MLCOMMONS_REVISION,
            "dense_checkpoint_id": checkpoint_id,
            "tensors": {
                name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                for name, value in sorted(tensors.items())
            },
        }
        (export / "dense_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        export.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="MLCommons non_sparse.ckpt")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--sparse-seed", type=int, default=42)
    parser.add_argument(
        "--trusted-pickle",
        action="store_true",
        help="Allow legacy pickle objects in a trusted checkpoint",
    )
    args = parser.parse_args()
    convert(
        args.source,
        args.destination,
        sparse_seed=args.sparse_seed,
        trusted_pickle=args.trusted_pickle,
    )
