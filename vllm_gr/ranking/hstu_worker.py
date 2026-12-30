# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Single-device HSTU loading and explicit eager warmup."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors import safe_open

from vllm_gr.models.adapters.hstu import HSTUFeatures, HSTUInputAdapter
from vllm_gr.models.config.hstu import HSTUConfig
from vllm_gr.models.model.hstu import HSTUForCausalLM
from vllm_gr.platforms.compat import check_vllm_runtime
from vllm_gr.ranking.contracts import RankingBatch, RankingRequest
from vllm_gr.ranking.worker import TorchRankingWorker


def _validate_metadata(
    config: HSTUConfig, metadata: Mapping[str, str], *, allow_synthetic_tables: bool
) -> None:
    """Even development checkpoints must agree with their table declarations."""
    if config.use_random_model:
        raise ValueError("HSTU requires a complete checkpoint, use_random_model is unsupported")
    version = metadata.get("embedding_version")
    if version != config.embedding_version:
        raise ValueError("HSTU checkpoint embedding_version does not match config.json")
    synthetic = metadata.get("synthetic_tables")
    if synthetic is None:
        if version is not None or config.synthetic_tables:
            raise ValueError("HSTU checkpoint is missing synthetic_tables metadata")
    elif json.loads(synthetic) != config.synthetic_tables:
        raise ValueError("HSTU checkpoint synthetic_tables do not match config.json")
    if (version is None or config.synthetic_tables) and not allow_synthetic_tables:
        raise ValueError(
            "HSTU needs versioned training tables. For synthetic or unversioned "
            "development checkpoints, set allow_synthetic_tables=True"
        )


def _load_checkpoint(
    model: str,
    config: HSTUConfig,
    target: torch.device,
    dtype: torch.dtype,
    *,
    allow_synthetic_tables: bool,
) -> HSTUForCausalLM:
    """Allocate each weight once at its final dtype and stream from a CPU mapping."""
    path = Path(model) / "model.safetensors"
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        _validate_metadata(
            config, checkpoint.metadata() or {}, allow_synthetic_tables=allow_synthetic_tables
        )
        with torch.device("meta"):
            module = HSTUForCausalLM(config)
        module.to(dtype=dtype).to_empty(device=target)
        module.load_weights((key, checkpoint.get_tensor(key)) for key in checkpoint.keys())
    return module.eval()


class HSTURankingWorker(TorchRankingWorker):
    """Own only the loaded model. No distributed groups, scheduler or KV allocation."""

    def __init__(self, module: HSTUForCausalLM, target: torch.device) -> None:
        # Keep the packed host metadata intact. The provider builds tensors
        # directly on the device that owns the embedding tables.
        super().__init__(module.forward_ranking)
        self._target = target
        self.available_bytes: int | None = None

    def warmup(self, config: HSTUConfig) -> None:
        """Run a private minimum-size batch, never inferred from missing metadata."""
        request = RankingRequest("warmup", HSTUFeatures(uid=0, history=()), (0,))
        prepared = HSTUInputAdapter(config).prepare([request])
        batch = RankingBatch(("warmup",), (0,), (0, 1), prepared.inputs, prepared.resources)
        scores = self.execute_ranking(batch)
        if not torch.isfinite(scores).all():
            raise RuntimeError("HSTU warmup returned a non-finite score")
        # Measure free memory after weights, lookup tables and kernel initialization.
        self.available_bytes, _ = torch.accelerator.get_memory_info(self._target)

    def execute_ranking(self, batch: RankingBatch) -> torch.Tensor:
        with (
            torch.accelerator.device_index(self._target.index),
            torch.autocast(device_type=self._target.type, enabled=False),
        ):
            try:
                return super().execute_ranking(batch)
            except BaseException:
                # A failed forward can have enqueued kernels before the blocking copy.
                torch.cuda.current_stream(self._target).synchronize()
                raise


def load_hstu_worker(
    model: str,
    config: HSTUConfig,
    *,
    device: torch.device | str | None = None,
    allow_synthetic_tables: bool = False,
) -> HSTURankingWorker:
    """Check the selected GPU and installed kernel before materializing any weights."""
    target = torch.device(device if device is not None else "cuda")
    if target.type != "cuda" or not torch.cuda.is_available() or torch.version.hip is not None:
        raise RuntimeError("Standalone HSTU ranking requires a CUDA device")
    if target.index is None:
        target = torch.device("cuda", torch.accelerator.current_device_index())
    check_vllm_runtime()
    from vllm_gr.v1.attention.backends.cuda.hstu_attn import validate_hstu_device

    dtype = getattr(config, "dtype", None) or torch.bfloat16
    with torch.accelerator.device_index(target.index):
        validate_hstu_device(target, dtype, config.head_dim)
        module = _load_checkpoint(
            model, config, target, dtype, allow_synthetic_tables=allow_synthetic_tables
        )
        worker = HSTURankingWorker(module, target)
        try:
            worker.warmup(config)
        except BaseException:
            worker.close()
            raise
        return worker
