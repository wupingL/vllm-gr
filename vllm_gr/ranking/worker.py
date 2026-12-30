# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Local inference boundary for a registered model."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from copy import copy
from dataclasses import fields, is_dataclass
from typing import Any, Protocol

import torch

from vllm_gr.ranking.contracts import RankingBatch


class RankingWorker(Protocol):
    def execute_ranking(self, batch: RankingBatch) -> torch.Tensor: ...


def resolve_worker_device(device: torch.device | str | None) -> torch.device | None:
    """Bind an implicit CUDA index before the caller's current device can change."""
    if device is None:
        return None
    target = torch.device(device)
    if target.type == "cuda" and target.index is None:
        return torch.device("cuda", torch.accelerator.current_device_index())
    return target


def _move_to_device(value: Any, device: torch.device) -> Any:
    """Move prepared tensor leaves without mutating the session's host snapshot."""
    if torch.is_tensor(value):
        return value.to(device)
    if is_dataclass(value) and not isinstance(value, type):
        # Preserve frozen and init=False fields without rerunning __post_init__.
        moved = copy(value)
        for field in fields(value):
            if hasattr(value, field.name):
                item = _move_to_device(getattr(value, field.name), device)
                object.__setattr__(moved, field.name, item)
        return moved
    if isinstance(value, Mapping):
        items = {key: _move_to_device(item, device) for key, item in value.items()}
        if type(value) is dict:
            return items
        if isinstance(value, defaultdict):
            return defaultdict(value.default_factory, items)
        mapping_type: type[Any] = type(value)
        try:
            return mapping_type(items)
        except TypeError:
            # Some custom mappings require additional constructor arguments.
            return items
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        values = tuple(_move_to_device(item, device) for item in value)
        if hasattr(value, "_fields") and hasattr(value, "_make"):
            return value._make(values)
        return values
    return value


class TorchRankingWorker:
    """Move existing tensors to the model device when one is specified."""

    def __init__(
        self,
        forward: Callable[[Any], torch.Tensor],
        *,
        device: torch.device | str | None = None,
    ) -> None:
        self._forward: Callable[[Any], torch.Tensor] | None = forward
        self._device = resolve_worker_device(device)

    @torch.inference_mode()
    def execute_ranking(self, batch: RankingBatch) -> torch.Tensor:
        if self._forward is None:
            raise RuntimeError("ranking worker is closed")
        inputs = batch.inputs
        if self._device is not None:
            inputs = _move_to_device(inputs, self._device)
        scores = self._forward(inputs)
        if not torch.is_tensor(scores):
            raise TypeError("ranking model forward must return a torch.Tensor")
        if scores.shape not in ((batch.num_candidates,), (batch.num_candidates, 1)):
            raise ValueError(
                f"expected {batch.num_candidates} candidate scores, got {scores.shape}"
            )
        return self._copy_scores_to_host(scores)

    def _copy_scores_to_host(self, scores: torch.Tensor) -> torch.Tensor:
        # A blocking D2H copy keeps the source alive through the last use.
        return scores.detach().cpu()

    def close(self) -> None:
        self._forward = None
