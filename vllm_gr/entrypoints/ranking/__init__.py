# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Offline fixed-batch ranking, independent of the LLM entrypoint."""

from __future__ import annotations

import importlib
import threading
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch

from vllm_gr.models.adapters.hstu import HSTUFeatures
from vllm_gr.models.registry import (
    HSTU_REGISTRATION,
    GRModelRegistry,
    ModelRegistration,
)
from vllm_gr.ranking.contracts import (
    RankingBudget,
    RankingBudgetError,
    RankingBusyError,
    RankingError,
    RankingExecutionError,
    RankingInputAdapter,
    RankingOutput,
    RankingParams,
    RankingRequest,
    RankingStatus,
    RankingValidationError,
)
from vllm_gr.ranking.executor import LocalRankingExecutor, RankingSession
from vllm_gr.ranking.pipeline import RankingPipeline
from vllm_gr.ranking.worker import (
    RankingWorker,
    TorchRankingWorker,
    resolve_worker_device,
)

__all__ = [
    "GRModelRegistry",
    "HSTUFeatures",
    "Ranker",
    "RankingBudget",
    "RankingBudgetError",
    "RankingBusyError",
    "RankingError",
    "RankingExecutionError",
    "RankingOutput",
    "RankingParams",
    "RankingRequest",
    "RankingSession",
    "RankingStatus",
    "RankingValidationError",
]


def _resolve_qualname(path: str) -> Any:
    module_name, _, attribute = path.partition(":")
    if not module_name or not attribute.isidentifier():
        raise ValueError(f"expected module:attribute, got {path!r}")
    return getattr(importlib.import_module(module_name), attribute)


def _load_worker(
    profile: ModelRegistration,
    model: str,
    config: Any,
    device: torch.device | str | None,
    allow_synthetic_tables: bool,
) -> RankingWorker:
    if profile.devices:
        target = torch.device(device if device is not None else profile.devices[0])
        if target.type not in profile.devices:
            raise ValueError(
                f"{profile.architecture} requires one of {profile.devices}, got {target}"
            )
        device = target
    if profile.worker_loader:
        load = _resolve_qualname(profile.worker_loader)
        if profile == HSTU_REGISTRATION:
            return load(model, config, device=device, allow_synthetic_tables=allow_synthetic_tables)
        return load(model, config, device=device)
    if profile.required_ops:
        raise ValueError(f"{profile.architecture} requires a loader for {profile.required_ops}")
    # Simple models need only a constructor and a forward_ranking method.
    device = resolve_worker_device(device)
    module = _resolve_qualname(profile.model_cls)(config)
    if isinstance(module, torch.nn.Module):
        if device is not None:
            module.to(device)
        module.eval()
    return TorchRankingWorker(module.forward_ranking, device=device)


class Ranker:
    """Load a local ranking checkpoint once, then score one batch per call."""

    def __init__(
        self,
        model: str | Path | None = None,
        *,
        config: Any = None,
        adapter: RankingInputAdapter | None = None,
        worker: RankingWorker | None = None,
        budget: RankingBudget | None = None,
        device: torch.device | str | None = None,
        allow_synthetic_tables: bool = False,
        allow_mixed_batches: bool = False,
    ) -> None:
        if type(allow_synthetic_tables) is not bool or type(allow_mixed_batches) is not bool:
            raise TypeError("ranking opt-in flags must be boolean")
        if budget is not None and not isinstance(budget, RankingBudget):
            raise TypeError("budget must be RankingBudget or None")
        if model is not None:
            profile = GRModelRegistry.resolve(model)
            if profile.mode_type != "ranking":
                raise ValueError(f"model {model!r} does not advertise ranking execution")
            if worker is None and (config is not None or adapter is not None):
                # Equal projection widths can hide incompatible head counts and
                # head dimensions. The checkpoint owns its geometry and adapter.
                raise ValueError("config and adapter overrides require an explicit worker")
            if config is None:
                read_config = getattr(profile.config_cls, "from_pretrained", None)
                if not callable(read_config):
                    raise ValueError(f"{profile.architecture} requires a local config loader")
                config = read_config(str(model), local_files_only=True)
                if GRModelRegistry.resolve(config) != profile:
                    raise ValueError("loaded config does not match the registered architecture")
            else:
                config = deepcopy(config)
            if adapter is None:
                if profile.input_adapter is None:
                    raise ValueError(f"no ranking adapter for {profile.architecture}")
                factory = _resolve_qualname(profile.input_adapter)
                if profile == HSTU_REGISTRATION:
                    adapter = factory(config, allow_mixed_batches=allow_mixed_batches)
                else:
                    adapter = factory(config)
            if worker is None:
                worker = _load_worker(profile, str(model), config, device, allow_synthetic_tables)
        if adapter is None or worker is None:
            raise ValueError("Ranker requires model=... or an explicit adapter and worker")
        # Custom workers can synthesize attributes without reporting a byte count.
        available_bytes = getattr(worker, "available_bytes", None)
        self._worker = worker
        self._shutdown_lock = threading.Lock()
        self._closed = False
        self._pipeline = RankingPipeline(
            adapter=adapter,
            executor=LocalRankingExecutor(worker),
            budget=budget,
            available_bytes=available_bytes if type(available_bytes) is int else None,
        )

    @property
    def pipeline(self) -> RankingPipeline:
        return self._pipeline

    @property
    def busy(self) -> bool:
        return self._pipeline.busy

    def rank(
        self,
        requests: Sequence[RankingRequest],
        params: RankingParams | None = None,
        *,
        use_tqdm: bool = False,
    ) -> list[RankingOutput]:
        """Return all rows in input order. A single synchronous batch has no progress steps."""
        del use_tqdm
        return self._pipeline.run(requests, params)

    def submit(
        self, requests: Sequence[RankingRequest], params: RankingParams | None = None
    ) -> RankingSession:
        """Execute a nonempty batch and hold the slot for cancellation and delivery."""
        return self._pipeline.submit(requests, params)

    def wait(self, session: RankingSession) -> list[RankingOutput]:
        return self._pipeline.wait(session)

    def shutdown(self) -> None:
        with self._shutdown_lock:
            if self._closed:
                return
            self._pipeline.shutdown()
            close = getattr(self._worker, "close", None)
            if callable(close):
                close()
            self._closed = True

    def __enter__(self) -> Ranker:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.shutdown()
