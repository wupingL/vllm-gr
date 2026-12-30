# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Checkpoint capabilities owned by GR, independent of native vLLM tasks."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vllm_gr.models.config.hstu import HSTUConfig


@dataclass(frozen=True, slots=True)
class ModelRegistration:
    """Import paths use module:attribute and are resolved only after admission."""

    hf_model_type: str
    architecture: str
    mode_type: str
    config_cls: type
    model_cls: str
    input_adapter: str | None = None
    worker_loader: str | None = None
    required_ops: tuple[str, ...] = ()
    devices: tuple[str, ...] = ()


HSTU_REGISTRATION = ModelRegistration(
    hf_model_type="hstu",
    architecture="HSTUForCausalLM",
    mode_type="ranking",
    config_cls=HSTUConfig,
    model_cls="vllm_gr.models.model.hstu:HSTUForCausalLM",
    input_adapter="vllm_gr.models.adapters.hstu:HSTUInputAdapter",
    worker_loader="vllm_gr.ranking.hstu_worker:load_hstu_worker",
    required_ops=("hstu_attn_forward",),
    devices=("cuda",),
)

MODEL_REGISTRY: dict[tuple[str, str], ModelRegistration] = {}


def _model_config(model: Any) -> Mapping[str, Any]:
    if isinstance(model, (str, Path)):
        path = Path(model)
        if path.is_dir():
            path /= "config.json"
        with path.open(encoding="utf-8") as handle:
            model = json.load(handle)
        if not isinstance(model, Mapping):
            raise ValueError("model config.json must contain a JSON object")
    if isinstance(model, Mapping):
        return model
    return {
        "model_type": getattr(model, "model_type", None),
        "architectures": getattr(model, "architectures", None),
    }


class GRModelRegistry:
    """Read capabilities without importing the model or probing hardware."""

    @classmethod
    def register(cls, profile: ModelRegistration) -> None:
        key = (profile.hf_model_type, profile.architecture)
        if not all(isinstance(value, str) and value for value in (*key, profile.mode_type)):
            raise ValueError("model type, architecture and mode must be non-empty strings")
        if MODEL_REGISTRY.setdefault(key, profile) != profile:
            raise ValueError(f"GR model registration conflict for {key[0]}/{key[1]}")

    @classmethod
    def resolve(cls, model: Any) -> ModelRegistration:
        config = _model_config(model)
        family = config.get("model_type")
        architectures = config.get("architectures")
        if not isinstance(family, str) or not family:
            raise ValueError("model config requires a string model_type")
        if not isinstance(architectures, (tuple, list)) or len(architectures) != 1:
            raise ValueError("model config requires exactly one entry in architectures")
        architecture = architectures[0]
        if not isinstance(architecture, str) or not architecture:
            raise ValueError("model architecture must be a non-empty string")
        registration = MODEL_REGISTRY.get((family, architecture))
        if registration is None:
            raise ValueError(
                f"no vLLM-GR registration for model_type={family!r} architecture={architecture!r}"
            )
        return registration

    @classmethod
    def get_supported_tasks(cls, model: Any) -> tuple[str, ...]:
        """Return the declared modes for a local checkpoint or HF config."""
        try:
            return (cls.resolve(model).mode_type,)
        except (ValueError, OSError):
            return ()


GRModelRegistry.register(HSTU_REGISTRATION)
