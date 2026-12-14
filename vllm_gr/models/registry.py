# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Registration and execution classification for vLLM-GR models."""

from __future__ import annotations

from dataclasses import dataclass, field

from vllm_gr.models.config.hstu import HSTUConfig


@dataclass(frozen=True)
class ModelRegistration:
    config_cls: type
    architectures: dict[str, str]
    max_ranking_uids: int | None = None
    publishes_ranking_attention_metadata: bool = False
    attention_backends: dict[str, str] = field(default_factory=dict)


MODEL_REGISTRY = {
    "hstu": ModelRegistration(
        config_cls=HSTUConfig,
        architectures={
            "HSTUForCausalLM": "vllm_gr.models.model.hstu:HSTUForCausalLM",
        },
        max_ranking_uids=1,
        publishes_ranking_attention_metadata=True,
        attention_backends={
            "cuda": (
                "vllm_gr.v1.attention.backends.cuda.hstu_attn."
                "CudaHSTUAttentionBackend"
            ),
            "ascend": (
                "vllm_gr.v1.attention.backends.ascend.hstu_attn."
                "AscendHSTUAttentionBackend"
            ),
        },
    ),
}


def ranking_model_registration(
    vllm_config: object | None,
) -> ModelRegistration | None:
    """Return ranking capabilities for the loaded model, if any."""
    model_config = getattr(vllm_config, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    return MODEL_REGISTRY.get(getattr(hf_config, "model_type", None))


def ranking_gr_model(vllm_config: object | None) -> bool:
    """Return whether the loaded model uses the vLLM-GR ranking lifecycle."""
    return ranking_model_registration(vllm_config) is not None


def get_model_attention_backend(vllm_config: object) -> type:
    """Resolve a registered model's backend for the active device."""
    from vllm.utils.import_utils import resolve_obj_by_qualname

    from vllm_gr.platforms import get_current_gr_platform

    registration = ranking_model_registration(vllm_config)
    if registration is None:
        raise ValueError("The loaded model has no vLLM-GR registration")
    platform = get_current_gr_platform()
    path = registration.attention_backends.get(platform.backend_id)
    if path is None:
        raise RuntimeError(
            f"{platform.backend_id} has no registered attention backend"
        )
    backend = resolve_obj_by_qualname(path)
    if not isinstance(backend, type):
        raise TypeError(f"Registered attention backend {path!r} is not a class")
    return backend


def register_ranking_gr_models() -> None:
    """Register GR models through the public Transformers and vLLM APIs."""

    from transformers import AutoConfig
    from vllm.model_executor.models import ModelRegistry

    supported_architectures = ModelRegistry.get_supported_archs()
    for model_type, registration in MODEL_REGISTRY.items():
        AutoConfig.register(model_type, registration.config_cls, exist_ok=True)
        for architecture, model_path in registration.architectures.items():
            if architecture in supported_architectures:
                continue
            ModelRegistry.register_model(architecture, model_path)
