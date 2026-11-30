# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Normalize engine inputs and admit plans without storing provider state."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, replace
from enum import Enum
from importlib import metadata
from typing import Any

from vllm_gr.config.backend_plan import (
    BACKEND_PLAN_KEY,
    BackendPlan,
    BackendRequest,
    PlanData,
)
from vllm_gr.models.registry import scoring_model_for_config

from .loader import external_provider_entry_points

BACKEND_OPTIONS_KEY = "vllm_gr_backend_options"

# Only settings common to every rank belong in the engine fingerprint. Native
# allocation results, device ordinals, rank IDs and handles deliberately do not.
_NATIVE_FIELDS = {
    "model_config": (
        "dtype",
        "quantization",
        "max_model_len",
        "is_encoder_decoder",
        "is_hybrid",
        "is_multimodal_model",
    ),
    "cache_config": ("block_size", "cache_dtype", "enable_prefix_caching"),
    "scheduler_config": (
        "async_scheduling",
        "enable_chunked_prefill",
        "max_num_seqs",
        "max_num_batched_tokens",
        "long_prefill_token_threshold",
    ),
    "parallel_config": (
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "data_parallel_size",
        "decode_context_parallel_size",
        "prefill_context_parallel_size",
        "use_ubatching",
    ),
}


def _primitive(value: Any) -> Any:
    if isinstance(value, Enum):
        return _primitive(value.value)
    if isinstance(value, Mapping):
        return {key: _primitive(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_primitive(item) for item in value]
    return value


def _version(distribution: str | None) -> str | None:
    if distribution is None:
        return None
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def provider_compatibility(provider: Any) -> PlanData:
    """Capture versions outside resolve(), which must be pure."""
    from vllm_gr.version import __version__

    distributions = []
    for entry in external_provider_entry_points():
        if entry.name == provider.backend_id and entry.dist is not None:
            distributions.append((entry.dist.metadata["Name"], entry.dist.version))
    return PlanData(
        {
            "gr": __version__,
            "vllm": _version("vllm"),
            "vendor_distribution": getattr(provider, "vendor_distribution", None),
            "vendor": _version(getattr(provider, "vendor_distribution", None)),
            "provider_distributions": sorted(distributions),
            "provider_class": f"{type(provider).__module__}.{type(provider).__qualname__}",
            "adapter_revision": getattr(provider, "adapter_revision", "legacy-v2"),
        }
    )


def _validate_scoring_config(config: Any) -> None:
    model, scheduler, cache, parallel = (
        config.model_config,
        config.scheduler_config,
        config.cache_config,
        config.parallel_config,
    )
    if (
        getattr(config, "use_v2_model_runner", False)
        or model.runner_type != "pooling"
        or not model.enforce_eager
        or scheduler.enable_chunked_prefill
        or cache.enable_prefix_caching
        or any(
            getattr(parallel, name, 1) != 1
            for name in (
                "tensor_parallel_size",
                "pipeline_parallel_size",
                "data_parallel_size",
                "prefill_context_parallel_size",
                "decode_context_parallel_size",
            )
        )
    ):
        raise ValueError("GR scoring requires single-device V1 eager pooling with complete prompts")


def normalize_backend_request(config: Any, provider: Any) -> BackendRequest:
    from vllm_gr.config import GRConfig

    native: dict[str, Any] = {}
    for section, fields in _NATIVE_FIELDS.items():
        source = getattr(config, section, None)
        values = {name: _primitive(getattr(source, name, None)) for name in fields}
        # torch.dtype is deliberately encoded by its stable public name, never
        # by a general default=str serializer for arbitrary runtime objects.
        if section == "model_config" and values["dtype"] is not None:
            values["dtype"] = str(values["dtype"])
        native[section] = values
    native["use_v2_model_runner"] = bool(getattr(config, "use_v2_model_runner", False))
    model = getattr(config, "model_config", None)
    text_config = getattr(model, "hf_text_config", None)
    native["geometry"] = {
        key: getattr(text_config, key, None)
        for key in (
            "hidden_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "num_hidden_layers",
            "vocab_size",
        )
    }
    if (scoring := scoring_model_for_config(config)) is not None:
        _validate_scoring_config(config)
        scoring_fields = asdict(scoring)
        transfer = getattr(config, "kv_transfer_config", None)
        if transfer is not None:
            target = f"{transfer.kv_connector_module_path}:{transfer.kv_connector}"
            if target != scoring.kv_connector:
                raise ValueError("The scoring model does not support the selected KV connector")
            scoring_fields["capabilities"] += scoring.kv_capabilities
            native["scoring_transfer"] = {
                "connector": target,
                "role": transfer.kv_role,
                "options": transfer.kv_connector_extra_config,
            }
        native["scoring"] = _primitive(scoring_fields)
    additional = getattr(config, "additional_config", None)
    options = additional.get(BACKEND_OPTIONS_KEY, {}) if isinstance(additional, Mapping) else {}
    gr = GRConfig.from_vllm_config(config)
    gr_fields = asdict(gr)
    gr_fields["beam_execution_mode"] = "v1" if gr.beam_max_width is not None else None
    return BackendRequest(
        config=PlanData(_primitive(gr_fields)),
        native=PlanData(native),
        compatibility=provider_compatibility(provider),
        options=PlanData(options),
    )


def resolve_backend_plan(provider: Any, request: BackendRequest) -> BackendPlan:
    from .services import planning_provider

    plan = planning_provider(provider).resolve(request)
    if not isinstance(plan, BackendPlan):
        raise TypeError("Backend resolve() must return BackendPlan")
    if (plan.backend_id, plan.provider_api_version, plan.request) != (
        provider.backend_id,
        provider.api_version,
        request,
    ):
        raise ValueError("Backend resolve() changed request or provider identity")
    scoring = request.native.to_dict().get("scoring")
    if scoring is not None:
        if request.uses_beam_v1 or request.uses_custom_attention or request.has_constraint_table:
            raise ValueError("GR scoring requires native pooling without Beam services")
        supported = getattr(provider, "scoring_capabilities", {})
        missing = set(scoring["capabilities"]) - supported.keys()
        if missing:
            raise ValueError(
                f"Backend {provider.backend_id!r} lacks scoring capabilities {sorted(missing)}"
            )
        choices = plan.choices.to_dict()
        choices["scoring_capabilities"] = {
            name: supported[name] for name in scoring["capabilities"]
        }
        plan = replace(plan, choices=PlanData(choices))
    return plan


def normalize_worker_backend_request(
    config: Any, provider: Any, admitted_plan: BackendPlan
) -> BackendRequest:
    """Compare admission inputs while allowing native model-length autofit."""
    request = normalize_backend_request(config, provider)
    native = request.native.to_dict()
    model = native["model_config"]
    admitted_model = admitted_plan.request.native.to_dict().get("model_config", {})
    admitted_length = (
        admitted_model.get("max_model_len") if isinstance(admitted_model, Mapping) else None
    )
    actual_length = model["max_model_len"]
    if (
        type(admitted_length) is int
        and type(actual_length) is int
        and 0 < actual_length <= admitted_length
    ):
        # The plan retains the admitted limit; native load/profiling may fit a
        # smaller runtime allocation before first bind or a later full reload.
        # Do not overwrite the live config: validate_worker sees its actual size.
        # Increases, invalid lengths and every other input remain fingerprinted.
        model["max_model_len"] = admitted_length
        request = replace(request, native=PlanData(native))
    return request


def admit_backend_plan(config: Any) -> BackendPlan | None:
    """Attach only serializable plan data after EngineArgs has normalized GR."""
    from vllm_gr.config import GRConfig

    from .loader import activate_current_backend

    gr = GRConfig.from_vllm_config(config)
    if not gr.enabled and gr.beam_max_width is None and scoring_model_for_config(config) is None:
        additional = getattr(config, "additional_config", None)
        if isinstance(additional, Mapping) and additional.get(BACKEND_OPTIONS_KEY):
            raise ValueError("Backend options require an enabled GR engine")
        if isinstance(additional, Mapping) and BACKEND_PLAN_KEY in additional:
            config.additional_config = {
                key: value for key, value in additional.items() if key != BACKEND_PLAN_KEY
            }
        return None
    provider = activate_current_backend()
    plan = resolve_backend_plan(provider, normalize_backend_request(config, provider))
    additional = getattr(config, "additional_config", None)
    if additional is not None and not isinstance(additional, Mapping):
        raise TypeError("Backend plans require mapping additional_config")
    config.additional_config = {**(additional or {}), BACKEND_PLAN_KEY: plan.to_wire()}
    return plan
