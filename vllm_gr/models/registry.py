# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Model registration and shared candidate selection contracts."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import import_module
from typing import Any

CandidateRows = range | tuple[int, ...]
CandidateSelector = Callable[[Mapping[str, Any] | None, int], CandidateRows]


def load_target(target: str) -> Any:
    module, name = target.split(":")
    return getattr(import_module(module), name)


@dataclass(frozen=True)
class ScoringModelSpec:
    architecture: str
    model_type: str
    config_target: str
    model_target: str
    candidate_selector: str
    capabilities: tuple[str, ...] = ()
    kv_connector: str | None = None
    kv_capabilities: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.architecture or not self.model_type:
            raise ValueError("A scoring model requires an architecture and model type")
        targets = (self.config_target, self.model_target, self.candidate_selector)
        if self.kv_connector is not None:
            targets += (self.kv_connector,)
        elif self.kv_capabilities:
            raise ValueError("Scoring KV capabilities require a connector")
        for target in targets:
            if len(parts := target.split(":")) != 2 or not all(parts):
                raise ValueError(f"Invalid scoring import target {target!r}")
        capabilities = self.capabilities + self.kv_capabilities
        if any(not cap for cap in capabilities) or len(set(capabilities)) != len(capabilities):
            raise ValueError("Scoring capabilities must have unique non-empty identifiers")


_BY_ARCHITECTURE: dict[str, ScoringModelSpec] = {}
_BY_MODEL_TYPE: dict[str, ScoringModelSpec] = {}


def register_scoring_model(spec: ScoringModelSpec) -> None:
    by_architecture = _BY_ARCHITECTURE.get(spec.architecture)
    by_model_type = _BY_MODEL_TYPE.get(spec.model_type)
    if by_architecture == by_model_type == spec:
        return
    if by_architecture is not None or by_model_type is not None:
        raise ValueError(f"Conflicting scoring model registration for {spec.architecture!r}")

    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from vllm import ModelRegistry

    if spec.architecture in ModelRegistry.get_supported_archs():
        raise ValueError(f"Architecture {spec.architecture!r} is already registered with vLLM")
    if spec.model_type in CONFIG_MAPPING:
        raise ValueError(f"Model type {spec.model_type!r} is already registered with AutoConfig")
    config = load_target(spec.config_target)
    if config.model_type != spec.model_type:
        raise ValueError(f"Config {spec.config_target!r} declares a different model type")
    AutoConfig.register(spec.model_type, config)
    ModelRegistry.register_model(spec.architecture, spec.model_target)
    _BY_ARCHITECTURE[spec.architecture] = _BY_MODEL_TYPE[spec.model_type] = spec


def register_builtin_scoring_models() -> None:
    from vllm_gr.models.dlrm_v3_hstu import DLRM_V3_HSTU_SCORING
    from vllm_gr.models.hstu import HSTU_SCORING

    register_scoring_model(HSTU_SCORING)
    register_scoring_model(DLRM_V3_HSTU_SCORING)


def scoring_model_for_config(config: Any) -> ScoringModelSpec | None:
    model_config = getattr(config, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    model_type = getattr(hf_config, "model_type", None)
    spec = _BY_MODEL_TYPE.get(model_type)
    architectures = getattr(hf_config, "architectures", None) or ()
    declared = {arch for arch in architectures if arch in _BY_ARCHITECTURE}
    selected = getattr(model_config, "architecture", None)
    if spec is None and not declared and selected not in _BY_ARCHITECTURE:
        return None
    if spec is None or declared != {spec.architecture}:
        raise ValueError(f"Scoring model type {model_type!r} conflicts with {architectures!r}")
    if selected is not None and selected != spec.architecture:
        raise ValueError(
            f"Scoring model type {model_type!r} expects architecture {spec.architecture!r}, "
            f"but vLLM selected {selected!r}"
        )
    return spec


def select_candidate_rows(
    selector: CandidateSelector, extra: Mapping[str, Any] | None, length: int
) -> CandidateRows:
    rows = selector(extra, length)
    if isinstance(rows, range):
        valid = bool(rows) and 0 <= min(rows[0], rows[-1]) <= max(rows[0], rows[-1]) < length
    else:
        valid = (
            isinstance(rows, tuple)
            and bool(rows)
            and all(type(row) is int and 0 <= row < length for row in rows)
            and len(set(rows)) == len(rows)
        )
    if not valid:
        raise ValueError("Scoring adapter returned invalid candidate row indices")
    return rows
