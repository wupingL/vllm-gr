# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disallow_untyped_decorators=False

"""GR capability discovery remains independent of plugin initialization."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm_gr.models.registry import MODEL_REGISTRY, GRModelRegistry

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_registry_exposes_ranking_capability_and_adapter() -> None:
    config = {"model_type": "hstu", "architectures": ["HSTUForCausalLM"]}
    assert GRModelRegistry.get_supported_tasks(config) == ("ranking",)
    assert GRModelRegistry.get_supported_tasks({"model_type": "other", "architectures": []}) == ()
    registration = GRModelRegistry.resolve(config)
    assert registration.mode_type == "ranking"
    assert registration.input_adapter == "vllm_gr.models.adapters.hstu:HSTUInputAdapter"
    assert registration.architecture == "HSTUForCausalLM"
    assert len(MODEL_REGISTRY) >= 1


def test_registry_reads_model_directory_config(tmp_path: Path) -> None:
    import json

    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "hstu", "architectures": ["HSTUForCausalLM"]}),
        encoding="utf-8",
    )
    assert GRModelRegistry.get_supported_tasks(tmp_path) == ("ranking",)
    with pytest.raises(ValueError, match="no vLLM-GR registration"):
        GRModelRegistry.resolve({"model_type": "hstu", "architectures": ["Unknown"]})


@pytest.mark.parametrize(
    "architectures", [None, [], "HSTUForCausalLM", ["HSTUForCausalLM", "Other"], [None]]
)
def test_registry_rejects_missing_or_ambiguous_architectures(architectures: object) -> None:
    config = {"model_type": "hstu", "architectures": architectures}
    assert GRModelRegistry.get_supported_tasks(config) == ()
    with pytest.raises(ValueError, match="architecture"):
        GRModelRegistry.resolve(config)


def test_plugin_initialization_does_not_register_ranking_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr import plugin

    calls: list[str] = []

    class UnsupportedBackendError(Exception):
        pass

    def apply_patches(*, integration: object) -> int:
        calls.append("patches")
        return 0

    modules = {
        "vllm_gr.engine.startup": SimpleNamespace(
            configure_model_runner_default=lambda: calls.append("defaults")
        ),
        "vllm_gr.models.registry": SimpleNamespace(
            register_ranking_gr_models=lambda: calls.append("register")
        ),
        "vllm_gr.platforms": SimpleNamespace(
            get_current_gr_platform=lambda: SimpleNamespace(
                check_environment=lambda: calls.append("environment")
            )
        ),
        "vllm_gr.platforms.errors": SimpleNamespace(
            UnsupportedBackendError=UnsupportedBackendError
        ),
        "vllm_gr.patch": SimpleNamespace(
            re_apply_patches=apply_patches, get_last_beam_patch_report=lambda: None
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    state = plugin.initialize_runtime()
    assert state == {"patch_count": 0, "patches": {}}
    assert calls == ["defaults", "environment", "patches"]
