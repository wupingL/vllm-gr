# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disallow_untyped_decorators=False

"""Small, deterministic model fixtures. No training artifacts or accelerator required."""

import pytest
import torch

from vllm_gr.models.config.hstu import HSTUConfig
from vllm_gr.models.model.hstu import HSTUForCausalLM


@pytest.fixture
def tiny_hstu_config() -> HSTUConfig:
    return HSTUConfig(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        head_dim=64,
        num_position_buckets=64,
        num_time_buckets=8,
        preprocessor_hidden_dim=8,
        action_embedding_dim=2,
        action_weights=[1, 2, 4],
        task_config={
            "user_embedding_min_length": 2,
            "embedding_configs": [
                {"table_name": "item", "vocab_size": 64, "dim": 4},
                {"table_name": "user", "vocab_size": 16, "dim": 3},
                {"table_name": "category", "vocab_size": 8, "dim": 2},
            ],
        },
    )


@pytest.fixture
def hstu_checkpoint(tiny_hstu_config: HSTUConfig) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(91)
    model = HSTUForCausalLM(tiny_hstu_config)
    data: dict[str, torch.Tensor] = {}
    for name, value in model.state_dict().items():
        if value.is_floating_point():
            value = torch.empty_like(value).uniform_(-0.25, 0.25, generator=generator)
        # Existing converters store the two final MLPs under this prefix.
        name = name.replace("model._prediction_head.", "_dense_module.")
        data[name] = value
    return data
