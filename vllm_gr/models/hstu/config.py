# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration classes for the inference-only HSTU model."""

from typing import Any

from transformers.configuration_utils import PretrainedConfig

__all__ = ["HSTUConfig", "HSTUEmbeddingConfig", "RankingConfig"]


class HSTUEmbeddingConfig:
    def __init__(
        self,
        table_name: str = "",
        vocab_size: int = 0,
        dim: int = 0,
    ) -> None:
        self.table_name = table_name
        self.vocab_size = vocab_size
        self.dim = dim


class RankingConfig:
    def __init__(
        self,
        embedding_configs: list[dict[str, Any] | HSTUEmbeddingConfig] | None = None,
        prediction_head_act_type: str = "relu",
    ) -> None:
        self.embedding_configs = [
            config
            if isinstance(config, HSTUEmbeddingConfig)
            else HSTUEmbeddingConfig(**config)
            for config in (embedding_configs or [])
        ]
        self.prediction_head_act_type = prediction_head_act_type


class HSTUConfig(PretrainedConfig):
    model_type = "hstu"
    is_generative_recommend_model = True

    def __init__(
        self,
        hidden_size: int = 4096,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 16,
        head_dim: int = 256,
        layernorm_epsilon: float = 1e-7,
        residual: bool = True,
        has_ffn: bool = True,
        ffn_expand: int = 4,
        dropout_ratio: float = 0.0,
        num_experts: int | None = None,
        num_experts_per_tok: int | None = None,
        task_config: dict[str, Any] | RankingConfig | None = None,
        model_module_mapping: dict[str, str] | None = None,
        use_random_model: bool = False,
        **kwargs: Any,
    ) -> None:
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim
        self.layernorm_epsilon = layernorm_epsilon
        self.residual = residual
        self.has_ffn = has_ffn
        self.ffn_expand = ffn_expand
        self.dropout_ratio = dropout_ratio
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.task_config = (
            task_config
            if isinstance(task_config, RankingConfig)
            else RankingConfig(**(task_config or {}))
        )
        self.model_module_mapping = model_module_mapping
        self.use_random_model = use_random_model
        super().__init__(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the configuration."""
        config_dict = super().to_dict()
        task_config = self.task_config
        if isinstance(task_config, RankingConfig):
            config_dict["task_config"] = {
                "embedding_configs": [
                    {
                        "table_name": embedding.table_name,
                        "vocab_size": embedding.vocab_size,
                        "dim": embedding.dim,
                    }
                    for embedding in task_config.embedding_configs
                ],
                "prediction_head_act_type": task_config.prediction_head_act_type,
            }
        return config_dict
