# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""HF configuration for the MLCommons DLRM-v3 pooling adapter."""

from math import isfinite

from transformers.configuration_utils import PretrainedConfig

from vllm_gr.models.dlrm_v3_hstu import DLRM_V3_HSTU_SCORING, MLCOMMONS_REVISION, SPARSE_VERSION


class DLRMv3HSTUConfig(PretrainedConfig):
    model_type = DLRM_V3_HSTU_SCORING.model_type

    def __init__(
        self,
        *,
        hidden_size: int = 512,
        num_attention_heads: int = 4,
        num_hidden_layers: int = 5,
        head_dim: int = 128,
        value_head_dim: int = 128,
        embedding_dim: int = 512,
        preprocessor_dim: int = 256,
        max_position_embeddings: int = 16384,
        max_candidates: int = 2048,
        sparse_seed: int = 42,
        sparse_scale: float = 0.02,
        sparse_version: str = SPARSE_VERSION,
        dense_checkpoint_id: str | None = None,
        mlcommons_revision: str = MLCOMMONS_REVISION,
        **kwargs,
    ):
        sizes = (
            hidden_size,
            num_attention_heads,
            num_hidden_layers,
            head_dim,
            value_head_dim,
            embedding_dim,
            preprocessor_dim,
            max_position_embeddings,
            max_candidates,
        )
        if any(type(size) is not int or size < 1 for size in sizes):
            raise ValueError("DLRM-v3 dimensions and limits must be positive integers")
        if max_candidates >= max_position_embeddings:
            raise ValueError("DLRM-v3 candidate limit must leave room for context and history")
        if (
            type(sparse_seed) is not int
            or not 0 <= sparse_seed < 2**64
            or not isfinite(sparse_scale)
            or not 0 < sparse_scale <= 65504
        ):
            raise ValueError("Invalid DLRM-v3 random embedding seed or scale")
        if sparse_version != SPARSE_VERSION:
            raise ValueError(f"Unsupported DLRM-v3 sparse version {sparse_version!r}")
        if mlcommons_revision != MLCOMMONS_REVISION:
            raise ValueError(f"Unsupported MLCommons DLRM-v3 revision {mlcommons_revision!r}")
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.head_dim = head_dim
        self.value_head_dim = value_head_dim
        self.embedding_dim = embedding_dim
        self.preprocessor_dim = preprocessor_dim
        self.max_position_embeddings = max_position_embeddings
        self.max_candidates = max_candidates
        self.sparse_seed = sparse_seed
        self.sparse_scale = sparse_scale
        self.sparse_version = sparse_version
        self.dense_checkpoint_id = dense_checkpoint_id
        self.mlcommons_revision = mlcommons_revision
        self.vocab_size = kwargs.pop("vocab_size", 1)
        kwargs.setdefault("architectures", [DLRM_V3_HSTU_SCORING.architecture])
        super().__init__(**kwargs)
