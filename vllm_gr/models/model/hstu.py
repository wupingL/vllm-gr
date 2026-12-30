# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Single-device HSTU ranking over packed, explicitly prepared features."""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from vllm_gr.models.adapters.hstu import HSTUModelInputs
from vllm_gr.models.config.hstu import HSTUConfig
from vllm_gr.models.embedding.hstu import (
    EmbeddingProvider,
    HSTULookupResult,
    LocalHSTUEmbeddingProvider,
)
from vllm_gr.v1.attention.backends.hstu_metadata import (
    HSTUAttentionMetadata,
    build_hstu_attention_metadata,
)

_WEIGHT_CHUNK_ELEMENTS = 1 << 20


class _SwishLayerNormMLP(nn.Sequential):
    """DLRMv3 MLP with x * sigmoid(nn.LayerNorm(x)) between projections."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        output_norm: bool = True,
    ) -> None:
        super().__init__(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
        )
        if output_norm:
            self.append(nn.LayerNorm(output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self[0](x)
        x = x * torch.sigmoid(self[1](x))
        x = self[2](x)
        return self[3](x) if len(self) > 3 else x


class HSTUEmbedding(nn.Module):
    def __init__(self, hstu_config: HSTUConfig) -> None:
        super().__init__()
        item_config = hstu_config.embedding_config("item")
        user_config = hstu_config.embedding_config("user")
        category_config = hstu_config.embedding_config("category")
        self._item_embedding = nn.Embedding(item_config.vocab_size, item_config.dim)
        self._user_embedding = nn.Embedding(user_config.vocab_size, user_config.dim)
        self._category_embedding = nn.Embedding(category_config.vocab_size, category_config.dim)


class _MultitaskModule(nn.Module):
    """Keep the checkpoint's _multitask_module._prediction_module prefix."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self._prediction_module = _SwishLayerNormMLP(hidden_size, 512, 1, False)

    def forward(self, combined: torch.Tensor) -> torch.Tensor:
        # Keep distinct high logits from rounding to the same FP16/BF16 score.
        return torch.sigmoid(self._prediction_module(combined).float())


class HSTUPredictionHead(nn.Module):
    def __init__(self, hstu_config: HSTUConfig) -> None:
        super().__init__()
        candidate_embedding_dim = (
            hstu_config.embedding_config("item").dim + hstu_config.embedding_config("category").dim
        )
        self._item_embedding_mlp = _SwishLayerNormMLP(
            candidate_embedding_dim, 512, hstu_config.hidden_size
        )
        self._multitask_module = _MultitaskModule(hstu_config.hidden_size)

    def forward(
        self,
        user_embeddings: torch.Tensor,
        item_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        item_embeddings = self._item_embedding_mlp(item_embeddings)
        return self._multitask_module(user_embeddings * item_embeddings)


def _attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    metadata: HSTUAttentionMetadata,
    scale: float,
) -> torch.Tensor:
    # Import only when HSTU actually executes. Other ranking families do not
    # need the CUDA extension, FlashAttention, or the native model runner.
    from vllm_gr.v1.attention.backends.cuda.hstu_attn import cuda_hstu_attention

    return cuda_hstu_attention(query, key, value, metadata, scale)


class HSTUInferLayer(nn.Module):
    """One full-width STU layer. A single device owns all projection shards."""

    def __init__(self, config: HSTUConfig) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        self.heads = config.num_attention_heads
        width = self.head_dim * self.heads
        self._linear_uvqk = nn.Linear(config.hidden_size, 4 * width)
        self._input_layernorm = nn.LayerNorm(config.hidden_size, config.layernorm_epsilon)
        self._output_layernorm = nn.LayerNorm(width, config.layernorm_epsilon)
        self._linear_proj = nn.Linear(3 * width, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, metadata: HSTUAttentionMetadata) -> torch.Tensor:
        uvqk = self._linear_uvqk(self._input_layernorm(x))
        user, value, query, key = uvqk.chunk(4, dim=-1)
        user = F.silu(user)
        # Splitting leaves strides across all four projections. The fused
        # kernel requires packed [tokens, heads, head_dim] inputs.
        shape = (metadata.packed_tokens, self.heads, self.head_dim)
        attn = _attention(
            query.view(shape).contiguous(),
            key.view(shape).contiguous(),
            value.view(shape).contiguous(),
            metadata,
            1.0 / math.sqrt(self.head_dim),
        ).flatten(1)
        output = torch.cat((user, attn, user * self._output_layernorm(attn)), dim=-1)
        return x + self._linear_proj(output)


class _ActionEncoder(nn.Module):
    _combined_action_weights: torch.Tensor

    def __init__(self, config: HSTUConfig) -> None:
        super().__init__()
        action_weights = list(config.action_weights)
        self.register_buffer("_combined_action_weights", torch.tensor(action_weights))
        self._action_embedding_table = nn.Parameter(
            torch.empty(len(action_weights), config.action_embedding_dim)
        )
        self._target_action_embedding_table = nn.Parameter(
            torch.empty(1, len(action_weights) * config.action_embedding_dim)
        )

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        exploded = (actions.unsqueeze(-1) & self._combined_action_weights) > 0
        return (exploded.unsqueeze(-1) * self._action_embedding_table).flatten(-2, -1)


class _InputPreprocessor(nn.Module):
    def __init__(self, config: HSTUConfig) -> None:
        super().__init__()
        hidden_dim = config.preprocessor_hidden_dim
        embedding_dim = config.hidden_size
        item_dim = config.embedding_config("item").dim
        category_dim = config.embedding_config("category").dim
        user_dim = config.embedding_config("user").dim
        self._content_embedding_mlp = _SwishLayerNormMLP(item_dim, hidden_dim, embedding_dim)
        self._additional_embedding_mlp = _SwishLayerNormMLP(category_dim, hidden_dim, embedding_dim)
        self._action_encoder = _ActionEncoder(config)
        self._action_embedding_mlp = _SwishLayerNormMLP(
            len(config.action_weights) * config.action_embedding_dim,
            hidden_dim,
            embedding_dim,
        )
        self._batched_contextual_linear = nn.Linear(user_dim, embedding_dim)
        self._user_embedding_min_length = config.task_config.user_embedding_min_length

    def forward(
        self,
        features: HSTUModelInputs,
        embedded: HSTULookupResult,
        feature_candidates: torch.Tensor,
        lengths: torch.Tensor,
        rows: torch.Tensor,
        columns: torch.Tensor,
    ) -> torch.Tensor:
        actions = torch.tensor(features.actions, dtype=torch.long, device=lengths.device)
        action_vectors = self._action_encoder(actions)
        target = self._action_encoder._target_action_embedding_table
        action_vectors.index_copy_(
            0, feature_candidates, target.expand(len(feature_candidates), -1)
        )
        output = self._content_embedding_mlp(embedded.item_embeddings)
        output = output + self._additional_embedding_mlp(embedded.category_embeddings)
        output = output + self._action_embedding_mlp(action_vectors)

        # Preserve the checkpoint's user gate on H+C, including candidates.
        keep_user = (lengths >= self._user_embedding_min_length).unsqueeze(-1)
        contextual = self._batched_contextual_linear(
            embedded.user_embeddings.masked_fill(~keep_user, 0)
        )
        # Insert exactly one context per row. The remaining tokens refer
        # to the original packed features without padded columns.
        flat = torch.arange(len(rows), device=rows.device)
        indices = torch.where(columns == 0, len(output) + rows, flat - rows - 1)
        return torch.cat((output, contextual), dim=0).index_select(0, indices)


class _PositionalEncoder(nn.Module):
    def __init__(self, config: HSTUConfig) -> None:
        super().__init__()
        embedding_dim = config.hidden_size
        self.num_position_buckets = config.num_position_buckets
        self.num_time_buckets = config.num_time_buckets
        self._position_embeddings_weight = nn.Parameter(
            torch.empty(self.num_position_buckets, embedding_dim)
        )
        self._timestamp_embeddings_weight = nn.Parameter(
            torch.empty(self.num_time_buckets + 1, embedding_dim)
        )

    def forward(
        self,
        embeddings: torch.Tensor,
        columns: torch.Tensor,
        histories: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Context is position 0. History runs backwards from H+1 to 2.
        # Every candidate uses position 1 and the last history timestamp.
        positions = (histories + 1 - columns).clamp_min(0) + 1
        positions = positions.masked_fill(columns == 0, 0).clamp_max(self.num_position_buckets - 1)
        query_time = 2 * (histories - 1).clamp_min(0)
        timestamps = torch.minimum(2 * (columns - 1).clamp_min(0), query_time)
        time_buckets = (
            torch.sqrt((query_time - timestamps).clamp_min(1e-6) / 60.0)
            .int()
            .clamp(0, self.num_time_buckets)
        )
        hidden_states = (
            embeddings * math.sqrt(embeddings.shape[-1])
            + self._position_embeddings_weight[positions]
            + self._timestamp_embeddings_weight[time_buckets]
        )
        return hidden_states, timestamps


class _OutputPostprocessor(nn.Module):
    _period_units: torch.Tensor
    _units_per_period: torch.Tensor

    def __init__(self, config: HSTUConfig) -> None:
        super().__init__()
        embedding_dim = config.hidden_size
        self.register_buffer("_period_units", torch.tensor([[3600, 86400]], dtype=torch.int64))
        self.register_buffer("_units_per_period", torch.tensor([[24, 7]], dtype=torch.int64))
        self._time_feature_combiner = nn.Linear(embedding_dim + 4, embedding_dim)
        self._layer_norm = nn.LayerNorm(embedding_dim, eps=1e-5)

    def forward(
        self,
        embeddings: torch.Tensor,
        timestamps: torch.Tensor,
    ) -> torch.Tensor:
        timestamps = timestamps.to(torch.int64)
        units = torch.div(timestamps[..., None], self._period_units, rounding_mode="floor")
        remainder = torch.remainder(units, self._units_per_period)
        elapsed = (
            remainder.to(torch.float32) / self._units_per_period.to(torch.float32) * 2.0 * math.pi
        )
        time_features = (
            torch.view_as_real(torch.polar(torch.ones_like(elapsed), elapsed))
            .flatten(-2)
            .to(embeddings.dtype)
        )
        return self._layer_norm(
            self._time_feature_combiner(torch.cat((embeddings, time_features), dim=-1))
        )


class HSTUDenseModule(nn.Module):
    """Fuse the batch, run one backbone pass and score both candidate branches."""

    def __init__(self, config: HSTUConfig) -> None:
        super().__init__()
        self._input_preprocessor = _InputPreprocessor(config)
        self._positional_encoder = _PositionalEncoder(config)
        self.layers = nn.ModuleList(HSTUInferLayer(config) for _ in range(config.num_hidden_layers))
        self._output_postprocessor = _OutputPostprocessor(config)
        self._prediction_head = HSTUPredictionHead(config)

    def forward_ranking(
        self,
        features: HSTUModelInputs,
        embedded: HSTULookupResult,
    ) -> torch.Tensor:
        device = embedded.item_embeddings.device
        metadata = build_hstu_attention_metadata(
            features.folded_lengths,
            features.candidate_num,
            context_len=1,
            device=device,
            backbone_offsets=features.backbone_offsets,
        )
        lengths = torch.tensor(features.folded_lengths, device=device, dtype=torch.long)
        feature_candidates = torch.tensor(features.feature_candidate_indices, device=device)
        backbone_candidates = torch.tensor(features.backbone_candidate_indices, device=device)
        rows = torch.repeat_interleave(
            torch.arange(len(lengths), device=device),
            lengths + 1,
            output_size=metadata.packed_tokens,
        )
        columns = torch.arange(metadata.packed_tokens, device=device) - metadata.cu_seqlens_q[rows]
        histories = (lengths - metadata.num_targets)[rows]
        hidden = self._input_preprocessor(
            features, embedded, feature_candidates, lengths, rows, columns
        )
        hidden, timestamps = self._positional_encoder(hidden, columns, histories)
        for layer in self.layers:
            hidden = layer(hidden, metadata)
        users = self._output_postprocessor(
            hidden.index_select(0, backbone_candidates),
            timestamps.index_select(0, backbone_candidates),
        )
        # Item-side MLP consumes the original lookup vectors. Never reuse
        # the context- and action-conditioned hidden states for this branch.
        items = torch.cat(
            (
                embedded.item_embeddings.index_select(0, feature_candidates),
                embedded.category_embeddings.index_select(0, feature_candidates),
            ),
            dim=-1,
        )
        return self._prediction_head(users, items)


class HSTUForCausalLM(nn.Module):
    """Checkpoint-compatible architecture for the standalone ranking worker."""

    def __init__(self, config: HSTUConfig) -> None:
        super().__init__()
        self.config = config
        self._embedding_collection = HSTUEmbedding(config)
        self.model = HSTUDenseModule(config)
        self.provider: EmbeddingProvider | None = None

    @torch.inference_mode()
    def forward_ranking(self, inputs: HSTUModelInputs) -> torch.Tensor:
        if not isinstance(inputs, HSTUModelInputs):
            raise ValueError("missing HSTU ranking input metadata")
        inputs.validate_metadata()
        if self.provider is None:
            raise RuntimeError("HSTU model weights have not been loaded")
        embedded = self.provider.lookup(inputs)
        return self.model.forward_ranking(inputs, embedded)

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Stream the converted checkpoint directly into the final tensors.

        Fail closed until every dense tensor, persistent buffer and table
        has been loaded. No random or partially initialized fallback is used.
        """
        self.provider = None
        if self.config.use_random_model:
            raise ValueError("HSTU requires an explicit checkpoint, not use_random_model")
        tensors = self.state_dict()
        loaded: set[str] = set()
        for source, weight in weights:
            name = source
            if name.startswith("_dense_module."):
                name = "model._prediction_head." + name.removeprefix("_dense_module.")
            if name not in tensors:
                raise ValueError(f"unknown HSTU checkpoint tensor {source!r}")
            if name in loaded:
                raise ValueError(f"duplicate HSTU checkpoint tensor {source!r}")
            target = tensors[name]
            if target.shape != weight.shape:
                raise ValueError(
                    f"HSTU {source} expected shape {tuple(target.shape)}, got {tuple(weight.shape)}"
                )
            if target.is_floating_point():
                if not weight.is_floating_point():
                    raise ValueError(f"HSTU {source} must be floating point")
                if "._linear_uvqk." in name:
                    for dest, shard in zip(target.chunk(4), weight.chunk(4), strict=True):
                        _copy_float_weight(dest, shard, source)
                elif name.endswith("._linear_proj.weight"):
                    _copy_float_weight(target, _repack_stu_output_weight(weight, tp_size=1), source)
                else:
                    _copy_float_weight(target, weight, source)
            else:
                if name.endswith("._combined_action_weights"):
                    if weight.tolist() != self.config.action_weights:
                        raise ValueError("checkpoint action_weights do not match HSTU config")
                elif not torch.equal(weight, weight.long()) or not bool((weight > 0).all()):
                    raise ValueError(f"HSTU {source} must contain positive integers")
                target.copy_(weight)
            loaded.add(name)
        missing = tensors.keys() - loaded
        if missing:
            raise ValueError(f"missing HSTU checkpoint tensors: {sorted(missing)}")
        tables = self._embedding_collection
        self.provider = LocalHSTUEmbeddingProvider(
            self.config,
            item_weight=tables._item_embedding.weight,
            user_weight=tables._user_embedding.weight,
            category_weight=tables._category_embedding.weight,
        )
        return loaded


def _copy_float_weight(target: torch.Tensor, weight: torch.Tensor, source: str) -> None:
    """Bound both the cast and finiteness mask, even for strided checkpoint views."""
    if weight.numel() > _WEIGHT_CHUNK_ELEMENTS:
        # Split into views before casting. Flattening a strided table can copy it all.
        dim = weight.shape.index(max(weight.shape))
        for dest, chunk in zip(target.chunk(2, dim), weight.chunk(2, dim), strict=True):
            _copy_float_weight(dest, chunk, source)
        return

    converted = weight.to(dtype=target.dtype)
    if not torch.isfinite(converted).all():
        raise ValueError(f"HSTU {source} must contain finite values in {target.dtype}")
    target.copy_(converted)


def _repack_stu_output_weight(
    weight: torch.Tensor,
    tp_size: int,
) -> torch.Tensor:
    """Reorder the ``[user | attention | product]`` columns into per-rank blocks.

    The standalone worker loads the full projection with tp_size=1. Keep
    the original sharded layout conversion for checkpoint compatibility.
    """

    groups = 3
    if weight.ndim != 2 or weight.shape[1] % (groups * tp_size):
        raise ValueError(
            "HSTU output weight must be a matrix with input width divisible by "
            f"3 * tp_size ({groups * tp_size}), got shape {tuple(weight.shape)}"
        )
    if tp_size == 1:
        return weight
    per_group = weight.shape[1] // groups
    per_rank = per_group // tp_size
    blocks = []
    for rank in range(tp_size):
        for group in range(groups):
            start = group * per_group + rank * per_rank
            blocks.append(weight[:, start : start + per_rank])
    return torch.cat(blocks, dim=1)
