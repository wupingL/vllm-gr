# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only HSTU model compatible with HSTU checkpoints."""

from collections.abc import Iterable
from itertools import islice

import torch
import torch.nn.functional as F
from vllm.config import VllmConfig
from vllm.distributed import (
    divide,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import LayerNorm, RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import make_layers, maybe_prefix

from vllm_gr.models.hstu import (
    HSTU_ATTENTION,
    HSTU_PAGED_ATTENTION,
    candidate_rows,
    history_stage,
)
from vllm_gr.models.hstu.config import HSTUConfig, RankingConfig
from vllm_gr.models.score_pooler import TokenScorePooler
from vllm_gr.v1.attention.backends.hstu_attn import HSTUAttention, HSTUKernel, HSTULayout
from vllm_gr.v1.worker.runner_binding import scheduled_scoring_tokens, scoring_batch


def _input_layout(positions: torch.Tensor) -> HSTULayout:
    batch = scoring_batch.get()
    if batch is not None:
        if batch.offsets[-1] != positions.numel():
            raise ValueError("HSTU batch offsets do not match the V1 eager input")
        return batch.offsets, tuple(len(rows) for rows in batch.candidate_rows)
    if scheduled_scoring_tokens.get() is not None:
        raise RuntimeError("The HSTU V1 forward did not bind its candidate metadata")
    # Native profile inputs have zero targets and reset position per sequence.
    starts = [0] + [i for i, value in enumerate(positions.tolist()) if i and value == 0]
    return (*starts, positions.numel()), (0,) * len(starts)


@torch.no_grad()
def truncated_normal_(tensor, mean=0.0, std=0.02, lower=-2.0, upper=2.0):
    size = tensor.size()
    tmp = tensor.new_empty(size).normal_()
    tmp = tmp.clamp(min=lower, max=upper)
    tensor.copy_(tmp)
    tensor.mul_(std).add_(mean)


class HSTUEmbedding(torch.nn.Module):
    def __init__(
        self,
        hstu_config: HSTUConfig,
        task_config: RankingConfig,
    ):
        super().__init__()

        embedding_configs = task_config.embedding_configs
        self._embedding_dim = hstu_config.hidden_size
        self._dropout_rate = hstu_config.dropout_ratio
        self._feature_sum_dim = 0

        self._sum_vocab_size = 0
        self._feature_cnt = 0
        embedding_table_name = []
        for config in embedding_configs:
            if config.table_name not in embedding_table_name:
                self._sum_vocab_size += config.vocab_size
                self._feature_cnt += 1
                dim = config.dim
                embedding_table_name.append(config.table_name)
            if config.table_name == "item":
                self._feature_sum_dim += config.dim
        self._embedding_layer = torch.nn.Embedding(
            num_embeddings=self._sum_vocab_size,
            embedding_dim=dim,
        )

        # Multiple input feature embeddings are concatenated and
        # projected through a linear layer.
        self._emb_mlp = torch.nn.Linear(
            self._feature_sum_dim,
            self._embedding_dim
        )

        self._pos_emb = torch.nn.Embedding(
            num_embeddings=self._sum_vocab_size,
            embedding_dim=dim,
        )
        self._emb_dropout = torch.nn.Dropout(p=self._dropout_rate)

    def to_empty(self):

        @torch.no_grad()
        def init_embedding_weights(m):
            if isinstance(m, torch.nn.Embedding):
                truncated_normal_(m.weight, mean=0.0, std=0.02)

        self.apply(init_embedding_weights)

        torch.nn.init.normal_(self._emb_mlp.weight, mean=0.0, std=0.02)

    def process_embs(self, x, mlp, feature_cnt):
        B, D = x.shape
        assert B % feature_cnt == 0, \
            f"T must be divisible by {feature_cnt}, got {B}"

        N = B // feature_cnt
        x = x.view(N, feature_cnt, D)

        features = x[:, : feature_cnt - 1, :]  # (N, feature_cnt - 1, D)
        action = x[:, feature_cnt - 1:, :]  # (N, 1, D)

        features = features.view(
            N, (feature_cnt - 1) * D
        )  # (N, (feature_cnt - 1) * D))
        features = mlp(features)  # (N, D)
        features = features.unsqueeze(-2)  # (N, 1, D)

        result = torch.stack(
            [features, action],
            dim=1
        ).reshape(action.shape[0] * 2, D)

        return result

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor):
        num_tokens = input_ids.shape[0]
        pad = -num_tokens % self._feature_cnt
        if pad:
            # Use a nonzero action placeholder so the last real item stays
            # unmasked; discard the extra rows after embedding.
            input_ids = F.pad(input_ids, (0, pad), value=1)
            positions = torch.cat((positions, positions[-1:].expand(pad)))
        embs = self._embedding_layer(input_ids)
        # _emb_mlp is always created in __init__; removed hasattr check
        # (compile-unfriendly Python bool branch).
        embs = self.process_embs(embs, self._emb_mlp, self._feature_cnt)
        embs = embs * (self._embedding_dim**0.5)
        embs = embs + self._pos_emb(positions)
        embs = self._emb_dropout(embs)

        # Always compute mask — eliminates is_prefill branch.
        # During decode, action tokens are all non-zero, so mask is
        # all-ones and embs * mask == embs (semantically equivalent).
        action = input_ids[1::2]
        mask = (action != 0).unsqueeze(1).expand(-1, 2).reshape(-1, 1)
        embs = embs * mask

        return embs[:num_tokens]


class MLP(torch.nn.Module):  # type: ignore
    def __init__(
        self,
        in_size: int,
        activation: str = "relu",
    ) -> None:
        super().__init__()

        if activation == "relu":
            activation_fn = torch.nn.ReLU
        elif activation == "gelu":
            activation_fn = torch.nn.GELU
        else:
            raise ValueError(f"Activation function {activation} not supported")

        self.feed_forward = torch.nn.Linear(
            in_features=in_size,
            out_features=in_size
        )
        self.out_layer = torch.nn.Linear(in_features=in_size, out_features=1)
        self.layer_norm_1 = torch.nn.LayerNorm([in_size], eps=1e-7)
        self.layer_norm_2 = torch.nn.LayerNorm([in_size], eps=1e-7)
        self.act = activation_fn()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.act(self.feed_forward(self.layer_norm_1(x)))
        x = self.out_layer(self.layer_norm_2(x))
        x = torch.sigmoid(x)
        return x


class HSTUFFNSwiglu(torch.nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float, dtype):
        super().__init__()
        self.w13 = torch.nn.Linear(dim, 2* hidden_dim, bias=False, dtype=dtype)
        self.w2 = torch.nn.Linear(hidden_dim, dim, bias=False, dtype=dtype)
        self.act_fn = SiluAndMul()
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, x):
        x = self.w13(x)
        x = self.act_fn(x)
        x = self.w2(x)
        return self.dropout(x)


class HSTUInferLayer(torch.nn.Module):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
    ):
        super().__init__()
        config: HSTUConfig = vllm_config.model_config.hf_config
        self._embedding_dim: int = config.hidden_size
        self._linear_dim_per_head: int = config.head_dim
        self._num_heads: int = config.num_attention_heads
        self._eps = config.layernorm_epsilon
        self._residual = config.residual

        self._linear_dim = self._linear_dim_per_head * self._num_heads
        self._tp_size = get_tensor_model_parallel_world_size()
        self._tp_rank = get_tensor_model_parallel_rank()
        self._linear_dim_per_partition = divide(
            self._linear_dim, self._tp_size
        )

        self._uvqk_output_sizes = [self._linear_dim] * 4
        self._split_arg_list = [self._linear_dim_per_partition] * 4

        dtype = vllm_config.model_config.dtype

        # linear_uvqk
        self._linear_uvqk = MergedColumnParallelLinear(
            input_size=self._embedding_dim,
            output_sizes=self._uvqk_output_sizes,
            bias=False,
            skip_bias_add=False,
            params_dtype=dtype,
            quant_config=None,
            prefix=f"{prefix}.linear_uvqk",
            return_bias=False,
        )

        # input norm
        self._input_layernorm = LayerNorm(self._embedding_dim, self._eps)

        # prefix from make_layers: "model.layers.{idx}"
        # Attention prefix follows standard model naming: *.self_attn
        self.self_attn = HSTUAttention(config.hidden_size, config.num_attention_heads, config.head_dim)

        # output norm
        self._output_layernorm = LayerNorm(self._embedding_dim, self._eps)

        # linear_proj
        self._linear_proj = RowParallelLinear(
            input_size=self._linear_dim,
            output_size=self._embedding_dim,
            bias=True,
            input_is_parallel=True,
            reduce_results=True,
            params_dtype=dtype,
            quant_config=None,
            prefix=f"{prefix}.linear_proj",
            return_bias=False,
        )

        # ffn
        self.has_ffn = config.has_ffn
        if config.has_ffn:
            self.norm_ffn = RMSNorm(self._embedding_dim, self._eps)
            ffn_expand = config.ffn_expand
            self.feed_forward = HSTUFFNSwiglu(
                dim=self._embedding_dim,
                hidden_dim=self._embedding_dim * ffn_expand,
                dropout=config.dropout_ratio,
                dtype=dtype,
            )

    def forward(
        self,
        layer_input: torch.Tensor,
        layout: HSTULayout,
        kernel: HSTUKernel,
        **attention_options,
    ) -> torch.Tensor:
        normed_input = self._input_layernorm(layer_input)
        mixed_uvqk = self._linear_uvqk(normed_input)
        mixed_uvqk = F.silu(mixed_uvqk)
        user, value, query, key = torch.split(
            mixed_uvqk,
            self._split_arg_list,
            dim=-1
        )

        attn_output = self.self_attn(query, key, value, layout, kernel, **attention_options)
        attn_output = attn_output.view(-1, self._linear_dim_per_partition)

        # The output layernorm needs the complete attention output, so gather
        # the locally sharded attention result across the TP group.
        if self._tp_size > 1:
            attn_output = tensor_model_parallel_all_gather(attn_output)
        norm_output = self._output_layernorm(attn_output)
        norm_output = user * norm_output[:, \
            self._tp_rank* self._linear_dim_per_partition: \
            (self._tp_rank + 1)* self._linear_dim_per_partition].contiguous()
        layer_output = self._linear_proj(norm_output)

        if self.has_ffn:
            if self._residual:
                ffn_input, _ = self.norm_ffn(layer_output, layer_input)
            else:
                ffn_input = self.norm_ffn(layer_output)
            layer_output = self.feed_forward(ffn_input) + layer_output
        else:
            if self._residual:
                layer_output = layer_output + layer_input

        return layer_output


class HSTUModel(torch.nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        hf_config: HSTUConfig = vllm_config.model_config.hf_config
        hstu_config: HSTUConfig = hf_config
        task_config: RankingConfig = hf_config.task_config

        self.vllm_config = vllm_config
        self._embedding_dim = hstu_config.hidden_size

        # ── Embedding ──
        self._embedding_collection = HSTUEmbedding(hstu_config, task_config)
        self._embedding_collection.to_empty()

        # ── Transformer layers (make_layers for PP / offloading support) ──
        self.start_layer, self.end_layer, self.layers = make_layers(
            hstu_config.num_hidden_layers,
            lambda prefix: HSTUInferLayer(
                vllm_config=vllm_config,
                prefix=prefix,
            ),
            prefix=f"{prefix}.layers",
        )

        # ── Dense head ──
        self._dense_module = MLP(
            self._embedding_dim,
            task_config.prediction_head_act_type,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kernel: HSTUKernel,
        *,
        layout: HSTULayout | None = None,
        history_layers=None,
        save_history=None,
        paged_kernel=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        # ── 1. Embedding lookup ──
        layout = layout if layout is not None else _input_layout(positions)
        offsets, _ = layout
        embeddings = torch.cat([
            self._embedding_collection(input_ids[start:end], positions[start:end])
            for start, end in zip(offsets, offsets[1:])
        ])

        # ── 2. Layer loop ──
        hidden_states = embeddings
        for index, layer in enumerate(islice(self.layers, self.start_layer, self.end_layer)):
            hidden_states = layer(
                hidden_states, layout, kernel,
                save_history=save_history,
                history=None if history_layers is None else history_layers[index],
                paged_kernel=paged_kernel,
                block_size=self.vllm_config.cache_config.block_size,
            )

        # ── 3. Dense head — always execute ──
        dense_output = self._dense_module(hidden_states)

        return hidden_states, dense_output


class HSTUForCausalLM(torch.nn.Module):
    # Retain the checkpoint architecture name for native ModelRegistry lookup.
    is_pooling_model = True
    default_tok_pooling_type = "ALL"

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.config: HSTUConfig = vllm_config.model_config.hf_config
        self._attention_kernel: HSTUKernel | None = None
        self._paged_kernel = None
        self.pooler = TokenScorePooler(candidate_rows)
        self.model = HSTUModel(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
        )

    def bind_scoring_capabilities(self, capabilities: dict[str, HSTUKernel]) -> None:
        self._attention_kernel = capabilities[HSTU_ATTENTION]
        self._paged_kernel = capabilities.get(HSTU_PAGED_ATTENTION)
        if self._paged_kernel is not None and self.model.vllm_config.cache_config.block_size not in (32, 64):
            raise ValueError("HSTU PD split supports block size 32 or 64")

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model._embedding_collection._embedding_layer(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        **_kwargs,
    ) -> torch.Tensor:
        if (kernel := self._attention_kernel) is None:
            raise RuntimeError("HSTU attention was not bound by the scoring backend plan")
        with torch.inference_mode():
            batch = scoring_batch.get()
            stages = () if batch is None else tuple(map(history_stage, batch.metadata))
            if any(stage != 2 for stage, _, _ in stages):
                return self._forward_stages(input_ids, positions, kernel, batch, stages)
            _, dense_output = self.model(
                input_ids,
                positions=positions,
                kernel=kernel,
            )
        return dense_output

    def _forward_stages(self, input_ids, positions, kernel, batch, stages):
        from vllm.distributed.kv_transfer import get_kv_transfer_group

        from vllm_gr.models.hstu.kv_connector import HSTUKVConnector

        if self._paged_kernel is None:
            raise ValueError("Split HSTU requests require HSTUKVConnector")
        connector = get_kv_transfer_group()
        if not isinstance(connector, HSTUKVConnector):
            raise RuntimeError("HSTU history connector was not initialized")
        if batch.offsets[-1] != len(input_ids) or len(input_ids) != positions.numel():
            raise ValueError("HSTU batch offsets do not match the V1 eager input")

        results = []
        for start, end, rows, (stage, cache_id, history_length) in zip(
            batch.offsets[:-1], batch.offsets[1:], batch.candidate_rows, stages, strict=True
        ):
            length = end - start
            history = None
            saved = [] if stage == 0 else None
            segment_positions = positions[start:end]
            if stage == 1:
                if history_length + length > self.model.vllm_config.model_config.max_model_len:
                    raise ValueError("HSTU history and candidates exceed max_model_len")
                history = connector.load_history(
                    cache_id, history_length, self.model.end_layer - self.model.start_layer
                )
                segment_positions = segment_positions + history_length
            _, scores = self.model(
                input_ids[start:end], segment_positions, kernel,
                layout=((0, length), (0 if stage == 0 else len(rows),)),
                history_layers=history, save_history=saved, paged_kernel=self._paged_kernel,
            )
            if saved is not None:
                connector.publish_history(cache_id, length, saved)
            results.append(scores)
        return torch.cat(results)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        loaded_weights = set()
        model_module_mapping = self.config.model_module_mapping
        embedding_idx = 0
        uvqk_full_out = (
            self.config.head_dim * self.config.num_attention_heads * 4
        )
        uvqk_full_in = self.config.hidden_size
        for name, loaded_weight in weights:
            mapped_name = model_module_mapping.get(name) \
                if model_module_mapping else name
            if not mapped_name:
                continue
            if mapped_name not in params_dict and mapped_name.startswith("layers."):
                mapped_name = "model." + mapped_name
            if mapped_name in params_dict:
                param = params_dict[mapped_name]
                if "_linear_uvqk" in mapped_name:
                    if tuple(loaded_weight.shape) == (uvqk_full_in, uvqk_full_out):
                        loaded_weight = loaded_weight.T.contiguous()
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
                elif "_embedding_layer" in mapped_name:
                    embedding_cnt = loaded_weight.shape[0]
                    with torch.inference_mode():
                        param.data[
                            embedding_idx: embedding_idx + embedding_cnt
                        ].copy_(loaded_weight)
                    embedding_idx += embedding_cnt
                else:
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
                loaded_weights.add(mapped_name)
            elif "self_attn" not in mapped_name:
                raise ValueError(f"Unexpected HSTU checkpoint weight {name!r} ({mapped_name!r})")

        return loaded_weights
