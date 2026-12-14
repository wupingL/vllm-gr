# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Platform-neutral dense HSTU ranking attention contracts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

import torch
from vllm.config.cache import CacheDType
from vllm.v1.attention.backend import AttentionBackend, AttentionImpl, AttentionType, MultipleOf

HSTU_RANKING_METADATA_KEY = "hstu_ranking"


@dataclass(frozen=True)
class HSTURankingMetadata:
    """Fields consumed by dense HSTU ranking layers."""

    num_targets: torch.Tensor
    uids: tuple[int, ...]
    query_start_loc: tuple[int, ...]
    cu_seqlens_q: torch.Tensor
    max_seq_len: int


def build_hstu_ranking_metadata(
    query_start_loc: torch.Tensor,
    num_targets: torch.Tensor,
    uids: tuple[int, ...],
    context_len: int,
    device: torch.device,
) -> HSTURankingMetadata:
    target_count = int(num_targets.numel())
    if target_count <= 0 or len(uids) != target_count:
        raise ValueError("HSTU ranking metadata requires one UID per request")
    raw_starts = tuple(
        int(value) for value in query_start_loc[: target_count + 1].tolist()
    )
    targets_cpu = [int(value) for value in num_targets.tolist()]
    folded = []
    for start, end, target in zip(
        raw_starts[:-1], raw_starts[1:], targets_cpu, strict=True
    ):
        history_tokens = end - start - target
        if history_tokens < 0 or history_tokens % 2:
            raise ValueError("HSTU history must be [item, action] pairs")
        folded.append(history_tokens // 2 + target + context_len)
    offsets = [0]
    for length in folded:
        offsets.append(offsets[-1] + length)
    return HSTURankingMetadata(
        num_targets=num_targets.to(device=device, dtype=torch.int32),
        uids=tuple(int(uid) for uid in uids),
        query_start_loc=raw_starts,
        cu_seqlens_q=torch.tensor(offsets, dtype=torch.int32, device=device),
        max_seq_len=max(folded),
    )


def attach_hstu_ranking_metadata(metadata, ranking: HSTURankingMetadata) -> None:
    additional = getattr(metadata, "additional_metadata", None)
    additional = dict(additional) if isinstance(additional, Mapping) else {}
    additional[HSTU_RANKING_METADATA_KEY] = ranking
    metadata.additional_metadata = additional


def get_hstu_ranking_metadata(metadata) -> HSTURankingMetadata | None:
    additional = getattr(metadata, "additional_metadata", None)
    if not isinstance(additional, Mapping):
        return None
    ranking = additional.get(HSTU_RANKING_METADATA_KEY)
    return ranking if isinstance(ranking, HSTURankingMetadata) else None


def find_hstu_ranking_metadata(metadata_map) -> HSTURankingMetadata | None:
    if not isinstance(metadata_map, Mapping):
        return None
    return next(
        (
            ranking
            for metadata in metadata_map.values()
            if (ranking := get_hstu_ranking_metadata(metadata)) is not None
        ),
        None,
    )


class HSTUAttentionMetadataBuilderMixin:
    """Attach the common ranking layout after a vendor metadata build."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.aot_schedule = False
        self._ranking = None
        self._ranking_context_len_cache = None

    def set_ranking_params(self, ranking) -> None:
        self._ranking = ranking

    def _ranking_context_len(self) -> int:
        if self._ranking_context_len_cache is None:
            hf_config = getattr(
                getattr(self.vllm_config, "model_config", None), "hf_config", None
            )
            self._ranking_context_len_cache = int(
                getattr(hf_config, "contextual_seq_len", 0) or 0
            )
        return self._ranking_context_len_cache

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = super().build(
            common_prefix_len=common_prefix_len,
            common_attn_metadata=common_attn_metadata,
            fast_build=fast_build,
        )
        ranking = self._ranking
        if ranking is None:
            return metadata
        num_targets, uids = ranking
        state = build_hstu_ranking_metadata(
            common_attn_metadata.query_start_loc,
            num_targets,
            uids,
            self._ranking_context_len(),
            common_attn_metadata.query_start_loc.device,
        )
        attach_hstu_ranking_metadata(metadata, state)
        return metadata


class HSTUAttentionBackend(AttentionBackend):
    """Common dense HSTU backend contract with platform-specific execution."""

    accept_output_buffer = True
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16]

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type == AttentionType.DECODER

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return 0 < head_size <= 512 and head_size % 8 == 0

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype in (None, "auto", "float16", "bfloat16")

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec=None,
    ) -> list[int | MultipleOf]:
        del kv_cache_spec
        return [MultipleOf(16)]


class HSTUAttentionImpl(AttentionImpl):
    """Shared HSTU validation and output lifecycle."""

    can_return_lse_for_decode = False
    batch_invariant_enabled = False
    supports_quant_query_input = False

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: AttentionType = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
        **kwargs,
    ) -> None:
        del kwargs
        if attn_type != AttentionType.DECODER:
            raise NotImplementedError("HSTU attention is decoder-only")
        if sliding_window is not None or alibi_slopes is not None:
            raise NotImplementedError("HSTU attention does not support window or ALiBi")
        if logits_soft_cap not in (None, 0.0) or sinks is not None:
            raise NotImplementedError("HSTU attention does not support softcap or sinks")
        if kv_sharing_target_layer_name is not None:
            raise NotImplementedError("HSTU attention does not support KV sharing")
        if kv_cache_dtype not in ("auto", "float16", "bfloat16"):
            raise NotImplementedError("HSTU attention supports FP16/BF16 only")
        if num_kv_heads <= 0 or num_heads % num_kv_heads:
            raise ValueError("HSTU attention requires num_heads divisible by num_kv_heads")
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.attn_type = attn_type
        self.kv_cache_dtype = kv_cache_dtype
        self.sliding_window = None
        self.alibi_slopes = None
        self.logits_soft_cap = 0
        self.kv_sharing_target_layer_name = None
        self.sinks = None
        self.num_queries_per_kv = num_heads // num_kv_heads
        self.use_bnsd_kv_cache = False

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata,
        output: torch.Tensor | None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del layer, kv_cache
        if output is None:
            raise ValueError("HSTU attention requires a caller-owned output buffer")
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "HSTU attention does not support fused output quantization"
            )
        if attn_metadata is None:
            return output.fill_(0)
        state = get_hstu_ranking_metadata(attn_metadata)
        if state is None:
            state = find_hstu_ranking_metadata(attn_metadata)
        if state is None:
            state = self._warmup_metadata(attn_metadata)
        if state is None:
            return output.fill_(0)

        result = self._forward_hstu_attention(query, key, value, state)
        output[: result.shape[0]].copy_(result.view_as(output[: result.shape[0]]))
        return output

    @staticmethod
    def _warmup_metadata(attn_metadata) -> HSTURankingMetadata | None:
        qsl = getattr(attn_metadata, "query_start_loc", None)
        if not isinstance(qsl, torch.Tensor):
            return None
        query_lens = qsl[1:] - qsl[:-1]
        num_reqs = int(torch.count_nonzero(query_lens).item())
        if num_reqs <= 0:
            return None
        qsl = qsl[: num_reqs + 1]
        query_lens_cpu = qsl[1:] - qsl[:-1]
        max_query_len = getattr(attn_metadata, "max_query_len", None)
        if max_query_len is None:
            max_query_len = query_lens_cpu.max().item()
        return HSTURankingMetadata(
            num_targets=torch.zeros(num_reqs, dtype=torch.int32, device=qsl.device),
            uids=(),
            query_start_loc=tuple(int(value) for value in qsl.tolist()),
            cu_seqlens_q=qsl,
            max_seq_len=int(max_query_len),
        )

    def _forward_hstu_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        state: HSTURankingMetadata,
    ) -> torch.Tensor:
        raise NotImplementedError("The platform HSTU implementation must run attention")
