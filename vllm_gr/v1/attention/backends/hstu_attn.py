# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Platform-neutral dense HSTU ranking attention contracts."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import ClassVar

import torch
from vllm.config.cache import CacheDType
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionType,
    MultipleOf,
)

from vllm_gr.v1.attention.backends.hstu_metadata import (
    HSTUAttentionMetadata,
    build_hstu_attention_metadata,
)

__all__ = [
    "HSTU_ATTENTION_METADATA_KEY",
    "HSTUAttentionBackend",
    "HSTUAttentionImpl",
    "HSTUAttentionMetadata",
    "HSTUAttentionMetadataBuilderMixin",
    "attach_hstu_attention_metadata",
    "build_hstu_attention_metadata",
    "find_hstu_attention_metadata",
    "get_hstu_attention_metadata",
    "get_query_start_loc",
]

HSTU_ATTENTION_METADATA_KEY = "hstu_attention"


def _attach_hstu_attention_metadata(metadata, state: HSTUAttentionMetadata) -> None:
    if metadata is None:
        return
    additional = getattr(metadata, "additional_metadata", None)
    additional = dict(additional) if isinstance(additional, Mapping) else {}
    additional[HSTU_ATTENTION_METADATA_KEY] = state
    metadata.additional_metadata = additional


def _iter_hstu_attention_metadata(metadata_map) -> Iterator[object]:
    if isinstance(metadata_map, Mapping):
        yield from metadata_map.values()
        return
    if isinstance(metadata_map, Sequence) and not isinstance(metadata_map, (str, bytes)):
        for group in metadata_map:
            if isinstance(group, Mapping):
                yield from group.values()
            else:
                yield group
        return
    yield metadata_map


def attach_hstu_attention_metadata(metadata_map, state: HSTUAttentionMetadata) -> None:
    """Attach HSTU-only fields to every native attention metadata object."""
    if metadata_map is None:
        return
    for metadata in _iter_hstu_attention_metadata(metadata_map):
        _attach_hstu_attention_metadata(metadata, state)


def get_hstu_attention_metadata(metadata) -> HSTUAttentionMetadata | None:
    additional = getattr(metadata, "additional_metadata", None)
    if not isinstance(additional, Mapping):
        return None
    state = additional.get(HSTU_ATTENTION_METADATA_KEY)
    return state if isinstance(state, HSTUAttentionMetadata) else None


def get_query_start_loc(metadata_map, num_reqs: int) -> torch.Tensor:
    """Return the native attention query layout for the active batch."""
    for metadata in _iter_hstu_attention_metadata(metadata_map):
        query_start_loc = getattr(metadata, "query_start_loc", None)
        if isinstance(query_start_loc, (tuple, list)):
            query_start_loc = torch.tensor(query_start_loc, dtype=torch.int32)
        if isinstance(query_start_loc, torch.Tensor) and query_start_loc.numel() >= num_reqs + 1:
            return query_start_loc[: num_reqs + 1]
    raise RuntimeError("HSTU attention metadata requires query_start_loc")


def find_hstu_attention_metadata(metadata_map) -> HSTUAttentionMetadata | None:
    return next(
        (
            state
            for metadata in _iter_hstu_attention_metadata(metadata_map)
            if (state := get_hstu_attention_metadata(metadata)) is not None
        ),
        None,
    )


class HSTUAttentionMetadataBuilderMixin:
    """Configure vendor builders for the HSTU attention backend."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.aot_schedule = False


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

    @classmethod
    def supports_kv_connector(cls) -> bool:
        # Dense HSTU attention reads raw q/k/v and never populates the KV cache.
        return False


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
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        kv_transfer_config = vllm_config.kv_transfer_config if vllm_config is not None else None
        if kv_transfer_config is not None and kv_transfer_config.is_kv_transfer_instance:
            raise ValueError("HSTU attention does not support active KV transfer")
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
            raise NotImplementedError("HSTU attention does not support fused output quantization")
        if attn_metadata is None:
            # vLLM profiling dummy runs execute without attention metadata.
            return output.fill_(0)
        state = get_hstu_attention_metadata(attn_metadata)
        if state is None:
            state = find_hstu_attention_metadata(attn_metadata)
        if state is None:
            raise RuntimeError("HSTU attention metadata is missing for a real forward")
        packed_rows = (query.shape[0], key.shape[0], value.shape[0])
        if packed_rows != (state.packed_tokens,) * 3:
            raise ValueError(
                f"HSTU packed q/k/v rows {packed_rows} must all equal metadata "
                f"packed_tokens {state.packed_tokens}"
            )
        if query.device != key.device or query.device != value.device:
            raise ValueError(
                "HSTU attention query, key, and value must be on the same device; "
                f"got {query.device}, {key.device}, {value.device}"
            )
        for name in ("query_start_loc", "cu_seqlens_q", "num_targets"):
            tensor = getattr(state, name)
            if tensor.device != query.device:
                raise ValueError(
                    f"HSTU attention metadata {name} must be on the query device "
                    f"{query.device}, got {tensor.device}"
                )

        result = self._forward_hstu_attention(query, key, value, state)
        output[: result.shape[0]].copy_(result.view_as(output[: result.shape[0]]))
        return output

    def _forward_hstu_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        state: HSTUAttentionMetadata,
    ) -> torch.Tensor:
        raise NotImplementedError("The platform HSTU implementation must run attention")
