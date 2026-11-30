# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""GPU and NPU HSTU jagged attention for complete-prompt scoring."""

import os
from collections.abc import Callable

import torch
from torch import nn

HSTULayout = tuple[tuple[int, ...], tuple[int, ...]]
HSTUKernel = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, HSTULayout, int, int], torch.Tensor
]


def _cuda_operator():
    try:
        if torch.cuda.get_device_capability()[0] >= 9:
            from hstu_attn_interface import hstu_attn_varlen_func
        else:
            from hstu_attn import hstu_attn_varlen_func
    except (ImportError, OSError) as error:
        raise RuntimeError("HSTU jagged attention for CUDA is unavailable") from error

    return hstu_attn_varlen_func


def load_cuda_attention() -> HSTUKernel:
    operator = _cuda_operator()

    def attention(q, k, v, layout, max_len, hidden_size):
        starts, targets = layout
        offsets = torch.tensor(starts, device=q.device, dtype=torch.int32)
        contexts = [end - start - count for start, end, count in zip(starts, starts[1:], targets)]
        return operator(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=offsets,
            cu_seqlens_k=offsets,
            max_seqlen_q=max_len,
            max_seqlen_k=max_len,
            num_contexts=torch.tensor(contexts, device=q.device, dtype=torch.int32),
            num_targets=torch.tensor(targets, device=q.device, dtype=torch.int32),
            target_group_size=1,
            window_size=(-1, 0),
            alpha=q.shape[-1] ** -0.5,
            rab=None,
            has_drab=False,
        )

    return attention


def _load_npu_ops():
    for name in ("LIB_FBGEMM_NPU_API_SO_PATH", "LIBHSTU_NPU_API_SO"):
        if path := os.getenv(name):
            torch.ops.load_library(path)
    return torch.ops.mxrec


def load_npu_attention() -> HSTUKernel:
    try:
        hstu_jagged = _load_npu_ops().hstu_jagged
    except (AttributeError, OSError) as error:
        raise RuntimeError("HSTU jagged attention for Ascend is unavailable") from error

    def attention(q, k, v, layout, max_len, hidden_size):
        starts, targets = layout
        return hstu_jagged(
            q=q,
            k=k,
            v=v,
            mask=None,
            attn_bias=None,
            mask_type=0,
            max_seq_len=max_len,
            silu_scale=1.0 / (hidden_size * 100),
            seq_offset=torch.tensor(starts, device=q.device, dtype=torch.int64),
            num_context=None,
            num_target=torch.tensor(targets, device=q.device, dtype=torch.int64),
            target_group_size=1,
        )

    return attention


def _page_history(history, current, block_size):
    if (
        history.ndim != 3
        or history.shape[1:] != current.shape[1:]
        or history.dtype != current.dtype
    ):
        raise ValueError("HSTU history cache shape or dtype does not match the model")
    padded = (-len(history)) % block_size
    history = history.to(device=current.device)
    if padded:
        history = torch.cat((history, history.new_zeros((padded, *history.shape[1:]))))
    return history.reshape(-1, block_size, *current.shape[1:]).contiguous()


def load_cuda_paged_attention():
    operator = _cuda_operator()

    def attention(q, k, v, history, block_size, hidden_size):
        history_k, history_v = history
        length, query = len(history_k), len(q)
        keys = _page_history(history_k, k, block_size)
        values = _page_history(history_v, v, block_size)
        query_offsets = torch.tensor((0, query), device=q.device, dtype=torch.int32)
        return operator(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=query_offsets,
            cu_seqlens_k=torch.tensor((0, length + query), device=q.device, dtype=torch.int32),
            max_seqlen_q=query,
            max_seqlen_k=length + query,
            num_contexts=None,
            num_targets=query_offsets[1:],
            target_group_size=1,
            window_size=(-1, 0),
            alpha=q.shape[-1] ** -0.5,
            rab=None,
            has_drab=False,
            kv_cache=torch.stack((keys, values), dim=1),
            page_offsets=torch.tensor((0, len(keys)), device=q.device, dtype=torch.int32),
            page_ids=torch.arange(len(keys), device=q.device, dtype=torch.int32),
            last_page_lens=torch.tensor(
                ((length - 1) % block_size + 1,), device=q.device, dtype=torch.int32
            ),
            cu_seqlens_t=query_offsets,
        )

    return attention


def load_npu_paged_attention():
    try:
        operator = _load_npu_ops().hstu_paged
    except (AttributeError, OSError) as error:
        raise RuntimeError("HSTU paged attention for Ascend is unavailable") from error

    def attention(q, k, v, history, block_size, hidden_size):
        history_k, history_v = history
        length, query = len(history_k), len(q)
        keys = _page_history(history_k, k, block_size)
        values = _page_history(history_v, v, block_size)
        query_offsets = torch.tensor((0, query), device=q.device, dtype=torch.int64)
        return operator(
            q=q,
            k=k,
            v=v,
            k_cache=keys,
            v_cache=values,
            mask=None,
            attn_bias=None,
            mask_type=0,
            max_seq_len=query,
            max_seq_len_k=length + query,
            target_group_size=1,
            silu_scale=1.0 / (hidden_size * 100),
            seq_offset=query_offsets,
            seq_offset_k=torch.tensor((0, length + query), device=q.device, dtype=torch.int64),
            seq_offset_t=query_offsets,
            page_offsets=torch.tensor((0, len(keys)), device=q.device, dtype=torch.int64),
            page_ids=torch.arange(len(keys), device=q.device, dtype=torch.int64),
            last_page_len=torch.tensor(
                ((length - 1) % block_size + 1,), device=q.device, dtype=torch.int64
            ),
            num_target=query_offsets[1:],
        )

    return attention


class HSTUAttention(nn.Module):
    def __init__(self, hidden_size: int, heads: int, head_dim: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.heads = heads
        self.head_dim = head_dim

    def forward(
        self,
        query,
        key,
        value,
        layout: HSTULayout,
        kernel: HSTUKernel,
        *,
        save_history=None,
        history=None,
        paged_kernel=None,
        block_size=32,
    ):
        starts, _ = layout
        q, k, v = (
            tensor.reshape(-1, self.heads, self.head_dim).contiguous()
            for tensor in (query, key, value)
        )
        if save_history is not None:
            save_history.append((k, v))
        if history is not None:
            return paged_kernel(q, k, v, history, block_size, self.hidden_size)
        max_len = max(end - start for start, end in zip(starts, starts[1:]))
        return kernel(q, k, v, layout, max_len, self.hidden_size)
