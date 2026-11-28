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


def load_cuda_attention() -> HSTUKernel:
    try:
        if torch.cuda.get_device_capability()[0] >= 9:
            from hstu_attn_interface import hstu_attn_varlen_func
        else:
            from hstu_attn import hstu_attn_varlen_func
    except (ImportError, OSError) as error:
        raise RuntimeError("HSTU jagged attention for CUDA is unavailable") from error

    def attention(q, k, v, layout, max_len, hidden_size):
        starts, targets = layout
        offsets = torch.tensor(starts, device=q.device, dtype=torch.int32)
        contexts = [end - start - count for start, end, count in zip(starts, starts[1:], targets)]
        return hstu_attn_varlen_func(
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


def load_npu_attention() -> HSTUKernel:
    try:
        for name in ("LIB_FBGEMM_NPU_API_SO_PATH", "LIBHSTU_NPU_API_SO"):
            if path := os.getenv(name):
                torch.ops.load_library(path)
        hstu_jagged = torch.ops.mxrec.hstu_jagged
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


class HSTUAttention(nn.Module):
    def __init__(self, hidden_size: int, heads: int, head_dim: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.heads = heads
        self.head_dim = head_dim

    def forward(self, query, key, value, layout: HSTULayout, kernel: HSTUKernel):
        starts, _ = layout
        q, k, v = (
            tensor.reshape(-1, self.heads, self.head_dim).contiguous()
            for tensor in (query, key, value)
        )
        max_len = max(end - start for start, end in zip(starts, starts[1:]))
        return kernel(q, k, v, layout, max_len, self.hidden_size)
