# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Host layouts and packed tensor metadata shared by HSTU execution paths."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class HSTUAttentionMetadata:
    """HSTU sequence boundaries and target counts for one packed forward."""

    query_start_loc: torch.Tensor
    cu_seqlens_q: torch.Tensor
    max_seq_len: int
    scaling_seqlen: int
    packed_tokens: int
    num_targets: torch.Tensor
    max_num_targets: int


def build_hstu_attention_metadata(
    lengths: Sequence[int],
    target_counts: Sequence[int],
    *,
    context_len: int,
    device: torch.device,
    backbone_offsets: Sequence[int] | None = None,
) -> HSTUAttentionMetadata:
    """Build folded HSTU metadata from host-side request lengths.

    ``lengths`` holds the folded history-plus-candidate length of every
    request before the context tokens; ``target_counts`` holds its candidate
    count. The caller computes both on the host once, so this builder never
    reads a device tensor back to the CPU.
    """
    if len(lengths) != len(target_counts) or not lengths:
        raise ValueError("HSTU attention requires one target count per request")
    if context_len < 0:
        raise ValueError(f"context_len must be non-negative, got {context_len}")
    histories: list[int] = []
    folded: list[int] = []
    raw_offsets = [0]
    for index, (length, target) in enumerate(zip(lengths, target_counts, strict=True)):
        length = int(length)
        target = int(target)
        if length < 0 or target < 0:
            raise ValueError(f"HSTU request {index} has a negative length or target count")
        history = length - target
        if history < 0:
            raise ValueError(f"HSTU request {index} length is smaller than its target count")
        histories.append(history)
        folded.append(length + context_len)
        raw_offsets.append(raw_offsets[-1] + 2 * history + target)
    if backbone_offsets is None:
        offsets = [0]
        for length in folded:
            offsets.append(offsets[-1] + length)
    else:
        offsets = list(backbone_offsets)
        if (
            len(offsets) != len(folded) + 1
            or offsets[0] != 0
            or any(offsets[i + 1] - offsets[i] != n for i, n in enumerate(folded))
        ):
            raise ValueError("HSTU backbone offsets do not match folded lengths")
    max_targets = max(int(count) for count in target_counts)
    max_history = max(histories)
    scaling_seqlen = max_history + max_targets + context_len
    query_start_loc = torch.tensor(raw_offsets, dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor(offsets, dtype=torch.int32, device=device)
    target_counts_tensor = torch.tensor(target_counts, dtype=torch.int32, device=device)
    return HSTUAttentionMetadata(
        query_start_loc=query_start_loc,
        cu_seqlens_q=cu_seqlens_q,
        max_seq_len=max(folded),
        scaling_seqlen=scaling_seqlen,
        packed_tokens=offsets[-1],
        num_targets=target_counts_tensor,
        max_num_targets=max_targets,
    )
