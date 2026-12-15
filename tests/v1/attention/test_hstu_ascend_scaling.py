# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Ascend HSTU scaling contract: one divisor per batch, the batch maximum.

HSTU divides the SiLU attention output by a single ``scaling_seqlen``. The
MLPerf DLRMv3 reference behind the checkpoint derives that value from the
batch (``max_uih_len + max_targets``, plus the contextual prefix), so the same
request is scaled by ``batch_max / own_length`` as soon as the batch
composition changes. These checks pin that contract before scores are compared
against the reference.
"""

from __future__ import annotations

from itertools import accumulate

import pytest
import torch

pytestmark = pytest.mark.l1

FOLDED_A = 128
FOLDED_B = 512
CANDIDATES = 8
CONTEXT = 1
HEADS = 4
HEAD_DIM = 128


def _module():
    pytest.importorskip("torch_npu", reason="Ascend runtime is not installed")
    if not torch.npu.is_available():
        pytest.skip("requires Ascend")
    return pytest.importorskip("vllm_gr.v1.attention.backends.ascend.hstu_attn")


def _impl(module):
    return module.AscendHSTUAttentionImpl(
        num_heads=HEADS,
        head_size=HEAD_DIM,
        scale=HEAD_DIM**-0.5,
        num_kv_heads=HEADS,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )


def _state(folded_lengths, device):
    from vllm_gr.v1.attention.backends import hstu_attn as shared

    raw = [2 * (folded - CANDIDATES - CONTEXT) + CANDIDATES for folded in folded_lengths]
    query_start_loc = torch.tensor([0, *accumulate(raw)], dtype=torch.int32)
    num_targets = torch.full((len(folded_lengths),), CANDIDATES, dtype=torch.int32)
    return shared.build_hstu_ranking_metadata(
        query_start_loc,
        num_targets,
        tuple(range(1, len(folded_lengths) + 1)),
        CONTEXT,
        device,
    )


@pytest.mark.cpu_test
def test_ranking_metadata_uses_the_batch_maximum():
    """The folded metadata carries one scaling length: the largest request."""
    pytest.importorskip("vllm", reason="vLLM is not installed")
    alone = _state([FOLDED_A], torch.device("cpu"))
    mixed = _state([FOLDED_A, FOLDED_B], torch.device("cpu"))
    assert alone.max_seq_len == FOLDED_A
    assert mixed.max_seq_len == FOLDED_B
    assert mixed.cu_seqlens_q.tolist() == [0, FOLDED_A, FOLDED_A + FOLDED_B]


@pytest.mark.npu_test
def test_mixed_batch_scales_a_request_by_the_batch_maximum():
    """A 128-row request keeps its rows and scales by 128/512 in a mixed batch.

    The operator takes one divisor, so the only difference between A running
    alone and A sharing a batch with a 512-row request is that factor, and
    reversing the batch order must not move anything. Failing the factor check
    means the operator applies ``scale`` before the SiLU nonlinearity instead
    of to its output, which the DLRMv3 reference does not do.
    """
    module = _module()
    impl = _impl(module)
    generator = torch.Generator().manual_seed(611)
    packed = [
        torch.randn((FOLDED_A + FOLDED_B, HEADS, HEAD_DIM), generator=generator).bfloat16()
        for _ in range(3)
    ]

    def run(tensors, folded_lengths):
        state = _state(folded_lengths, torch.device("npu"))
        query, key, value = (tensor.to("npu") for tensor in tensors)
        with torch.no_grad():
            result = impl._forward_hstu_attention(query, key, value, state)
        return result.float(), state

    alone, alone_state = run([tensor[:FOLDED_A] for tensor in packed], [FOLDED_A])
    mixed, mixed_state = run(packed, [FOLDED_A, FOLDED_B])
    flipped, flipped_state = run(
        [torch.cat([tensor[FOLDED_A:], tensor[:FOLDED_A]]) for tensor in packed],
        [FOLDED_B, FOLDED_A],
    )

    assert alone_state.max_seq_len == FOLDED_A
    assert mixed_state.max_seq_len == FOLDED_B
    assert flipped_state.max_seq_len == FOLDED_B

    rows = slice(FOLDED_A - CANDIDATES, FOLDED_A)
    flipped_rows = slice(FOLDED_B + FOLDED_A - CANDIDATES, FOLDED_B + FOLDED_A)
    torch.testing.assert_close(
        mixed[rows], alone[rows] * (FOLDED_A / FOLDED_B), rtol=2e-2, atol=2e-2
    )
    torch.testing.assert_close(flipped[flipped_rows], mixed[rows], rtol=2e-2, atol=2e-2)
