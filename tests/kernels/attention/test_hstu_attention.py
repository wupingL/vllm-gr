# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Compare packed ranking attention with per-request FP32 SiLU attention."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytestmark = pytest.mark.l2

# Folded rows of sample A (context, two history items, two candidates) followed
# by sample B (context, one history item, one candidate).
_ROWS = 8
_HEADS = 4
_HEAD_DIM = 128
_CANDIDATE = 3  # first candidate of request A in the folded layout


def _reference(q, k, v):
    outputs = []
    # Folded lengths 5 and 3 include one user token. A target can see
    # all history and itself, but no other targets.
    for start, end, count in [(0, 5, 2), (5, 8, 1)]:
        idx = torch.arange(end - start)
        allowed = (idx[:, None] >= idx[None, :]) & (idx[None, :] < end - start - count)
        allowed.fill_diagonal_(True)
        scores = (
            torch.einsum("thd,shd->hts", q[start:end].float(), k[start:end].float()) * 128**-0.5
        )
        probs = torch.nn.functional.silu(scores) * allowed / 5
        outputs.append(torch.einsum("hts,shd->thd", probs, v[start:end].float()))
    return torch.cat(outputs)


@pytest.mark.parametrize(
    "device",
    [
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.gpu_test,
                pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
            ],
        ),
        pytest.param("npu", marks=pytest.mark.npu_test),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_packed_attention(device, dtype):
    if device == "npu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("requires Ascend")
        from vllm_ascend.utils import get_ascend_device_type

        kind = get_ascend_device_type()
        if "a5" not in str(getattr(kind, "name", kind)).lower():
            pytest.skip("HSTU requires Ascend A5")
        from vllm_gr.v1.attention.backends.ascend.hstu_attn import (
            AscendHSTUAttentionImpl as Impl,
        )
    else:
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            pytest.skip("requires CUDA BF16 support")
        from vllm_gr.v1.attention.backends.cuda.hstu_attn import CudaHSTUAttentionImpl as Impl
    from vllm_gr.v1.attention.backends import hstu_attn

    gen = torch.Generator().manual_seed(611)
    cpu = [torch.randn((8, 4, 128), generator=gen).to(dtype) for _ in range(3)]
    expected = _reference(*cpu)
    q, k, v = [x.to(device) for x in cpu]
    impl = Impl(
        num_heads=4,
        head_size=128,
        scale=128**-0.5,
        num_kv_heads=4,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )
    state = hstu_attn.build_hstu_ranking_metadata(
        torch.tensor([0, 6, 9]), torch.tensor([2, 1]), (9, 12), 1, q.device
    )
    meta = SimpleNamespace()
    hstu_attn.attach_hstu_ranking_metadata(meta, state)
    out = torch.full_like(q, float("nan"))
    assert impl.forward(None, q, k, v, torch.empty(0, device=device), meta, out) is out
    assert torch.isfinite(out).all()
    tol = 2e-2 if dtype == torch.bfloat16 else 3e-3
    torch.testing.assert_close(out.cpu().float(), expected, atol=tol, rtol=tol)


def _device_impl(device):
    """Import the platform HSTU implementation or skip on the wrong host."""
    if device == "npu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("requires Ascend")
        from vllm_ascend.utils import get_ascend_device_type

        kind = get_ascend_device_type()
        if "a5" not in str(getattr(kind, "name", kind)).lower():
            pytest.skip("HSTU requires Ascend A5")
        from vllm_gr.v1.attention.backends.ascend.hstu_attn import (
            AscendHSTUAttentionImpl as Impl,
        )
    else:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            pytest.skip("requires CUDA BF16 support")
        from vllm_gr.v1.attention.backends.cuda.hstu_attn import (
            CudaHSTUAttentionImpl as Impl,
        )
    return Impl


def _ranking_metadata(device):
    from vllm_gr.v1.attention.backends import hstu_attn

    state = hstu_attn.build_hstu_ranking_metadata(
        torch.tensor([0, 6, 9]), torch.tensor([2, 1]), (9, 12), 1, torch.device(device)
    )
    meta = SimpleNamespace()
    hstu_attn.attach_hstu_ranking_metadata(meta, state)
    return meta


@pytest.mark.parametrize(
    "device",
    [
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.gpu_test,
                pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
            ],
            id="cuda",
        ),
        pytest.param("npu", marks=pytest.mark.npu_test, id="npu"),
    ],
)
def test_candidate_isolation(device):
    """One candidate's K/V must not reach another row.

    Sample A folds to rows 0-4 (context, history, two candidates) and sample B
    to rows 5-7.  Perturbing the first candidate of A (row 3) may only change
    row 3: neither A's history, nor A's other candidate, nor B may move.
    """
    Impl = _device_impl(device)
    torch.manual_seed(611)
    cpu = [torch.randn((_ROWS, _HEADS, _HEAD_DIM)) for _ in range(3)]
    query, key, value = [x.to(torch.bfloat16) for x in cpu]
    reference = _reference(query.float(), key.float(), value.float())

    impl = Impl(
        num_heads=_HEADS,
        head_size=_HEAD_DIM,
        scale=_HEAD_DIM**-0.5,
        num_kv_heads=_HEADS,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )
    meta = _ranking_metadata(device)

    def run(q, k, v):
        tensors = [x.to(device) for x in (q, k, v)]
        out = torch.full_like(tensors[0], float("nan"))
        assert impl.forward(None, *tensors, torch.empty(0, device=device), meta, out) is out
        return out.cpu().float()

    base = run(query, key, value)
    assert torch.isfinite(base).all() and base.count_nonzero() > 0.5 * base.numel()
    torch.testing.assert_close(base, reference, atol=2e-2, rtol=2e-2)

    pert_key, pert_value = key.clone(), value.clone()
    pert_key[_CANDIDATE] = key[_CANDIDATE] * 4 + 3
    pert_value[_CANDIDATE] = value[_CANDIDATE] * 4 + 3
    perturbed = run(query, pert_key, pert_value)
    assert torch.isfinite(perturbed).all()

    # The perturbation is well scoped in exact arithmetic: only row 3 moves.
    expected = _reference(query.float(), pert_key.float(), pert_value.float())
    assert torch.equal(expected[:_CANDIDATE], reference[:_CANDIDATE])
    assert torch.equal(expected[_CANDIDATE + 1 :], reference[_CANDIDATE + 1 :])
    assert not torch.equal(expected[_CANDIDATE], reference[_CANDIDATE])
    torch.testing.assert_close(perturbed, expected, atol=2e-2, rtol=2e-2)

    # The perturbed candidate itself must show an observable change, otherwise
    # the isolation assertions below would pass on a dead kernel.
    changed = (perturbed[_CANDIDATE] - base[_CANDIDATE]).abs().max()
    assert changed > 1e-2 * base[_CANDIDATE].abs().max()

    others = [row for row in range(_ROWS) if row != _CANDIDATE]
    torch.testing.assert_close(perturbed[others], base[others], atol=1e-3, rtol=1e-3)


@pytest.mark.npu_test
def test_ascend_candidate_limit(monkeypatch):
    """Ascend rejects more than 512 candidates before reaching the operator."""
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires Ascend")
    from vllm_ascend.attention.attention_v1 import AscendAttentionMetadataBuilder

    from vllm_gr.v1.attention.backends import hstu_attn
    from vllm_gr.v1.attention.backends.ascend import hstu_attn as ascend

    kernel = Mock()
    monkeypatch.setattr(ascend, "_hstu_forward_v2", kernel)
    # The vendor metadata build needs a live Ascend cache layout; only the
    # candidate-count guard that wraps it is under test here.
    monkeypatch.setattr(
        AscendAttentionMetadataBuilder,
        "build",
        lambda self, **kwargs: SimpleNamespace(additional_metadata={}),
    )
    builder = object.__new__(ascend.AscendHSTUAttentionMetadataBuilder)
    builder.aot_schedule = False
    builder._ranking = None
    builder._ranking_context_len_cache = 1  # one context token per request

    def build(counts):
        builder._ranking = (torch.tensor(counts), tuple(range(len(counts))))
        query_start_loc = torch.tensor(
            [0, *[2 + count for count in counts]], dtype=torch.int32, device="npu"
        )
        common = SimpleNamespace(query_start_loc=query_start_loc)
        metadata = builder.build(common_prefix_len=0, common_attn_metadata=common, fast_build=False)
        return hstu_attn.get_hstu_ranking_metadata(metadata)

    # 511 and 512 candidates still build (one history item, folded length +1).
    for count in (1, 511, 512):
        state = build([count])
        assert state is not None
        assert state.num_targets.tolist() == [count]
        assert state.max_seq_len == 2 + count

    for counts in ([513], [1, 513], [513, 1]):
        with pytest.raises(ValueError, match="candidate_num <= 512"):
            build(counts)
    kernel.assert_not_called()
