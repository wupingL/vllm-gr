# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Compare packed ranking attention with per-request FP32 SiLU attention."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.l2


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
        from vllm_gr.v1.attention.backends.ascend.hstu_attn import AscendHSTUAttentionImpl as Impl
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
