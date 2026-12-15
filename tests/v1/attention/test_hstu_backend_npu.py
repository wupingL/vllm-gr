# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Ascend HSTU admission and capability rules that need no kernel launch.

Every case still needs the Ascend runtime, because the backend module imports
torch-npu, vllm-ascend and the registered ``ops_rec`` operator.
"""

import sys
from types import SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.npu_test, pytest.mark.l1]


def _module():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires Ascend")
    return pytest.importorskip("vllm_gr.v1.attention.backends.ascend.hstu_attn")


class _OpsWithoutHstuV2:
    """``torch.ops`` proxy whose ``ops_rec`` lacks ``hstu_forward_v2``."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        if name == "ops_rec":
            return SimpleNamespace()
        return getattr(self._real, name)


def test_ascend_runtime_admission(monkeypatch):
    """NPU-01: each missing prerequisite becomes an explicit reason."""
    module = _module()
    assert module._unavailable_reason() is None, "the operator must be ready on an A5 host"

    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "torch_npu", None)
        assert "torch-npu" in module._unavailable_reason()
        with pytest.raises(RuntimeError, match="unavailable: torch-npu is not installed"):
            module._hstu_forward_v2(
                torch.zeros(1),
                torch.zeros(1),
                torch.zeros(1),
                seq_offset=torch.tensor([0]),
                num_targets=torch.tensor([1]),
                max_seq_len=1,
                scale=1.0,
                alpha=1.0,
            )

    with monkeypatch.context() as patch:
        patch.setattr(torch, "ops", _OpsWithoutHstuV2(torch.ops))
        assert "hstu_forward_v2 is unavailable" in module._unavailable_reason()

    with monkeypatch.context() as patch:
        import vllm_ascend.utils

        patch.setattr(
            vllm_ascend.utils,
            "get_ascend_device_type",
            lambda: SimpleNamespace(name="Ascend910B"),
        )
        reason = module._unavailable_reason()
        assert "A5" in reason, f"a non-A5 device must be named in the reason, got {reason!r}"


def test_ascend_local_head_count():
    """NPU-03: only an even local head count in [2, 8] is accepted."""
    module = _module()

    def make(heads):
        return module.AscendHSTUAttentionImpl(
            num_heads=heads,
            head_size=128,
            scale=128**-0.5,
            num_kv_heads=heads,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="auto",
        )

    for heads in (2, 4, 6, 8):
        assert make(heads).num_heads == heads
    # 1, 3, 5, 9 and 10 are rejected on the local rank; the config default of 16
    # heads cannot be used before it is split over tensor-parallel ranks.
    for heads in (1, 3, 5, 9, 10, 16):
        with pytest.raises(ValueError, match="even local head count"):
            make(heads)


def test_ascend_head_size_support():
    """NPU-04: 16-multiple head sizes up to 512, unlike the CUDA rule."""
    module = _module()
    backend = module.AscendHSTUAttentionBackend
    assert [backend.supports_head_size(size) for size in (0, 8, 16, 128, 496, 512, 528)] == [
        False,
        False,
        True,
        True,
        True,
        True,
        False,
    ]
    # 8 is a valid CUDA head size but not an Ascend one, so the CUDA rule
    # cannot be reused here.
    assert not backend.supports_head_size(8)
    assert backend.get_preferred_block_size(32) == 128
