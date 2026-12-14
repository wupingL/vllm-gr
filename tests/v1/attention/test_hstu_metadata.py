# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Host contracts for folded HSTU attention and the output buffer."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture
def backend():
    pytest.importorskip("vllm")
    from vllm_gr.v1.attention.backends import hstu_attn

    return hstu_attn


def test_fold_and_publish(backend):
    state = backend.build_hstu_ranking_metadata(
        torch.tensor([0, 6, 9, 9]), torch.tensor([2, 1]), (9, 12), 1, torch.device("cpu")
    )
    assert state.query_start_loc == (0, 6, 9) and state.uids == (9, 12)
    assert state.cu_seqlens_q.tolist() == [0, 5, 8] and state.max_seq_len == 5
    assert state.cu_seqlens_q.dtype == state.num_targets.dtype == torch.int32
    original = {"other": 1}
    obj = NS(additional_metadata=original)
    backend.attach_hstu_ranking_metadata(obj, state)
    assert original == {"other": 1} and obj.additional_metadata["other"] == 1
    assert backend.find_hstu_ranking_metadata({"skip": NS(), "layer": obj}) is state
    assert backend.get_hstu_ranking_metadata(NS(additional_metadata={"hstu_ranking": 0})) is None
    assert backend.find_hstu_ranking_metadata(None) is None


@pytest.mark.parametrize(
    ("ends", "targets", "uids"),
    [
        ([0], [], ()),
        ([0, 4], [2], ()),
        ([0, 3], [2], (9,)),
        ([0, 2], [4], (9,)),
        ([0, 4], [2, 1], (9, 12)),
    ],
)
def test_bad_layout(backend, ends, targets, uids):
    with pytest.raises(ValueError):
        backend.build_hstu_ranking_metadata(
            torch.tensor(ends), torch.tensor(targets), uids, 1, torch.device("cpu")
        )


def _impl(backend, **overrides):
    args = {
        "num_heads": 4,
        "head_size": 128,
        "scale": 128**-0.5,
        "num_kv_heads": 4,
        "alibi_slopes": None,
        "sliding_window": None,
        "kv_cache_dtype": "auto",
    }
    return backend.HSTUAttentionImpl(**(args | overrides))


@pytest.mark.parametrize(
    "options",
    [
        {"attn_type": "encoder"},
        {"sliding_window": 1},
        {"alibi_slopes": [1.0]},
        {"sinks": torch.zeros(1)},
        {"logits_soft_cap": 1.0},
        {"kv_sharing_target_layer_name": "l"},
        {"kv_cache_dtype": "fp8"},
        {"num_kv_heads": 0},
        {"num_kv_heads": 3},
    ],
)
def test_invalid_attention_options(backend, options):
    error = ValueError if "num_kv_heads" in options else NotImplementedError
    with pytest.raises(error):
        _impl(backend, **options)


def test_warmup_and_buffer(backend):
    impl = _impl(backend)
    impl._forward_hstu_attention = Mock(return_value=torch.ones(3, 4, 128))
    q = torch.zeros(3, 4, 128)
    out = torch.full((4, 512), -1.0)
    cache = torch.ones(1)
    args = (None, q, q, q, cache)
    with pytest.raises(ValueError, match="output buffer"):
        impl.forward(*args, None, None)
    for key in ("output_scale", "output_block_scale"):
        with pytest.raises(NotImplementedError, match="quantization"):
            impl.forward(*args, None, out, **{key: cache})
    for metadata in (None, NS(), NS(query_start_loc=torch.tensor([0, 0]))):
        assert impl.forward(*args, metadata, out.fill_(-1)) is out and out.count_nonzero() == 0
    impl._forward_hstu_attention.assert_not_called()
    meta = NS(query_start_loc=torch.tensor([0, 2, 3, 3]))
    assert impl.forward(*args, meta, out.fill_(-1)) is out
    state = impl._forward_hstu_attention.call_args.args[-1]
    assert state.num_targets.tolist() == [0, 0] and state.max_seq_len == 2
    assert state.query_start_loc == (0, 2, 3)
    assert (out[:3] == 1).all() and (out[3] == -1).all() and cache.item() == 1
