# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Host contracts for the singleton HSTU native FULL CUDA graph path."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm_gr.models.config.hstu import HSTUConfig
from vllm_gr.models.model.hstu import HSTUForCausalLM, RankingGraphBatch
from vllm_gr.v1.attention.backends.hstu_attn import HSTUAttentionImpl, HSTUAttentionMetadata
from vllm_gr.v1.worker.cuda.v2 import ranking_graph as graph
from vllm_gr.v1.worker.ranking_common import RankingBatch

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _config() -> HSTUConfig:
    return HSTUConfig(hidden_size=16, preprocessor_hidden_dim=16)


def test_dummy_candidate_count_matches_token_parity() -> None:
    for num_tokens in range(1, 16):
        count = graph._dummy_candidate_count(num_tokens)
        assert 0 < count <= num_tokens
        assert (num_tokens - count) % 2 == 0


def test_slot_refresh_tracks_actual_geometry() -> None:
    config = _config()
    slot = graph._make_slot(
        None,
        8,
        config,
        dtype=torch.float16,
        device=torch.device("cpu"),
        max_model_len=8,
    )
    assert slot.feature_width == 8
    assert slot.batch.features.token_index.shape == (9,)
    ids = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.long)
    positions = torch.arange(8)
    graph._fill_slot(slot, ids, positions, [0, 8], [4], (1,))
    features = slot.batch.features
    metadata = slot.batch.metadata
    assert features.lengths.tolist() == [6]
    assert features.model_lengths.tolist() == [7]
    assert features.target_counts.tolist() == [4]
    assert metadata.query_start_loc.tolist() == [0, 8]
    assert metadata.cu_seqlens_q.tolist() == [0, 7]
    assert metadata.num_targets.tolist() == [4]
    assert metadata.max_seq_len == metadata.scaling_seqlen == slot.constant_seqlen == 9
    assert slot.batch.output_index.tolist() == [4, 5, 6, 7, 8, 8, 8, 8]
    assert features.candidate_ids.tolist() == [5, 6, 7, 8, 0, 0, 0, 0]
    assert features.candidate_index.tolist() == [3, 4, 5, 6, 0, 0, 0, 0]
    assert torch.isclose(metadata.normalization_scale.float(), torch.tensor(7 / 9), atol=0.01)

    graph._fill_slot(slot, ids[:6], positions[:6], [0, 6], [2], (2,))
    assert features.lengths.tolist() == [4]
    assert metadata.cu_seqlens_q.tolist() == [0, 5]
    assert slot.batch.output_index.tolist() == [4, 5, 8, 8, 8, 8, 8, 8]
    assert features.candidate_ids.tolist() == [5, 6, 0, 0, 0, 0, 0, 0]


def test_slot_caps_feature_width_to_model_length() -> None:
    slot = graph._make_slot(
        None,
        16,
        _config(),
        dtype=torch.float16,
        device=torch.device("cpu"),
        max_model_len=8,
    )
    assert slot.feature_width == 8
    assert slot.batch.features.item_ids.shape == (1, 8)
    assert slot.batch.features.token_index.shape == (9,)
    assert slot.batch.output_tokens == 16


def _runner(max_num_seqs: int = 1) -> SimpleNamespace:
    class State:
        def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int):
            return {}

        def prepare_inputs(self, input_batch, req_states):
            del req_states
            return {
                "positions": input_batch.positions.clone(),
                "ranking_batch": RankingBatch((2,), (1,), ((6, 8),)),
            }

    mode = SimpleNamespace(has_full_cudagraphs=lambda: True)
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=_config(), dtype=torch.float16, max_model_len=8, enforce_eager=False
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        compilation_config=SimpleNamespace(cudagraph_mode=mode),
    )
    return SimpleNamespace(
        vllm_config=vllm_config,
        model_state=State(),
        device=torch.device("cpu"),
        model=None,
    )


def test_bridge_refreshes_one_static_batch_for_replay() -> None:
    runner = _runner()
    graph.install_ranking_graph_bridge(runner)
    first = runner.model_state.prepare_dummy_inputs(1, 8)["ranking_batch"]
    assert isinstance(first, RankingGraphBatch)
    assert first.metadata.packed_tokens == 9

    input_batch = SimpleNamespace(
        num_reqs_after_padding=1,
        num_tokens_after_padding=8,
        query_start_loc_np=np.array([0, 8]),
        input_ids=torch.arange(8),
        positions=torch.arange(8),
    )
    inputs = runner.model_state.prepare_inputs(input_batch, None)
    assert inputs["ranking_batch"] is first
    assert first.features.target_counts.tolist() == [2]
    assert first.metadata.cu_seqlens_q.tolist() == [0, 6]
    assert first.output_index.tolist() == [6, 7, 8, 8, 8, 8, 8, 8]


def test_bridge_is_singleton_only() -> None:
    runner = _runner(max_num_seqs=2)
    graph.install_ranking_graph_bridge(runner)
    assert not getattr(runner, graph._GRAPH_BRIDGE_MARKER, False)


def test_cuda_backend_reports_cudagraph_support_only_for_singleton_full() -> None:
    from vllm.v1.attention.backend import AttentionCGSupport

    from vllm_gr.v1.attention.backends.cuda.hstu_attn import CudaHSTUAttentionBackend

    mode = SimpleNamespace(has_full_cudagraphs=lambda: True)
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        compilation_config=SimpleNamespace(cudagraph_mode=mode),
    )
    assert (
        CudaHSTUAttentionBackend.get_builder_cls().get_cudagraph_support(config, None)
        is AttentionCGSupport.ALWAYS
    )
    config.scheduler_config.max_num_seqs = 2
    assert (
        CudaHSTUAttentionBackend.get_builder_cls().get_cudagraph_support(config, None)
        is AttentionCGSupport.NEVER
    )
    assert (
        CudaHSTUAttentionBackend.get_builder_cls().get_cudagraph_support(None, None)
        is AttentionCGSupport.NEVER
    )


def test_forward_routes_ranking_graph_batch() -> None:
    marker = object()
    model = object.__new__(HSTUForCausalLM)
    model._run_ranking_graph = lambda batch: marker

    def make_batch():
        slot = graph._make_slot(
            None,
            4,
            _config(),
            dtype=torch.float16,
            device=torch.device("cpu"),
            max_model_len=4,
        )
        return slot.batch

    assert (
        HSTUForCausalLM.forward(model, torch.zeros(4), torch.arange(4), ranking_batch=make_batch())
        is marker
    )


def test_graph_attention_scales_the_captured_normalization() -> None:
    impl = HSTUAttentionImpl(
        num_heads=1,
        # CPU arithmetic fixture only: the mocked attention op bypasses the CUDA
        # backend guard. The current fbgemm_gpu build only ships hdim128, so this
        # is not production-kernel coverage.
        head_size=4,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )
    impl._forward_hstu_attention = Mock(return_value=torch.ones(2, 1, 4))
    state = HSTUAttentionMetadata(
        query_start_loc=torch.tensor([0, 2]),
        cu_seqlens_q=torch.tensor([0, 2]),
        max_seq_len=8,
        scaling_seqlen=8,
        packed_tokens=2,
        num_targets=torch.tensor([1]),
        max_num_targets=1,
        normalization_scale=torch.tensor(0.5),
    )
    metadata = SimpleNamespace(additional_metadata={"hstu_attention": state})
    query = torch.zeros(2, 1, 4)
    output = torch.empty(2, 4)
    result = impl.forward(None, query, query, query, torch.empty(0), metadata, output)
    assert result is output
    torch.testing.assert_close(output, torch.full((2, 4), 0.5))
