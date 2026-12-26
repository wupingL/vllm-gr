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
    assert torch.isclose(metadata.normalization_scale.float(), torch.tensor(9 / 7), atol=0.01)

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


def test_slot_uses_folded_geometry_and_candidate_capacity() -> None:
    slot = graph._make_slot(
        None,
        3896,
        _config(),
        dtype=torch.float16,
        device=torch.device("cpu"),
        max_model_len=3897,
        candidate_capacity=200,
    )
    assert slot.feature_width == 2048
    assert slot.candidate_width == 200
    assert slot.batch.features.item_ids.shape == (1, 2048)
    assert slot.batch.features.candidate_ids.shape == (200,)
    assert slot.batch.features.token_index.shape == (2049,)
    assert slot.batch.output_index.shape == (200,)
    assert slot.batch.metadata.max_num_targets == 200

    input_ids = torch.arange(3896) % 17
    positions = torch.arange(3896)
    graph._fill_slot(slot, input_ids, positions, [0, 3896], [200], (7,))
    state = slot.batch.metadata
    features = slot.batch.features
    assert features.lengths.tolist() == [2048]
    assert features.model_lengths.tolist() == [2049]
    assert features.target_counts.tolist() == [200]
    assert state.query_start_loc.tolist() == [0, 3896]
    assert state.cu_seqlens_q.tolist() == [0, 2049]
    assert slot.batch.output_index.tolist() == list(range(3696, 3896))
    assert torch.isclose(
        state.normalization_scale.float(),
        torch.tensor(3898 / 2049),
        atol=0.0001,
    )
    first_geometry = slot.geometry_cache[(2048, 200)]
    assert slot.batch.features.token_index[-1].item() == 2048
    assert (features.item_ids[0, :1848] == input_ids[0:3696:2]).all()
    assert (features.candidate_ids == input_ids[3696:3896]).all()
    assert (features.item_ids[0, 1848:] == input_ids[3696:3896]).all()
    assert (
        features.actions[0, :1848]
        == (input_ids[1:3696:2] - _config().input_item_vocab_size).clamp_min(0)
    ).all()

    graph._fill_slot(slot, input_ids, positions, [0, 3896], [200], (7,))
    assert slot.geometry_cache[(2048, 200)] is first_geometry


def test_slot_rejects_geometry_beyond_capacity() -> None:
    slot = graph._make_slot(
        None,
        16,
        _config(),
        dtype=torch.float16,
        device=torch.device("cpu"),
        max_model_len=16,
        candidate_capacity=4,
    )
    with pytest.raises(ValueError, match="exceeds its feature capacity"):
        graph._fill_slot(
            slot,
            torch.zeros(16, dtype=torch.long),
            torch.arange(16),
            [0, 16],
            [8],
            (0,),
        )


def _runner(
    max_num_seqs: int = 1,
    *,
    max_model_len: int = 8,
    candidate_capacity: int | None = None,
) -> SimpleNamespace:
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
            hf_config=_config(),
            dtype=torch.float16,
            max_model_len=max_model_len,
            enforce_eager=False,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        compilation_config=SimpleNamespace(cudagraph_mode=mode),
        additional_config=(
            {"hstu_ranking_graph": {"candidate_capacity": candidate_capacity}}
            if candidate_capacity is not None
            else {}
        ),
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


def test_bridge_uses_configured_candidate_geometry() -> None:
    runner = _runner(max_model_len=3897, candidate_capacity=200)
    graph.install_ranking_graph_bridge(runner)
    first = runner.model_state.prepare_dummy_inputs(1, 3896)["ranking_batch"]
    assert isinstance(first, RankingGraphBatch)
    assert first.features.item_ids.shape == (1, 2048)
    assert first.features.candidate_ids.shape == (200,)
    stats = graph.get_ranking_graph_runtime_stats(SimpleNamespace(model_runner=runner))
    assert stats["captured_token_sizes"] == [3896]
    assert stats["full_replays"] == 0


def test_replay_counter_accepts_only_refreshed_slots() -> None:
    runner = _runner()
    run_fullgraph = Mock(return_value="graph-output")
    runner.cudagraph_manager = SimpleNamespace(run_fullgraph=run_fullgraph)
    graph.install_ranking_graph_bridge(runner)
    desc = SimpleNamespace(num_tokens=8)
    with pytest.raises(RuntimeError, match="last prepare state: 'not_prepared'"):
        runner.cudagraph_manager.run_fullgraph(desc)
    run_fullgraph.assert_not_called()
    first = runner.model_state.prepare_dummy_inputs(1, 8)["ranking_batch"]
    assert isinstance(first, RankingGraphBatch)

    input_batch = SimpleNamespace(
        num_reqs_after_padding=1,
        num_tokens_after_padding=8,
        query_start_loc_np=np.array([0, 8]),
        input_ids=torch.arange(8),
        positions=torch.arange(8),
    )
    assert runner.model_state.prepare_inputs(input_batch, None)["ranking_batch"] is first
    assert runner.cudagraph_manager.run_fullgraph(desc) == "graph-output"
    stats = graph.get_ranking_graph_runtime_stats(SimpleNamespace(model_runner=runner))
    assert stats["full_replays"] == 1
    assert stats["full_replay_tokens"] == {"8": 1}
    assert stats["slot_hits"] == 1
    assert stats["slot_misses"] == 0
    assert stats["unrefreshed_full_replays"] == 1

    replacement_run = Mock(return_value="replacement")
    replacement = SimpleNamespace(run_fullgraph=replacement_run)
    runner.cudagraph_manager = replacement
    graph.install_ranking_graph_bridge(runner)
    assert runner.model_state.prepare_inputs(input_batch, None)["ranking_batch"] is first
    assert replacement.run_fullgraph(desc) == "replacement"
    replacement_run.assert_called_once_with(desc)


def test_initial_dummy_prepare_is_valid_for_repeated_warmup_replays() -> None:
    runner = _runner()
    run_fullgraph = Mock(return_value="warmup-output")
    runner.cudagraph_manager = SimpleNamespace(run_fullgraph=run_fullgraph)
    graph.install_ranking_graph_bridge(runner)
    first = runner.model_state.prepare_dummy_inputs(1, 8)["ranking_batch"]
    assert isinstance(first, RankingGraphBatch)
    desc = SimpleNamespace(num_tokens=8)
    assert runner.cudagraph_manager.run_fullgraph(desc) == "warmup-output"
    assert runner.cudagraph_manager.run_fullgraph(desc) == "warmup-output"
    assert run_fullgraph.call_count == 2
    stats = graph.get_ranking_graph_runtime_stats(SimpleNamespace(model_runner=runner))
    assert stats["full_replays"] == 2
    assert stats["full_replay_tokens"] == {"8": 2}
    assert stats["slot_hits"] == 0
    assert stats["slot_misses"] == 0
    assert stats["unrefreshed_full_replays"] == 0


def test_missing_slot_revokes_readiness_for_full_replay() -> None:
    runner = _runner()
    run_fullgraph = Mock(return_value="should-not-run")
    runner.cudagraph_manager = SimpleNamespace(run_fullgraph=run_fullgraph)
    graph.install_ranking_graph_bridge(runner)
    runner.model_state.prepare_dummy_inputs(1, 8)
    missing = SimpleNamespace(
        num_reqs_after_padding=1,
        num_tokens_after_padding=16,
        query_start_loc_np=np.array([0, 16]),
        input_ids=torch.arange(16),
        positions=torch.arange(16),
    )
    prepared = runner.model_state.prepare_inputs(missing, None)
    assert isinstance(prepared["ranking_batch"], RankingBatch)
    with pytest.raises(RuntimeError, match="last prepare state: 'stale'") as exc:
        runner.cudagraph_manager.run_fullgraph(SimpleNamespace(num_tokens=8))
    assert "slot_ready=False" in str(exc.value)
    run_fullgraph.assert_not_called()
    stats = graph.get_ranking_graph_runtime_stats(SimpleNamespace(model_runner=runner))
    assert stats["slot_misses"] == 1
    assert stats["unrefreshed_full_replays"] == 1


def test_absent_ranking_prepare_keeps_dummy_slot_ready() -> None:
    class NoRankingState:
        def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict:
            return {}

        def prepare_inputs(self, input_batch: SimpleNamespace, req_states: object) -> dict:
            return {"positions": input_batch.positions.clone()}

    runner = _runner()
    runner.model_state = NoRankingState()
    run_fullgraph = Mock(return_value="warmup-output")
    runner.cudagraph_manager = SimpleNamespace(run_fullgraph=run_fullgraph)
    graph.install_ranking_graph_bridge(runner)
    first = runner.model_state.prepare_dummy_inputs(1, 8)["ranking_batch"]
    assert isinstance(first, RankingGraphBatch)
    desc = SimpleNamespace(num_tokens=8)
    absent = runner.model_state.prepare_inputs(SimpleNamespace(positions=torch.arange(8)), None)
    assert "ranking_batch" not in absent
    stats = graph.get_ranking_graph_runtime_stats(SimpleNamespace(model_runner=runner))
    assert stats["last_prepare_state"] == "absent"
    assert stats["slot_ready"] is True
    assert runner.cudagraph_manager.run_fullgraph(desc) == "warmup-output"
    stats = graph.get_ranking_graph_runtime_stats(SimpleNamespace(model_runner=runner))
    assert stats["slot_hits"] == 0
    assert stats["slot_misses"] == 0
    assert stats["full_replays"] == 1
    assert stats["unrefreshed_full_replays"] == 0
    assert stats["full_replay_tokens"] == {"8": 1}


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
