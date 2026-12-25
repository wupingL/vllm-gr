# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Native FULL CUDA graph support for singleton HSTU ranking batches.

vLLM's native CUDA graph manager captures a fixed token capacity per graph.
HSTU ranking geometry also depends on the candidate count and history length,
so this module keeps static feature buffers per captured capacity and refreshes
them before each replay. The captured model computation itself is still the
native vLLM FULL graph path.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
from typing import Any

import torch

from vllm_gr.models.model.hstu import (
    RankingFeatures,
    RankingGraphBatch,
    build_hstu_attention_metadata,
    preprocess_ranking_batch,
)
from vllm_gr.v1.attention.backends.hstu_attn import HSTUAttentionMetadata

_GRAPH_SLOTS_ATTR = "_gr_ranking_graph_slots"
_GRAPH_BRIDGE_MARKER = "_vllm_gr_ranking_graph_bridge"


@dataclass
class RankingGraphSlot:
    """Static buffers for one FULL graph token capacity (one request)."""

    batch: RankingGraphBatch
    config: Any
    context_timestamps: torch.Tensor
    context_len: int
    token_capacity: int
    feature_width: int
    constant_seqlen: int


def _dummy_candidate_count(num_tokens: int) -> int:
    """Pick a positive candidate count matching the token parity."""
    if num_tokens % 2:
        return 1
    return min(2, num_tokens)


def _make_slot(
    runner: Any,
    num_tokens: int,
    config: Any,
    *,
    dtype: torch.dtype | None,
    device: torch.device,
    max_model_len: int | None,
    context_timestamps: torch.Tensor | None = None,
) -> RankingGraphSlot:
    context_len = int(config.contextual_seq_len)
    context_timestamps = (
        context_timestamps.to(device=device)
        if context_timestamps is not None
        else torch.zeros(context_len, dtype=torch.long, device=device)
    )
    token_capacity = int(num_tokens)
    feature_width = min(token_capacity, int(max_model_len or token_capacity))
    packed_capacity = feature_width + context_len
    features = RankingFeatures(
        item_ids=torch.zeros((1, feature_width), dtype=torch.long, device=device),
        category_ids=torch.zeros((1, feature_width), dtype=torch.long, device=device),
        actions=torch.zeros((1, feature_width), dtype=torch.long, device=device),
        timestamps=torch.zeros((1, packed_capacity), dtype=torch.long, device=device),
        user_ids=torch.zeros(1, dtype=torch.long, device=device),
        candidate_ids=torch.zeros(feature_width, dtype=torch.long, device=device),
        lengths=torch.zeros(1, dtype=torch.int32, device=device),
        model_lengths=torch.zeros(1, dtype=torch.int32, device=device),
        target_counts=torch.zeros(1, dtype=torch.int32, device=device),
        token_index=torch.zeros(packed_capacity, dtype=torch.long, device=device),
        candidate_index=torch.zeros(feature_width, dtype=torch.long, device=device),
    )
    constant_seqlen = max(int(max_model_len or token_capacity), token_capacity) + context_len
    metadata = HSTUAttentionMetadata(
        query_start_loc=torch.zeros(2, dtype=torch.int32, device=device),
        cu_seqlens_q=torch.zeros(2, dtype=torch.int32, device=device),
        max_seq_len=constant_seqlen,
        scaling_seqlen=constant_seqlen,
        packed_tokens=packed_capacity,
        num_targets=torch.zeros(1, dtype=torch.int32, device=device),
        max_num_targets=feature_width,
        normalization_scale=torch.ones((), dtype=torch.float32, device=device),
    )
    batch = RankingGraphBatch(
        features=features,
        metadata=metadata,
        output_index=torch.full((feature_width,), token_capacity, dtype=torch.long, device=device),
        output_tokens=token_capacity,
    )
    slot = RankingGraphSlot(
        batch=batch,
        config=config,
        context_timestamps=context_timestamps,
        context_len=context_len,
        token_capacity=token_capacity,
        feature_width=feature_width,
        constant_seqlen=constant_seqlen,
    )
    return slot


def _fill_slot(
    slot: RankingGraphSlot,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    qsl: list[int],
    candidate_num: list[int],
    uids: tuple[int, ...],
) -> None:
    """Copy one actual singleton batch into the slot's static buffers."""
    if len(qsl) != 2 or qsl[0] != 0:
        raise ValueError("HSTU graph replay requires one request starting at zero")
    if len(candidate_num) != 1 or len(uids) != 1:
        raise ValueError("HSTU graph replay requires one candidate count and one user id")
    end = int(qsl[1])
    count = int(candidate_num[0])
    if not 0 < end <= slot.feature_width:
        raise ValueError("HSTU graph replay token count exceeds its captured capacity")
    if not 0 < count <= end or (end - count) % 2:
        raise ValueError("HSTU graph replay requires a valid candidate count")
    length = (end - count) // 2 + count
    features = preprocess_ranking_batch(
        input_ids,
        positions,
        [0, end],
        [count],
        (int(uids[0]),),
        config=slot.config,
        context_timestamps=slot.context_timestamps,
        device=input_ids.device,
    )
    static = slot.batch.features
    static.item_ids.zero_()
    static.item_ids[:, :length].copy_(features.item_ids)
    static.category_ids.zero_()
    static.category_ids[:, :length].copy_(features.category_ids)
    static.actions.zero_()
    static.actions[:, :length].copy_(features.actions)
    static.timestamps.zero_()
    static.timestamps[:, : length + slot.context_len].copy_(features.timestamps)
    static.user_ids.copy_(features.user_ids)
    static.candidate_ids.zero_()
    static.candidate_ids[:count].copy_(features.candidate_ids)
    static.lengths.copy_(features.lengths)
    static.model_lengths.copy_(features.model_lengths)
    static.target_counts.copy_(features.target_counts)
    static.token_index.zero_()
    static.token_index[: length + slot.context_len].copy_(features.token_index)
    static.candidate_index.zero_()
    static.candidate_index[:count].copy_(features.candidate_index)

    output_index = slot.batch.output_index
    output_index.fill_(slot.token_capacity)
    output_index[:count].copy_(
        torch.arange(end - count, end, dtype=torch.long, device=input_ids.device)
    )
    actual = build_hstu_attention_metadata(
        [length],
        [count],
        context_len=slot.context_len,
        device=input_ids.device,
    )
    state = slot.batch.metadata
    state.query_start_loc.copy_(actual.query_start_loc)
    state.cu_seqlens_q.copy_(actual.cu_seqlens_q)
    state.num_targets.copy_(actual.num_targets)
    state.normalization_scale.fill_(float(actual.scaling_seqlen) / slot.constant_seqlen)


def _create_slot(runner: Any, num_tokens: int) -> RankingGraphSlot:
    vllm_config = runner.vllm_config
    model_config = vllm_config.model_config
    config = model_config.hf_config
    model = getattr(runner, "model", None)
    if model is None and hasattr(runner, "get_model"):
        model = runner.get_model()
    context = getattr(model, "_context_timestamps", None)
    if context is not None:
        context = context.detach()
    slot = _make_slot(
        runner,
        num_tokens,
        config,
        dtype=getattr(model_config, "dtype", None),
        device=getattr(runner, "device", None) or torch.device("cuda"),
        max_model_len=getattr(model_config, "max_model_len", None),
        context_timestamps=context,
    )
    dummy_end = slot.feature_width
    dummy_candidates = _dummy_candidate_count(dummy_end)
    dummy_ids = torch.zeros(num_tokens, dtype=torch.long, device=slot.context_timestamps.device)
    dummy_positions = torch.zeros_like(dummy_ids)
    _fill_slot(slot, dummy_ids, dummy_positions, [0, dummy_end], [dummy_candidates], (0,))
    return slot


def install_ranking_graph_bridge(runner: Any) -> None:
    """Wrap a V2 runner's native dummy/input preparation for HSTU FULL graphs."""
    if getattr(runner, _GRAPH_BRIDGE_MARKER, False):
        return
    vllm_config = getattr(runner, "vllm_config", None)
    compilation = getattr(vllm_config, "compilation_config", None)
    model_config = getattr(vllm_config, "model_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    mode = getattr(compilation, "cudagraph_mode", None)
    if (
        compilation is None
        or model_config is None
        or scheduler_config is None
        or getattr(model_config, "enforce_eager", True)
        or getattr(scheduler_config, "max_num_seqs", None) != 1
        or mode is None
        or not mode.has_full_cudagraphs()
    ):
        return
    model_state = getattr(runner, "model_state", None)
    if model_state is None:
        return
    slots: dict[int, RankingGraphSlot] = {}
    setattr(runner, _GRAPH_SLOTS_ATTR, slots)

    original_dummy = model_state.prepare_dummy_inputs

    @wraps(original_dummy)
    def prepare_dummy_inputs(num_reqs: int, num_tokens: int) -> dict[str, Any]:
        inputs = original_dummy(num_reqs, num_tokens)
        if num_reqs != 1:
            return inputs
        slot = slots.get(num_tokens)
        if slot is None:
            slot = _create_slot(runner, num_tokens)
            slots[num_tokens] = slot
        return {**inputs, "ranking_batch": slot.batch}

    original_prepare = model_state.prepare_inputs

    @wraps(original_prepare)
    def prepare_inputs(input_batch: Any, req_states: Any) -> dict[str, Any]:
        inputs = original_prepare(input_batch, req_states)
        ranking_batch = inputs.get("ranking_batch")
        if ranking_batch is None or isinstance(ranking_batch, RankingGraphBatch):
            return inputs
        num_reqs = int(getattr(input_batch, "num_reqs_after_padding", 0))
        num_tokens = int(getattr(input_batch, "num_tokens_after_padding", 0))
        slot = slots.get(num_tokens) if num_reqs == 1 else None
        if slot is None:
            return inputs
        query_start_loc = getattr(input_batch, "query_start_loc_np", None)
        if query_start_loc is None or len(query_start_loc) < 2:
            return inputs
        if len(ranking_batch.candidate_num) != 1 or len(ranking_batch.uids) != 1:
            return inputs
        _fill_slot(
            slot,
            input_batch.input_ids,
            input_batch.positions,
            [int(query_start_loc[0]), int(query_start_loc[1])],
            [int(ranking_batch.candidate_num[0])],
            (int(ranking_batch.uids[0]),),
        )
        return {**inputs, "ranking_batch": slot.batch}

    model_state.prepare_dummy_inputs = prepare_dummy_inputs
    model_state.prepare_inputs = prepare_inputs
    setattr(runner, _GRAPH_BRIDGE_MARKER, True)
