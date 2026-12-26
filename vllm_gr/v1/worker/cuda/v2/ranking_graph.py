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

from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field
from functools import wraps
from typing import Any

import torch

from vllm_gr.models.model.hstu import (
    RankingFeatures,
    RankingGraphBatch,
)
from vllm_gr.v1.attention.backends.hstu_attn import HSTUAttentionMetadata

_GRAPH_SLOTS_ATTR = "_gr_ranking_graph_slots"
_GRAPH_BRIDGE_MARKER = "_vllm_gr_ranking_graph_bridge"
_GRAPH_STATS_ATTR = "_gr_ranking_graph_stats"
_GRAPH_REPLAY_MARKER = "_gr_ranking_graph_replay_counter"
_DEFAULT_CANDIDATE_CAPACITY = 512
_CANDIDATE_CONFIG_KEY = "hstu_ranking_graph"


@dataclass
class RankingGraphGeometry:
    """Static index tensors for one folded ranking geometry."""

    token_index: torch.Tensor
    candidate_index: torch.Tensor
    output_index: torch.Tensor


@dataclass
class RankingGraphSlot:
    """Static buffers for one FULL graph token capacity (one request)."""

    batch: RankingGraphBatch
    config: Any
    context_timestamps: torch.Tensor
    context_len: int
    token_capacity: int
    feature_width: int
    candidate_width: int
    constant_seqlen: int
    geometry_cache: dict[tuple[int, int], RankingGraphGeometry] = field(default_factory=dict)


def _dummy_candidate_count(num_tokens: int) -> int:
    """Pick a positive candidate count matching the token parity."""
    if num_tokens % 2:
        return 1
    return min(2, num_tokens)


def _configured_candidate_capacity(vllm_config: Any) -> int | None:
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, Mapping):
        return None
    section = additional.get(_CANDIDATE_CONFIG_KEY)
    if not isinstance(section, Mapping) or "candidate_capacity" not in section:
        return None
    value = section["candidate_capacity"]
    if type(value) is not int or value <= 0:
        raise ValueError(f"{_CANDIDATE_CONFIG_KEY}.candidate_capacity must be a positive integer")
    return value


def _make_slot(
    runner: Any,
    num_tokens: int,
    config: Any,
    *,
    dtype: torch.dtype | None,
    device: torch.device,
    max_model_len: int | None,
    context_timestamps: torch.Tensor | None = None,
    candidate_capacity: int | None = None,
) -> RankingGraphSlot:
    context_len = int(config.contextual_seq_len)
    context_timestamps = (
        context_timestamps.to(device=device)
        if context_timestamps is not None
        else torch.zeros(context_len, dtype=torch.long, device=device)
    )
    token_capacity = int(num_tokens)
    if token_capacity <= 0:
        raise ValueError("HSTU graph slot requires a positive token capacity")
    if candidate_capacity is None:
        candidate_capacity = _DEFAULT_CANDIDATE_CAPACITY
    if candidate_capacity <= 0:
        raise ValueError("HSTU graph slot requires a positive candidate capacity")
    candidate_width = min(token_capacity, int(candidate_capacity))
    # HSTU folds each history/action pair into one token. The widest valid
    # ranking layout within this token capacity and candidate cap is
    # (num_tokens + candidate_num) // 2, so do not size features by raw tokens.
    folded_capacity = (token_capacity + candidate_width) // 2
    feature_width = min(folded_capacity, int(max_model_len or token_capacity))
    packed_capacity = feature_width + context_len
    features = RankingFeatures(
        item_ids=torch.zeros((1, feature_width), dtype=torch.long, device=device),
        category_ids=torch.zeros((1, feature_width), dtype=torch.long, device=device),
        actions=torch.zeros((1, feature_width), dtype=torch.long, device=device),
        timestamps=torch.zeros((1, packed_capacity), dtype=torch.long, device=device),
        user_ids=torch.zeros(1, dtype=torch.long, device=device),
        candidate_ids=torch.zeros(candidate_width, dtype=torch.long, device=device),
        lengths=torch.zeros(1, dtype=torch.int32, device=device),
        model_lengths=torch.zeros(1, dtype=torch.int32, device=device),
        target_counts=torch.zeros(1, dtype=torch.int32, device=device),
        token_index=torch.zeros(packed_capacity, dtype=torch.long, device=device),
        candidate_index=torch.zeros(candidate_width, dtype=torch.long, device=device),
    )
    constant_seqlen = max(int(max_model_len or token_capacity), token_capacity) + context_len
    metadata = HSTUAttentionMetadata(
        query_start_loc=torch.zeros(2, dtype=torch.int32, device=device),
        cu_seqlens_q=torch.zeros(2, dtype=torch.int32, device=device),
        max_seq_len=constant_seqlen,
        scaling_seqlen=constant_seqlen,
        packed_tokens=packed_capacity,
        num_targets=torch.zeros(1, dtype=torch.int32, device=device),
        max_num_targets=candidate_width,
        normalization_scale=torch.ones((), dtype=torch.float32, device=device),
    )
    batch = RankingGraphBatch(
        features=features,
        metadata=metadata,
        output_index=torch.full(
            (candidate_width,), token_capacity, dtype=torch.long, device=device
        ),
        output_tokens=token_capacity,
    )
    slot = RankingGraphSlot(
        batch=batch,
        config=config,
        context_timestamps=context_timestamps,
        context_len=context_len,
        token_capacity=token_capacity,
        feature_width=feature_width,
        candidate_width=candidate_width,
        constant_seqlen=constant_seqlen,
    )
    return slot


def _make_geometry(
    slot: RankingGraphSlot, length: int, count: int, end: int
) -> RankingGraphGeometry:
    device = slot.batch.features.item_ids.device
    token_index = torch.zeros(
        slot.feature_width + slot.context_len, dtype=torch.long, device=device
    )
    valid_rows = length + slot.context_len
    token_index[:valid_rows] = torch.arange(valid_rows, dtype=torch.long, device=device)
    candidate_index = torch.zeros(slot.candidate_width, dtype=torch.long, device=device)
    candidate_start = valid_rows - count
    candidate_index[:count] = torch.arange(
        candidate_start, candidate_start + count, dtype=torch.long, device=device
    )
    output_index = torch.full(
        (slot.candidate_width,), slot.token_capacity, dtype=torch.long, device=device
    )
    output_index[:count] = torch.arange(end - count, end, dtype=torch.long, device=device)
    return RankingGraphGeometry(
        token_index=token_index,
        candidate_index=candidate_index,
        output_index=output_index,
    )


def _fill_slot(
    slot: RankingGraphSlot,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    qsl: list[int],
    candidate_num: list[int],
    uids: tuple[int, ...],
) -> None:
    """Refresh one singleton batch in place; geometry is cached per slot."""
    if len(qsl) != 2 or qsl[0] != 0:
        raise ValueError("HSTU graph replay requires one request starting at zero")
    if len(candidate_num) != 1 or len(uids) != 1:
        raise ValueError("HSTU graph replay requires one candidate count and one user id")
    end = int(qsl[1])
    count = int(candidate_num[0])
    if not 0 < end <= slot.token_capacity:
        raise ValueError("HSTU graph replay token count exceeds its captured capacity")
    if not 0 < count <= end or (end - count) % 2:
        raise ValueError("HSTU graph replay requires a valid candidate count")
    length = (end - count) // 2 + count
    if length > slot.feature_width:
        raise ValueError(
            f"HSTU graph replay folded length {length} exceeds its feature capacity "
            f"{slot.feature_width}; increase candidate_capacity or use eager mode"
        )
    if count > slot.candidate_width:
        raise ValueError(
            f"HSTU graph replay candidate_num {count} exceeds its candidate capacity "
            f"{slot.candidate_width}; increase candidate_capacity or use eager mode"
        )
    geometry = slot.geometry_cache.get((length, count))
    if geometry is None:
        geometry = _make_geometry(slot, length, count, end)
        slot.geometry_cache[(length, count)] = geometry

    features = slot.batch.features
    context_len = slot.context_len
    history_count = length - count
    history = input_ids[: 2 * history_count]
    candidates = input_ids[end - count : end]
    features.item_ids[0, :history_count].copy_(history[0::2])
    features.item_ids[0, history_count:length].copy_(candidates)
    features.item_ids[0, length:].zero_()
    category_row = features.category_ids[0, :length]
    category_row.copy_(features.item_ids[0, :length])
    category_row.remainder_(slot.config.embedding_config("category").vocab_size)
    features.category_ids[0, length:].zero_()
    features.actions[0, :history_count].copy_(history[1::2])
    features.actions[0, :history_count].sub_(slot.config.input_item_vocab_size).clamp_min_(0)
    features.actions[0, history_count:].zero_()

    timestamps = features.timestamps[0]
    timestamps[:context_len].copy_(slot.context_timestamps)
    timestamps[context_len : length + context_len].zero_()
    if history_count:
        timestamps[context_len : context_len + history_count].copy_(
            positions[0 : 2 * history_count : 2]
        )
        timestamps[context_len + history_count : length + context_len].fill_(
            timestamps[context_len + history_count - 1]
        )
    timestamps[length + context_len :].zero_()
    features.user_ids.fill_(int(uids[0]))
    features.candidate_ids[:count].copy_(candidates)
    features.candidate_ids[count:].zero_()
    features.lengths.fill_(length)
    features.model_lengths.fill_(length + context_len)
    features.target_counts.fill_(count)
    features.token_index.copy_(geometry.token_index)
    features.candidate_index.copy_(geometry.candidate_index)
    slot.batch.output_index.copy_(geometry.output_index)

    state = slot.batch.metadata
    state.query_start_loc[0].zero_()
    state.query_start_loc[1].fill_(end)
    state.cu_seqlens_q[0].zero_()
    state.cu_seqlens_q[1].fill_(length + context_len)
    state.num_targets.fill_(count)
    # The captured kernel divides by the fixed divisor S. Recover the actual
    # per-request normalization (divide by L) by multiplying by S / L.
    state.normalization_scale.fill_(slot.constant_seqlen / float(length + context_len))


def _create_slot(
    runner: Any, num_tokens: int, candidate_capacity: int | None = None
) -> RankingGraphSlot:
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
        candidate_capacity=candidate_capacity,
    )
    dummy_end = num_tokens
    dummy_candidates = _dummy_candidate_count(dummy_end)
    dummy_ids = torch.zeros(num_tokens, dtype=torch.long, device=slot.context_timestamps.device)
    dummy_positions = torch.zeros_like(dummy_ids)
    _fill_slot(slot, dummy_ids, dummy_positions, [0, dummy_end], [dummy_candidates], (0,))
    return slot


def _runtime_stats(runner: Any) -> dict[str, Any]:
    stats = getattr(runner, _GRAPH_STATS_ATTR, None)
    if stats is None:
        stats = {
            "slot_hits": 0,
            "slot_misses": 0,
            "full_replays": 0,
            "unrefreshed_full_replays": 0,
            "full_replay_tokens": {},
            "_last_prepare": "not_prepared",
            "_slot_ready": False,
        }
        setattr(runner, _GRAPH_STATS_ATTR, stats)
    return stats


def _ensure_replay_counter(runner: Any) -> None:
    manager = getattr(runner, "cudagraph_manager", None)
    if manager is None or getattr(manager, _GRAPH_REPLAY_MARKER, False):
        return
    original_run_fullgraph = manager.run_fullgraph

    @wraps(original_run_fullgraph)
    def run_fullgraph(desc: Any) -> Any:
        stats = _runtime_stats(runner)
        last_prepare = stats["_last_prepare"]
        if not stats.get("_slot_ready", False):
            stats["unrefreshed_full_replays"] += 1
            raise RuntimeError(
                "FULL CUDA graph replay requested without a refreshed HSTU ranking slot "
                f"(last prepare state: {last_prepare!r}, "
                f"slot_ready={bool(stats.get('_slot_ready', False))})"
            )
        tokens = int(desc.num_tokens)
        stats["full_replays"] += 1
        by_tokens = stats["full_replay_tokens"]
        by_tokens[tokens] = int(by_tokens.get(tokens, 0)) + 1
        return original_run_fullgraph(desc)

    manager.run_fullgraph = run_fullgraph
    setattr(manager, _GRAPH_REPLAY_MARKER, True)


def get_ranking_graph_runtime_stats(worker: Any) -> dict[str, Any]:
    """Return cumulative native FULL graph counters for the ranking runner."""
    runner = getattr(worker, "model_runner", None)
    if runner is None:
        raise RuntimeError("worker has no model_runner for ranking graph diagnostics")
    stats = getattr(runner, _GRAPH_STATS_ATTR, None)
    slots = getattr(runner, _GRAPH_SLOTS_ATTR, {})
    if not isinstance(stats, dict):
        return {"available": False}
    return {
        "available": True,
        "runner": type(runner).__name__,
        "captured_token_sizes": sorted(int(size) for size in slots),
        "slot_hits": int(stats["slot_hits"]),
        "slot_misses": int(stats["slot_misses"]),
        "full_replays": int(stats["full_replays"]),
        "unrefreshed_full_replays": int(stats["unrefreshed_full_replays"]),
        "slot_ready": bool(stats.get("_slot_ready", False)),
        "last_prepare_state": stats.get("_last_prepare"),
        "full_replay_tokens": {
            str(tokens): int(count) for tokens, count in sorted(stats["full_replay_tokens"].items())
        },
    }


def install_ranking_graph_bridge(runner: Any) -> None:
    """Wrap a V2 runner's native dummy/input preparation for HSTU FULL graphs."""
    if getattr(runner, _GRAPH_BRIDGE_MARKER, False):
        _ensure_replay_counter(runner)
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
    stats = _runtime_stats(runner)
    candidate_capacity = _configured_candidate_capacity(vllm_config)

    original_dummy = model_state.prepare_dummy_inputs

    @wraps(original_dummy)
    def prepare_dummy_inputs(num_reqs: int, num_tokens: int) -> dict[str, Any]:
        inputs = original_dummy(num_reqs, num_tokens)
        if num_reqs != 1:
            return inputs
        slot = slots.get(num_tokens)
        if slot is None:
            slot = _create_slot(runner, num_tokens, candidate_capacity)
            slots[num_tokens] = slot
        # Capture warmup replays straight from this dummy-refreshed batch.
        stats["_last_prepare"] = "refreshed"
        stats["_slot_ready"] = True
        return {**inputs, "ranking_batch": slot.batch}

    original_prepare = model_state.prepare_inputs

    @wraps(original_prepare)
    def prepare_inputs(input_batch: Any, req_states: Any) -> dict[str, Any]:
        inputs = original_prepare(input_batch, req_states)
        ranking_batch = inputs.get("ranking_batch")
        if ranking_batch is None:
            # Capture warmup may issue a non-ranking prepare after the dummy
            # prepare; it does not invalidate the already refreshed slot.
            stats["_last_prepare"] = "absent"
            return inputs
        if isinstance(ranking_batch, RankingGraphBatch):
            stats["_last_prepare"] = "refreshed"
            stats["_slot_ready"] = True
            return inputs
        num_reqs = int(getattr(input_batch, "num_reqs_after_padding", 0))
        num_tokens = int(getattr(input_batch, "num_tokens_after_padding", 0))
        slot = slots.get(num_tokens) if num_reqs == 1 else None
        if slot is None:
            stats["_last_prepare"] = "stale"
            stats["_slot_ready"] = False
            stats["slot_misses"] += 1
            return inputs
        query_start_loc = getattr(input_batch, "query_start_loc_np", None)
        if query_start_loc is None or len(query_start_loc) < 2:
            stats["_last_prepare"] = "stale"
            stats["_slot_ready"] = False
            stats["slot_misses"] += 1
            return inputs
        if len(ranking_batch.candidate_num) != 1 or len(ranking_batch.uids) != 1:
            stats["_last_prepare"] = "stale"
            stats["_slot_ready"] = False
            stats["slot_misses"] += 1
            return inputs
        stats["_last_prepare"] = "stale"
        stats["_slot_ready"] = False
        _fill_slot(
            slot,
            input_batch.input_ids,
            input_batch.positions,
            [int(query_start_loc[0]), int(query_start_loc[1])],
            [int(ranking_batch.candidate_num[0])],
            (int(ranking_batch.uids[0]),),
        )
        stats["_last_prepare"] = "refreshed"
        stats["_slot_ready"] = True
        stats["slot_hits"] += 1
        return {**inputs, "ranking_batch": slot.batch}

    model_state.prepare_dummy_inputs = prepare_dummy_inputs
    model_state.prepare_inputs = prepare_inputs
    setattr(runner, _GRAPH_BRIDGE_MARKER, True)
    _ensure_replay_counter(runner)
