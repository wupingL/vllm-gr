# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Offline candidate ranking using the native pooling API."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from vllm_gr.entrypoints.ranking import CandidateScore, decode_scores, pool_candidate_scores
from vllm_gr.models.hstu import HSTU_KV_CONNECTOR, HSTU_METADATA_KEY, history_stage

if TYPE_CHECKING:
    from vllm.v1.engine.async_llm import AsyncLLM


@dataclass(frozen=True)
class RankRequest:
    request_id: str
    history: tuple[tuple[int, int], ...]
    candidate_ids: tuple[int, ...]


@dataclass(frozen=True)
class HistoryHandle:
    cache_id: str
    length: int


def _encode_history(history, item_vocab_size, action_vocab_size):
    if item_vocab_size < 1 or action_vocab_size < 1:
        raise ValueError("HSTU vocabularies must be non-empty")
    tokens = []
    for item, action in history:
        if type(item) is not int or not 0 <= item < item_vocab_size:
            raise ValueError("HSTU history item is outside the item vocabulary")
        if type(action) is not int or not 0 <= action < action_vocab_size:
            raise ValueError("HSTU action is outside the action vocabulary")
        tokens.extend((item, item_vocab_size + action))
    return tokens


def encode_request(request: RankRequest, item_vocab_size: int, action_vocab_size: int):
    if not request.request_id or not request.candidate_ids:
        raise ValueError("HSTU requires a request ID and at least one candidate")
    tokens = _encode_history(request.history, item_vocab_size, action_vocab_size)
    for item in request.candidate_ids:
        if type(item) is not int or not 0 <= item < item_vocab_size:
            raise ValueError("HSTU candidate is outside the item vocabulary")
        tokens.append(item)
    return tokens, {HSTU_METADATA_KEY: {"candidate_count": len(request.candidate_ids)}}


def decode_result(request: RankRequest, scores: list[float]) -> tuple[CandidateScore, ...]:
    return decode_scores(request.candidate_ids, scores)


async def rank(
    engine: AsyncLLM,
    request: RankRequest,
    *,
    item_vocab_size: int,
    action_vocab_size: int,
) -> tuple[CandidateScore, ...]:
    tokens, extra = encode_request(request, item_vocab_size, action_vocab_size)
    return await pool_candidate_scores(
        engine, request.request_id, tokens, extra, request.candidate_ids
    )


def history_transfer_config(cache_dir: str | Path, cache_version: str, kv_role: str = "kv_both"):
    from vllm.config import KVTransferConfig

    module, name = HSTU_KV_CONNECTOR.split(":")
    return KVTransferConfig(
        kv_connector=name,
        kv_connector_module_path=module,
        kv_role=kv_role,
        kv_connector_extra_config={
            "cache_dir": str(Path(cache_dir).resolve(strict=True)),
            "cache_version": cache_version,
        },
    )


async def prefill_history(
    engine: AsyncLLM,
    request_id: str,
    history: tuple[tuple[int, int], ...],
    *,
    item_vocab_size: int,
    action_vocab_size: int,
) -> HistoryHandle:
    if not request_id or not history:
        raise ValueError("HSTU prefill requires a request ID and nonempty history")
    tokens = _encode_history(history, item_vocab_size, action_vocab_size)
    handle = HistoryHandle(uuid4().hex, len(tokens))
    extra = {
        HSTU_METADATA_KEY: {
            "stage": 0,
            "cache_id": handle.cache_id,
            "history_length": handle.length,
            "candidate_count": 0,
        }
    }
    # The pooler's single acknowledgment row becomes visible after KV publication.
    await pool_candidate_scores(engine, request_id, tokens, extra, (0,))
    return handle


async def rank_from_history(
    engine: AsyncLLM,
    request_id: str,
    handle: HistoryHandle,
    candidate_ids: tuple[int, ...],
    *,
    item_vocab_size: int,
) -> tuple[CandidateScore, ...]:
    tokens, extra = encode_request(RankRequest(request_id, (), candidate_ids), item_vocab_size, 1)
    extra[HSTU_METADATA_KEY].update(stage=1, cache_id=handle.cache_id, history_length=handle.length)
    history_stage(extra)
    return await pool_candidate_scores(engine, request_id, tokens, extra, candidate_ids)
