# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Offline candidate ranking using the native pooling API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm_gr.entrypoints.ranking import CandidateScore, decode_scores, pool_candidate_scores
from vllm_gr.models.hstu import HSTU_METADATA_KEY

if TYPE_CHECKING:
    from vllm.v1.engine.async_llm import AsyncLLM


@dataclass(frozen=True)
class RankRequest:
    request_id: str
    history: tuple[tuple[int, int], ...]
    candidate_ids: tuple[int, ...]


def encode_request(request: RankRequest, item_vocab_size: int, action_vocab_size: int):
    if not request.request_id or not request.candidate_ids:
        raise ValueError("HSTU requires a request ID and at least one candidate")
    if item_vocab_size < 1 or action_vocab_size < 1:
        raise ValueError("HSTU vocabularies must be non-empty")
    tokens = []
    for item, action in request.history:
        if type(item) is not int or not 0 <= item < item_vocab_size:
            raise ValueError("HSTU history item is outside the item vocabulary")
        if type(action) is not int or not 0 <= action < action_vocab_size:
            raise ValueError("HSTU action is outside the action vocabulary")
        tokens.extend((item, item_vocab_size + action))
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
