# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Shared candidate ranking transport through native pooling."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.engine.async_llm import AsyncLLM


@dataclass(frozen=True)
class CandidateScore:
    candidate_index: int
    item_id: int
    score: float


def decode_scores(
    candidate_ids: tuple[int, ...], scores: list[float]
) -> tuple[CandidateScore, ...]:
    if len(scores) != len(candidate_ids) or not all(map(isfinite, scores)):
        raise ValueError("The scoring model returned invalid candidate scores")
    return tuple(
        CandidateScore(index, item, score)
        for index, (item, score) in enumerate(zip(candidate_ids, scores, strict=True))
    )


async def pool_candidate_scores(
    engine: AsyncLLM,
    request_id: str,
    tokens: list[int],
    extra: dict,
    candidate_ids: tuple[int, ...],
) -> tuple[CandidateScore, ...]:
    from vllm.pooling_params import PoolingParams

    params = PoolingParams(task="token_classify", use_activation=False, extra_kwargs=extra)
    async for output in engine.encode({"prompt_token_ids": tokens}, params, request_id):
        if output.finished:
            scores = output.outputs.data
            if scores.ndim not in (1, 2) or (scores.ndim == 2 and scores.shape[1] != 1):
                raise ValueError("Expected one scalar score per candidate")
            return decode_scores(candidate_ids, scores.reshape(-1).tolist())
    raise RuntimeError("Scoring pooling ended without a terminal result")
