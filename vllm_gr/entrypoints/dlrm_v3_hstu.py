# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Structured requests for MLCommons DLRM-v3 candidate ranking."""

from collections.abc import Mapping
from dataclasses import dataclass

from vllm_gr.entrypoints.ranking import pool_candidate_scores
from vllm_gr.models.dlrm_v3_hstu import CANDIDATE_KEYS, HISTORY_KEYS, METADATA_KEY, validate_columns


@dataclass(frozen=True)
class DLRMv3RankRequest:
    request_id: str
    user_id: int
    history: Mapping[str, list[int] | tuple[int, ...]]
    candidates: Mapping[str, list[int] | tuple[int, ...]]


def encode_request(request: DLRMv3RankRequest):
    if (
        not request.request_id
        or type(request.user_id) is not int
        or not 0 <= request.user_id < 2**63
    ):
        raise ValueError("DLRM-v3 requires a request ID and a nonnegative user ID")
    history_len = validate_columns(request.history, HISTORY_KEYS)
    count = validate_columns(request.candidates, CANDIDATE_KEYS)
    if not history_len or not count:
        raise ValueError("DLRM-v3 requires history and candidates")
    metadata = {
        METADATA_KEY: {
            "history_length": history_len,
            "candidate_count": count,
            "user_id": request.user_id,
            "history": {key: list(values) for key, values in request.history.items()},
            "candidates": {key: list(values) for key, values in request.candidates.items()},
        }
    }
    return [0] * (1 + history_len + count), metadata


async def rank(engine, request: DLRMv3RankRequest):
    tokens, metadata = encode_request(request)
    candidate_ids = tuple(metadata[METADATA_KEY]["candidates"]["item_candidate_id"])
    return await pool_candidate_scores(engine, request.request_id, tokens, metadata, candidate_ids)
