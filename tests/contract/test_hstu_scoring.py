# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""HSTU request and V1 eager batch contracts."""

from types import SimpleNamespace

import pytest

from vllm_gr.entrypoints.hstu import RankRequest, decode_result, encode_request
from vllm_gr.models.hstu import candidate_count, candidate_rows
from vllm_gr.v1.worker.runner_binding import (
    ScoringBatch,
    ScoringBinding,
    scheduled_scoring_tokens,
    scoring_batch,
)

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_candidate_positions_preserve_duplicate_ids():
    request = RankRequest("req", ((4, 2),), (7, 7, 8))
    tokens, metadata = encode_request(request, 10, 3)
    assert tokens == [4, 12, 7, 7, 8]
    assert candidate_count(metadata, len(tokens)) == 3
    assert [(x.candidate_index, x.item_id) for x in decode_result(request, [0.1, 0.2, 0.3])] == [
        (0, 7),
        (1, 7),
        (2, 8),
    ]


def test_forward_metadata_uses_runner_order_and_resets_after_error():
    two = RankRequest("two", ((4, 2),), (7, 8))
    one = RankRequest("one", ((3, 1),), (6,))
    ordered = [two, one]
    metadata = SimpleNamespace(
        prompt_lens=SimpleNamespace(tolist=lambda: [4, 3]),
        pooling_params=[
            SimpleNamespace(extra_kwargs=encode_request(item, 10, 3)[1]) for item in ordered
        ],
    )
    runner = SimpleNamespace(
        input_batch=SimpleNamespace(
            req_ids=["two", "one"],
            get_pooling_metadata=lambda: metadata,
        )
    )
    binding = ScoringBinding(candidate_rows, {})
    with binding.forward_scope(runner):
        assert scoring_batch.get() is None  # Native warmup.
    token = scheduled_scoring_tokens.set({"one": 3, "two": 4})
    try:
        with pytest.raises(RuntimeError, match="forward failed"), binding.forward_scope(runner):
            assert scoring_batch.get() == ScoringBatch(
                ("two", "one"), (0, 4, 7), (range(2, 4), range(2, 3))
            )
            raise RuntimeError("forward failed")
        assert scoring_batch.get() is None
    finally:
        scheduled_scoring_tokens.reset(token)
