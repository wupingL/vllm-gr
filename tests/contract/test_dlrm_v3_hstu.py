# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Host contracts for DLRM-v3 feature transport and generated sparse rows."""

import json
from dataclasses import replace

import pytest

from vllm_gr.entrypoints.dlrm_v3_hstu import DLRMv3RankRequest, encode_request
from vllm_gr.entrypoints.ranking import decode_scores
from vllm_gr.models.dlrm_v3_hstu import (
    CANDIDATE_KEYS,
    HISTORY_KEYS,
    METADATA_KEY,
    TABLES,
    candidate_rows,
    sparse_row_bytes,
)

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def request():
    return DLRMv3RankRequest(
        "rank-1",
        15,
        {name: [2, 3] for name in HISTORY_KEYS},
        {name: [7, 7, 8] for name in CANDIDATE_KEYS},
    )


def test_dlrm_v3_preserves_full_budget_and_candidate_identity():
    req = request()
    tokens, metadata = encode_request(req)
    assert len(tokens) == 1 + 2 + 3
    assert candidate_rows(json.loads(json.dumps(metadata)), len(tokens)) == range(3, 6)
    assert metadata[METADATA_KEY]["candidates"]["item_candidate_id"] == [7, 7, 8]
    results = decode_scores((7, 7, 8), [0.25, 0.25, 0.5])
    assert [(row.candidate_index, row.item_id) for row in results] == [(0, 7), (1, 7), (2, 8)]
    with pytest.raises(ValueError, match="prompt budget"):
        candidate_rows(metadata, len(tokens) - 1)


def test_dlrm_v3_validates_columns_before_scheduling():
    original = request()
    with pytest.raises(ValueError, match="column length"):
        encode_request(replace(original, history={**original.history, "item_weights": [1]}))
    with pytest.raises(ValueError, match="64-bit"):
        encode_request(replace(original, history={**original.history, "item_id": [2, 2**63]}))
    with pytest.raises(ValueError, match="must contain"):
        encode_request(replace(original, candidates={}))


def test_sparse_rows_are_order_independent_and_shared_per_table():
    table_for_feature = {feature: table for table, _, names in TABLES for feature in names}
    item_row = sparse_row_bytes(42, table_for_feature["item_id"], 7, 64)
    sparse_row_bytes(42, "item_id", 999_999_999, 64)
    assert len(item_row) == 128
    assert sparse_row_bytes(42, table_for_feature["item_candidate_id"], 7, 64) == item_row
    assert sparse_row_bytes(43, "item_id", 7, 64) != item_row
    assert sparse_row_bytes(42, "user_id", 7, 64) != item_row
