# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""MLCommons DLRM-v3 model registration and input contract."""

import hashlib
from collections.abc import Mapping

from vllm_gr.models.registry import ScoringModelSpec

MLCOMMONS_REVISION = "824914b306f62669d9de67d8c468f2f4cb6be0b7"
METADATA_KEY = "vllm_gr_dlrm_v3_hstu"
SPARSE_VERSION = "shake256-uniform-v1"
HISTORY_KEYS = (
    "item_id",
    "item_rating",
    "action_timestamp",
    "item_weights",
    "dummy_watch_time",
    "item_category_id",
)
CANDIDATE_KEYS = (
    "item_candidate_id",
    "item_candidate_rating",
    "item_query_time",
    "item_action_weights",
    "item_dummy_watchtime",
    "item_candidate_category_id",
)
# (logical table, row count, history/candidate feature names)
TABLES = (
    ("item_id", 1_000_000_000, ("item_id", "item_candidate_id")),
    ("item_category_id", 128, ("item_category_id", "item_candidate_category_id")),
    ("user_id", 10_000_000, ("user_id",)),
)

DLRM_V3_HSTU_SCORING = ScoringModelSpec(
    architecture="DLRMv3HSTUForRanking",
    model_type="dlrm_v3_hstu",
    config_target="vllm_gr.models.dlrm_v3_hstu.config:DLRMv3HSTUConfig",
    model_target="vllm_gr.models.dlrm_v3_hstu.model:DLRMv3HSTUForRanking",
    candidate_selector="vllm_gr.models.dlrm_v3_hstu:candidate_rows",
)


def validate_columns(columns: Mapping, keys: tuple[str, ...]) -> int:
    if not isinstance(columns, Mapping) or set(columns) != set(keys):
        raise ValueError(f"DLRM-v3 features must contain these columns: {keys}")
    first = columns[keys[0]]
    if not isinstance(first, (list, tuple)):
        raise ValueError(f"DLRM-v3 feature {keys[0]!r} requires a sequence")
    length = len(first)
    for key in keys:
        column = columns[key]
        if not isinstance(column, (list, tuple)) or len(column) != length:
            raise ValueError(f"Invalid DLRM-v3 column length for {key!r}")
        if any(type(value) is not int or not -(2**63) <= value < 2**63 for value in column):
            raise ValueError(f"DLRM-v3 column {key!r} requires signed 64-bit integers")
    return length


def candidate_rows(extra: Mapping | None, length: int) -> range:
    metadata = (extra or {}).get(METADATA_KEY)
    if not isinstance(metadata, Mapping):
        raise ValueError("Missing DLRM-v3 ranking features")
    history = metadata.get("history_length")
    candidates = metadata.get("candidate_count")
    if (
        type(history) is not int
        or history < 1
        or type(candidates) is not int
        or candidates < 1
        or history + candidates + 1 != length
    ):
        raise ValueError("DLRM-v3 prompt budget must cover context, history and candidates")
    return range(length - candidates, length)


def sparse_row_bytes(seed: int, table: str, row_id: int, width: int) -> bytes:
    """Return deterministic little-endian uniform samples, two bytes per element."""
    key = f"{SPARSE_VERSION}:{seed}:{table}:{row_id}".encode("ascii")
    return hashlib.shake_256(key).digest(2 * width)
