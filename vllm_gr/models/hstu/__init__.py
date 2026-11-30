# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Dense RecSDK HSTU registration and request metadata."""

from collections.abc import Mapping

from vllm_gr.models.registry import ScoringModelSpec

HSTU_ATTENTION = "hstu_jagged_attention"
HSTU_PAGED_ATTENTION = "hstu_paged_attention"
HSTU_METADATA_KEY = "vllm_gr_hstu"
HSTU_KV_CONNECTOR = "vllm_gr.models.hstu.kv_connector:HSTUKVConnector"

HSTU_SCORING = ScoringModelSpec(
    architecture="HSTUForCausalLM",
    model_type="hstu",
    config_target="vllm_gr.models.hstu.config:HSTUConfig",
    model_target="vllm_gr.models.hstu.model:HSTUForCausalLM",
    candidate_selector="vllm_gr.models.hstu:candidate_rows",
    capabilities=(HSTU_ATTENTION,),
    kv_connector=HSTU_KV_CONNECTOR,
    kv_capabilities=(HSTU_PAGED_ATTENTION,),
)


def history_stage(extra: Mapping | None) -> tuple[int, str | None, int]:
    metadata = (extra or {}).get(HSTU_METADATA_KEY)
    if not isinstance(metadata, Mapping):
        raise ValueError("HSTU scoring request is missing candidate metadata")
    stage = metadata.get("stage", 2)
    if type(stage) is not int or stage not in (0, 1, 2):
        raise ValueError("Invalid HSTU PD stage")
    if stage == 2:
        if "cache_id" in metadata or "history_length" in metadata:
            raise ValueError("Merged HSTU requests do not accept a history handle")
        return stage, None, 0
    cache_id = metadata.get("cache_id")
    length = metadata.get("history_length")
    if (
        not isinstance(cache_id, str)
        or len(cache_id) != 32
        or any(char not in "0123456789abcdef" for char in cache_id)
        or type(length) is not int
        or length <= 0
        or length % 2
    ):
        raise ValueError("Invalid HSTU history handle")
    return stage, cache_id, length


def candidate_count(extra: Mapping | None, length: int) -> int:
    stage, _, history_length = history_stage(extra)
    metadata = extra[HSTU_METADATA_KEY]
    count = metadata.get("candidate_count")
    if stage == 0:
        if type(count) is not int or count != 0 or length != history_length:
            raise ValueError("HSTU prefill requires the complete history and zero candidates")
        return 0
    if stage == 1 and count != length:
        raise ValueError("HSTU decode accepts only candidate tokens")
    if type(count) is not int or count < 1 or count > length or (length - count) % 2:
        raise ValueError("Invalid HSTU history and candidate lengths")
    return count


def candidate_rows(extra: Mapping | None, length: int) -> range:
    count = candidate_count(extra, length)
    return range(length - count, length) if count else range(1)  # Prefill completion.
