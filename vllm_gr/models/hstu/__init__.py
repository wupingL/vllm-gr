# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Dense RecSDK HSTU registration and request metadata."""

from collections.abc import Mapping

from vllm_gr.models.registry import ScoringModelSpec

HSTU_ATTENTION = "hstu_jagged_attention"
HSTU_METADATA_KEY = "vllm_gr_hstu"

HSTU_SCORING = ScoringModelSpec(
    architecture="HSTUForCausalLM",
    model_type="hstu",
    config_target="vllm_gr.models.hstu.config:HSTUConfig",
    model_target="vllm_gr.models.hstu.model:HSTUForCausalLM",
    candidate_selector="vllm_gr.models.hstu:candidate_rows",
    capabilities=(HSTU_ATTENTION,),
)


def candidate_count(extra: Mapping | None, length: int) -> int:
    metadata = (extra or {}).get(HSTU_METADATA_KEY)
    if not isinstance(metadata, Mapping):
        raise ValueError("HSTU scoring request is missing candidate metadata")
    count = metadata.get("candidate_count")
    if type(count) is not int or count < 1 or count > length or (length - count) % 2:
        raise ValueError("Invalid HSTU history and candidate lengths")
    return count


def candidate_rows(extra: Mapping | None, length: int) -> range:
    return range(length - candidate_count(extra, length), length)
