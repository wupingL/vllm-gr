# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Platform-neutral request and output handling for dense HSTU ranking."""

from __future__ import annotations

from typing import Any

import torch

from vllm_gr.models.registry import ranking_gr_model, ranking_model_registration
from vllm_gr.v1.worker import ranking_common

_V2_RANKING_REGISTRY_ATTR = "_gr_v2_ranking_params"
_V2_RANKING_SCHEDULER_OUTPUT_ATTR = "_gr_v2_scheduler_output"


def _registry(runner: Any) -> dict[str, dict]:
    table = getattr(runner, _V2_RANKING_REGISTRY_ATTR, None)
    if table is None:
        table = {}
        setattr(runner, _V2_RANKING_REGISTRY_ATTR, table)
    return table


def record_ranking_requests_v2(runner: Any, scheduler_output: Any) -> None:
    table = _registry(runner)
    for new_req_data in scheduler_output.scheduled_new_reqs:
        sampling_params = new_req_data.sampling_params
        extra_args = getattr(sampling_params, "extra_args", None)
        params = extra_args.get("gr_params") if isinstance(extra_args, dict) else None
        if isinstance(params, dict):
            table[new_req_data.req_id] = params
        else:
            table.pop(new_req_data.req_id, None)


def forget_ranking_requests_v2(runner: Any, finished_req_ids: Any) -> None:
    table = getattr(runner, _V2_RANKING_REGISTRY_ATTR, None)
    if not table:
        return
    for req_id in finished_req_ids or ():
        table.pop(req_id, None)


def collect_ranking_params_v2(runner: Any, input_batch: Any, device: Any):
    table = getattr(runner, _V2_RANKING_REGISTRY_ATTR, None)
    if not table:
        return None
    req_ids = input_batch.req_ids[: input_batch.num_reqs]
    selected = [table.get(req_id) for req_id in req_ids]
    present = [params is not None for params in selected]
    if not any(present):
        return None
    if not all(present):
        raise ValueError("Ranking batches cannot mix requests with and without gr_params")
    registration = ranking_model_registration(getattr(runner, "vllm_config", None))
    if registration is None:
        return None
    num_targets = []
    uids = []
    for params in selected:
        candidate_num = ranking_common.ranking_candidate_num(params)
        request_uids = ranking_common.ranking_uids(params)
        if (
            registration.max_ranking_uids is not None
            and len(request_uids) > registration.max_ranking_uids
        ):
            raise ValueError(
                f"{type(runner).__name__} ranking supports at most "
                f"{registration.max_ranking_uids} UID per request"
            )
        num_targets.append(candidate_num)
        uids.append(request_uids[0])
    return torch.tensor(num_targets, dtype=torch.int32, device=device), tuple(uids)


def publish_ranking_params_v2(runner: Any, ranking: Any) -> None:
    published = False
    for kv_cache_groups in getattr(runner, "attn_groups", None) or []:
        for attn_group in kv_cache_groups:
            for builder in getattr(attn_group, "metadata_builders", []) or []:
                setter = getattr(builder, "set_ranking_params", None)
                if setter is not None:
                    setter(ranking)
                    published = True
    if ranking is not None and not published:
        raise RuntimeError(
            "Ranking batch reached a V2 runner with no ranking metadata builder"
        )


def prepare_ranking_batch_v2(runner: Any, input_batch: Any, device: Any) -> None:
    """Publish model-specific ranking metadata when the model requests it."""
    registration = ranking_model_registration(getattr(runner, "vllm_config", None))
    if registration is None or not registration.publishes_ranking_attention_metadata:
        return
    publish_ranking_params_v2(
        runner, collect_ranking_params_v2(runner, input_batch, device)
    )


def maybe_return_ranking_output_v2(
    runner: Any,
    *,
    async_output_factory=None,
):
    """Build ranking output, delegating optional async D2H to the platform."""
    if not ranking_gr_model(getattr(runner, "vllm_config", None)):
        return None
    state = getattr(runner, "execute_model_state", None)
    if state is None:
        return None
    scheduler_output = getattr(runner, _V2_RANKING_SCHEDULER_OUTPUT_ATTR, None)
    if scheduler_output is None:
        raise RuntimeError("Ranking output requires the scheduler output of this step")

    hidden_states = state.hidden_states
    input_batch = state.input_batch
    if not isinstance(hidden_states, torch.Tensor):
        raise TypeError("Ranking output must be a tensor")

    req_ids = list(input_batch.req_ids[: input_batch.num_reqs])
    model_output = hidden_states[: scheduler_output.total_num_scheduled_tokens]
    table = _registry(runner)
    if not any(req_id in table for req_id in req_ids):
        return None
    for req_id in req_ids:
        if req_id not in table:
            raise ValueError(
                "Ranking batches cannot mix requests with and without gr_params"
            )

    prompt_logprobs = {}
    offset = 0
    for index, req_id in enumerate(req_ids):
        params = table[req_id]
        start = int(input_batch.query_start_loc[index])
        end = int(input_batch.query_start_loc[index + 1])
        prompt_token_ids = input_batch.input_ids[start:end].tolist()
        num_tokens = end - start
        num_uids = len(ranking_common.ranking_uids(params))
        if num_tokens % num_uids:
            raise ValueError(
                f"Ranking request {req_id!r} scheduled {num_tokens} tokens "
                f"for {num_uids} uids"
            )
        prompt_logprobs[req_id] = ranking_common.build_candidate_ranking_output(
            params,
            prompt_token_ids,
            model_output,
            req_id,
            offset,
            num_tokens,
            num_tokens // num_uids,
        )
        offset += num_tokens

    runner.execute_model_state = None
    setattr(runner, _V2_RANKING_SCHEDULER_OUTPUT_ATTR, None)
    output = ranking_common.assemble_ranking_output(req_ids, prompt_logprobs, None)
    scheduler_config = getattr(
        getattr(runner, "vllm_config", None), "scheduler_config", None
    )
    if getattr(scheduler_config, "async_scheduling", False):
        if async_output_factory is None:
            raise RuntimeError("This platform does not support async HSTU ranking output")
        return async_output_factory(runner, output, prompt_logprobs)
    output.prompt_logprobs_dict = prompt_logprobs
    return output
