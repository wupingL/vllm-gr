# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Publish ranking-only request results and finish the native request."""

from __future__ import annotations

from collections import defaultdict
from typing import Any


def update_ranking_from_output(
    scheduler: Any,
    scheduler_output: Any,
    model_runner_output: Any,
) -> dict[int, Any]:
    from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
    from vllm.v1.request import RequestStatus

    prompt_logprobs = model_runner_output.prompt_logprobs_dict
    request_ids = [
        req_id
        for req_id in scheduler_output.num_scheduled_tokens
        if req_id in prompt_logprobs
    ]
    if not request_ids:
        raise ValueError("Ranking output did not contain any candidate values")

    for req_id in request_ids:
        request = scheduler.requests.get(req_id)
        if request is None:
            raise ValueError(f"Ranking output references unknown request {req_id!r}")
        request.num_in_flight_tokens = max(
            0,
            request.num_in_flight_tokens
            - int(scheduler_output.num_scheduled_tokens[req_id]),
        )
        # AsyncScheduler reserves one sampled-token placeholder per step before
        # the model runs. Ranking-only requests terminate without producing that
        # token, so clear the reservation before native request cleanup.
        request.num_output_placeholders = 0
        request.spec_token_ids = []

    prefill_stats = {
        req_id: request.take_prefill_stats()
        for req_id in request_ids
        if (request := scheduler.requests.get(req_id)) is not None
    }
    finished_requests = scheduler.finish_requests(
        request_ids,
        RequestStatus.FINISHED_STOPPED,
    )
    if len(finished_requests) != len(request_ids):
        missing = set(request_ids) - {request.request_id for request in finished_requests}
        raise RuntimeError(f"Failed to finish ranking requests: {sorted(missing)}")

    outputs: dict[int, list[EngineCoreOutput]] = defaultdict(list)
    for request in finished_requests:
        req_id = request.request_id
        outputs[request.client_index].append(
            EngineCoreOutput(
                request_id=req_id,
                new_token_ids=[],
                new_prompt_logprobs_tensors=prompt_logprobs[req_id],
                finish_reason=FinishReason.STOP,
                events=request.take_events(),
                prefill_stats=prefill_stats.get(req_id),
            )
        )

    engine_core_outputs = {
        client_index: EngineCoreOutputs(outputs=client_outputs)
        for client_index, client_outputs in outputs.items()
    }
    finished_by_client = scheduler.finished_req_ids_dict
    if finished_by_client:
        for client_index, finished in finished_by_client.items():
            output = engine_core_outputs.get(client_index)
            if output is None:
                output = EngineCoreOutputs(outputs=[])
                engine_core_outputs[client_index] = output
            output.finished_requests = finished
        finished_by_client.clear()
    return engine_core_outputs
