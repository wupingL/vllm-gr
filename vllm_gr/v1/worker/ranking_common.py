# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Helpers for the dense HSTU ranking path.

These read the rank parameters of a request and turn model output into
candidate scores. The ModelRunner V2 hook wiring lives in the cuda/v2 patch
module and the kernel sequence folding lives in the HSTU attention backend.
"""

from __future__ import annotations

import torch

from vllm.v1.outputs import LogprobsTensors, ModelRunnerOutput


def ranking_candidate_num(params):
    value = params.get("candidate_num")
    if isinstance(value, list):
        if len(value) != 1:
            raise ValueError("Ranking candidate_num must contain exactly one value")
        value = value[0]
    if type(value) is not int or value <= 0:
        raise ValueError("Ranking candidate_num must be a positive integer")
    return value


def ranking_uids(params):
    value = params.get("uid")
    if not isinstance(value, list) or not value:
        raise ValueError("Ranking uid must be a non-empty list")
    return tuple(value)


def build_candidate_ranking_output(
    params,
    prompt_token_ids,
    model_output,
    req_id,
    offset,
    num_scheduled_tokens,
    tokens_per_uid: int,
):
    """Slice one request's candidate scores out of the model output rows.

    Every uid contributes ``tokens_per_uid`` rows; the trailing
    ``candidate_num`` of them are the candidates being ranked.
    """
    candidate_num = ranking_candidate_num(params)
    uids = ranking_uids(params)
    if candidate_num * len(uids) > tokens_per_uid:
        raise ValueError(
            f"Ranking request {req_id!r} candidate_num={candidate_num} exceeds "
            f"tokens per uid={tokens_per_uid}"
        )

    if prompt_token_ids is None or len(prompt_token_ids) != num_scheduled_tokens:
        raise ValueError("Ranking mode requires the full tokenized prompt")

    candidate_ids = []
    ranking_chunks = []
    for uid_index in range(len(uids)):
        uid_end = (uid_index + 1) * tokens_per_uid
        candidate_start = uid_end - candidate_num
        candidate_ids.append(
            torch.as_tensor(
                prompt_token_ids[candidate_start:uid_end],
                dtype=torch.int32,
                device=model_output.device,
            ).unsqueeze(-1)
        )
        ranking_chunks.append(
            model_output[offset + candidate_start : offset + uid_end].reshape(
                candidate_num, -1
            )
        )

    ranking_values = torch.cat(ranking_chunks).to(torch.float32)
    return LogprobsTensors(
        logprob_token_ids=torch.cat(candidate_ids),
        logprobs=ranking_values,
        selected_token_ranks=torch.zeros(
            ranking_values.shape[0],
            dtype=torch.int32,
            device=ranking_values.device,
        ),
    )


def assemble_ranking_output(req_ids, prompt_logprobs, kv_connector_output):
    """Package per-request candidate scores into a ModelRunnerOutput.

    Under async scheduling the caller wraps the result for a non-blocking
    device-to-host copy; that decision stays with the runner.
    """
    output = ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=None,
        prompt_logprobs_dict=prompt_logprobs,
        kv_connector_output=kv_connector_output,
    )
    return output
