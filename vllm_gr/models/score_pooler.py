# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Select candidate rows from a native token-aligned pooling output."""

from vllm.model_executor.layers.pooler.abstract import Pooler

from vllm_gr.models.registry import CandidateSelector, select_candidate_rows
from vllm_gr.v1.worker.runner_binding import scheduled_scoring_tokens


class TokenScorePooler(Pooler):
    def __init__(self, selector: CandidateSelector):
        super().__init__()
        self._selector = selector

    def get_supported_tasks(self):
        return {"token_classify"}

    def forward(self, hidden_states, pooling_metadata):
        if pooling_metadata.get_pooling_cursor().is_partial_prefill():
            raise ValueError("GR scoring requires complete prompts")
        lengths = pooling_metadata.prompt_lens.tolist()
        if sum(lengths) != hidden_states.shape[0]:
            raise ValueError("Pooling rows do not match the scheduled scoring requests")
        result = []
        for rows, length, params in zip(
            hidden_states.split(lengths), lengths, pooling_metadata.pooling_params, strict=True
        ):
            if not params.extra_kwargs and scheduled_scoring_tokens.get() is None:
                result.append(rows)  # Native profiling does not carry application metadata.
                continue
            indices = select_candidate_rows(self._selector, params.extra_kwargs, length)
            if isinstance(indices, range) and indices.step == 1:
                result.append(rows[indices.start : indices.stop])
            else:
                result.append(rows[list(indices)])
        return result
