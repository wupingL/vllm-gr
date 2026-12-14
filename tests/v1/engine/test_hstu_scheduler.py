# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Terminate ranking requests without a decode or sampled-token reservation."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from vllm_gr.v1.core.sched.ranking_scheduler import update_ranking_from_output

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _request(key, client):
    return NS(
        request_id=key,
        client_index=client,
        num_in_flight_tokens=3,
        num_output_placeholders=1,
        spec_token_ids=[2],
        take_events=Mock(return_value=[]),
        take_prefill_stats=Mock(return_value=None),
    )


def test_terminal_output():
    pytest.importorskip("vllm")
    from vllm.v1.engine import FinishReason
    from vllm.v1.request import RequestStatus

    reqs = {"a": _request("a", 0), "b": _request("b", 1)}
    scheduler = NS(
        requests=reqs,
        finish_requests=Mock(return_value=list(reqs.values())),
        finished_req_ids_dict={1: {"b"}, 2: {"old"}},
    )
    scores = {"b": object(), "a": object()}
    result = update_ranking_from_output(
        scheduler, NS(num_scheduled_tokens={"a": 6, "b": 2}), NS(prompt_logprobs_dict=scores)
    )
    scheduler.finish_requests.assert_called_once_with(["a", "b"], RequestStatus.FINISHED_STOPPED)
    assert not scheduler.finished_req_ids_dict and set(result) == {0, 1, 2}
    for req, left in zip(reqs.values(), [0, 1], strict=True):
        assert (
            req.num_in_flight_tokens == left
            and req.num_output_placeholders == 0
            and req.spec_token_ids == []
        )
        req.take_prefill_stats.assert_called_once()
        req.take_events.assert_called_once()
        (item,) = result[req.client_index].outputs
        assert (
            item.request_id == req.request_id
            and item.new_prompt_logprobs_tensors is scores[req.request_id]
        )
        assert item.new_token_ids == [] and item.finish_reason == FinishReason.STOP
    assert result[1].finished_requests == {"b"}
    assert result[2].outputs == [] and result[2].finished_requests == {"old"}


@pytest.mark.parametrize(
    ("key", "error", "message"),
    [
        ("absent", ValueError, "any candidate"),
        ("unknown", ValueError, "unknown request"),
        ("a", RuntimeError, "Failed to finish"),
    ],
)
def test_bad_scheduler_result(key, error, message):
    pytest.importorskip("vllm")
    scheduler = NS(requests={"a": _request("a", 0)}, finish_requests=Mock(return_value=[]))
    with pytest.raises(error, match=message):
        update_ranking_from_output(
            scheduler,
            NS(num_scheduled_tokens={"a": 1, "unknown": 1}),
            NS(prompt_logprobs_dict={key: object()}),
        )
