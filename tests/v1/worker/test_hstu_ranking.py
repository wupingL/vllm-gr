# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""V2 ranking input, result slicing and hook contracts."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture
def ranking():
    pytest.importorskip("vllm")
    from vllm_gr.v1.worker import ranking_v2

    return ranking_v2


def _runner():
    model = NS(hf_config=NS(model_type="hstu"))
    return NS(
        vllm_config=NS(model_config=model, scheduler_config=NS(async_scheduling=False)),
        device="cpu",
    )


def _step():
    def req(key, uid, count):
        params = {"uid": [uid], "candidate_num": count}
        return NS(req_id=key, sampling_params=NS(extra_args={"gr_params": params}))

    return NS(
        scheduled_new_reqs=[req("b", 12, 1), req("a", 9, [2])],
        total_num_scheduled_tokens=9,
        finished_req_ids=set(),
    )


def _batch():
    return NS(
        num_reqs=2,
        req_ids=["a", "b", "pad"],
        query_start_loc=torch.tensor([0, 6, 9, 9]),
        input_ids=torch.tensor([1, 11, 2, 13, 7, 8, 3, 10, 4, 99]),
    )


@pytest.mark.parametrize("bad", [None, True, "1", 1.5, 0, -1, [], [1, 2], [False]])
def test_invalid_count(ranking, bad):
    with pytest.raises(ValueError, match="candidate_num"):
        ranking.ranking_common.ranking_candidate_num({"candidate_num": bad})


@pytest.mark.parametrize("bad", [None, 1, [], (1,), [9, 12]])
def test_invalid_uid(ranking, bad):
    runner, step = _runner(), _step()
    step.scheduled_new_reqs[0].sampling_params.extra_args["gr_params"]["uid"] = bad
    ranking.record_ranking_requests_v2(runner, step)
    with pytest.raises(ValueError, match="uid|UID"):
        ranking.collect_ranking_params_v2(runner, _batch(), "cpu")


def test_record_publish_and_retire(ranking):
    runner, step, batch = _runner(), _step(), _batch()
    ranking.record_ranking_requests_v2(runner, step)
    with pytest.raises(RuntimeError, match="no ranking metadata builder"):
        ranking.prepare_ranking_batch_v2(runner, batch, "cpu")
    builders = [Mock(), Mock()]
    runner.attn_groups = [
        [NS(metadata_builders=[builders[0], object()])],
        [NS(metadata_builders=[builders[1]])],
    ]
    ranking.prepare_ranking_batch_v2(runner, batch, "cpu")
    for builder in builders:
        count, uids = builder.set_ranking_params.call_args.args[0]
        assert count.dtype == torch.int32 and count.tolist() == [2, 1] and uids == (9, 12)
    step.scheduled_new_reqs[0].sampling_params.extra_args = {}
    ranking.record_ranking_requests_v2(runner, step)
    with pytest.raises(ValueError, match="cannot mix"):
        ranking.collect_ranking_params_v2(runner, batch, "cpu")
    ranking.forget_ranking_requests_v2(runner, ["a", "absent"])
    ranking.prepare_ranking_batch_v2(runner, batch, "cpu")
    for builder in builders:
        builder.set_ranking_params.assert_called_with(None)


@pytest.mark.parametrize("mode", ["sync", "async", "unsupported"])
def test_slice_and_clear(ranking, mode):
    runner, step, batch = _runner(), _step(), _batch()
    ranking.record_ranking_requests_v2(runner, step)
    runner.vllm_config.scheduler_config.async_scheduling = mode != "sync"
    setattr(runner, ranking._V2_RANKING_SCHEDULER_OUTPUT_ATTR, step)
    runner.execute_model_state = NS(
        input_batch=batch, hidden_states=torch.arange(10, dtype=torch.float16)[:, None]
    )
    factory = Mock(side_effect=lambda owner, output, values: output)
    if mode == "unsupported":
        with pytest.raises(RuntimeError, match="does not support async"):
            ranking.maybe_return_ranking_output_v2(runner)
        return
    out = ranking.maybe_return_ranking_output_v2(runner, async_output_factory=factory)
    assert factory.call_count == int(mode == "async")
    assert out.req_ids == ["a", "b"] and out.sampled_token_ids is None
    assert out.kv_connector_output is None and set(out.prompt_logprobs_dict) == {"a", "b"}
    for key, items, scores in [("a", [7, 8], [4.0, 5.0]), ("b", [4], [8.0])]:
        values = out.prompt_logprobs_dict[key]
        assert values.logprob_token_ids.dtype == torch.int32
        assert values.logprob_token_ids.tolist() == [[i] for i in items]
        assert values.logprobs.dtype == torch.float32 and values.logprobs.tolist() == [
            [s] for s in scores
        ]
        assert values.selected_token_ranks.tolist() == [0] * len(items)
    assert runner.execute_model_state is None
    assert getattr(runner, ranking._V2_RANKING_SCHEDULER_OUTPUT_ATTR) is None
    assert ranking.maybe_return_ranking_output_v2(runner) is None


def test_incomplete_output(ranking):
    runner, step = _runner(), _step()
    runner.execute_model_state = NS(input_batch=_batch(), hidden_states=None)
    with pytest.raises(RuntimeError, match="scheduler output"):
        ranking.maybe_return_ranking_output_v2(runner)
    setattr(runner, ranking._V2_RANKING_SCHEDULER_OUTPUT_ATTR, step)
    with pytest.raises(TypeError, match="tensor"):
        ranking.maybe_return_ranking_output_v2(runner)
    runner.execute_model_state.hidden_states = torch.zeros(9, 1)
    assert ranking.maybe_return_ranking_output_v2(runner) is None
    ranking.record_ranking_requests_v2(runner, step)
    ranking.forget_ranking_requests_v2(runner, ["a"])
    with pytest.raises(ValueError, match="cannot mix"):
        ranking.maybe_return_ranking_output_v2(runner)
    for count, ids, match in [
        (3, [4, 5], "exceeds"),
        (1, [4], "full tokenized"),
        (1, None, "full tokenized"),
    ]:
        with pytest.raises(ValueError, match=match):
            ranking.ranking_common.build_candidate_ranking_output(
                {"uid": [1], "candidate_num": count}, ids, torch.zeros(2, 1), "x", 0, 2, 2
            )


@pytest.mark.parametrize("backend", ["cuda", "ascend"])
def test_native_wrappers(ranking, backend):
    runner, step = _runner(), _step()
    if backend == "cuda":
        from vllm_gr.v1.worker.cuda.v2 import ranking as hooks

        factories = [
            hooks.make_patched_execute_model,
            hooks.make_patched_prepare_inputs,
            hooks.make_patched_sample_tokens,
            hooks.make_patched_add_requests,
        ]
    else:
        from vllm_gr.v1.worker.npu.v2 import ranking as hooks

        factories = [
            hooks.make_patched_execute_model_ranking_npu,
            hooks.make_patched_prepare_inputs_ranking_npu,
            hooks.make_patched_sample_tokens_ranking_npu,
            hooks.make_patched_dummy_sampler_run_ranking_npu,
        ]
    original = Mock(return_value=_batch())

    def native(owner, arg):
        return original(owner, arg)

    execute, prepare, sample, extra = wrapped = [f(native) for f in factories]
    for f, method in zip(factories, wrapped, strict=True):
        assert f(method) is method
        assert method(NS(), step) is original.return_value
    assert original.call_count == 4
    execute(runner, step)
    if backend == "cuda":
        extra(runner, step)
    else:
        assert extra(runner, step) is None
    builder = Mock()
    runner.attn_groups = [[NS(metadata_builders=[builder])]]
    batch = prepare(runner, None)
    assert builder.set_ranking_params.call_args.args[0][1] == (9, 12)
    runner.execute_model_state = NS(input_batch=batch, hidden_states=torch.zeros(9, 1))
    before = original.call_count
    assert sample(runner, None).req_ids == ["a", "b"]
    assert original.call_count == before
    execute(runner, NS(scheduled_new_reqs=[], finished_req_ids={"a", "b"}))
    assert ranking.collect_ranking_params_v2(runner, batch, "cpu") is None
