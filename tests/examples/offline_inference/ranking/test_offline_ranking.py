# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Host checks for the offline HSTU input and output protocol."""

import csv
import json
import os
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from examples.offline_inference.ranking import offline_ranking as example

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _args(monkeypatch, *options):
    monkeypatch.setattr(
        sys, "argv", ["ranking", "--model-path", "model", "--dataset", "x.csv", *options]
    )
    return example.parse_args()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("history-length", "0"),
        ("candidate-length", "0"),
        ("top-k", "0"),
        ("batch-size", "0"),
        ("runs", "0"),
        ("max-model-len", "0"),
        ("warmup-runs", "-1"),
        ("gpu-memory-utilization", "0"),
        ("gpu-memory-utilization", "1.5"),
    ],
)
def test_bad_cli(monkeypatch, name, value):
    with pytest.raises(SystemExit) as exc:
        _args(monkeypatch, "--" + name, value)
    assert exc.value.code == 2


@pytest.mark.parametrize(("device", "block"), [("gpu", 32), ("npu", 128)])
def test_engine_args(monkeypatch, device, block):
    args = _args(monkeypatch, "--device", device, "--batch-size", "3", "--repeat", "2")
    for key in ("VLLM_GR_TARGET_DEVICE", "CUDA_DEVICE_ORDER", "USE_TF"):
        monkeypatch.setenv(key, "original")
    example.configure_runtime(args)
    assert os.environ["VLLM_GR_TARGET_DEVICE"] == ("cuda" if device == "gpu" else "npu")
    assert os.environ["USE_TF"] == "0" and os.environ["CUDA_DEVICE_ORDER"] == "original"
    kwargs = example.engine_kwargs(args, 4096)
    assert args.runs == 2 and kwargs["block_size"] == block
    assert kwargs["max_num_batched_tokens"] == 3896 * 3
    assert kwargs["max_num_seqs"] == 3 and kwargs["skip_tokenizer_init"]
    assert kwargs["enforce_eager"] and not kwargs["async_scheduling"]
    assert not kwargs["enable_chunked_prefill"] and not kwargs["enable_prefix_caching"]
    # A shared device is the reason the flag exists, so it has to reach the
    # engine instead of staying in the argument namespace.
    assert kwargs["gpu_memory_utilization"] == 0.9
    shared = example.engine_kwargs(_args(monkeypatch, "--gpu-memory-utilization", "0.6"), 4096)
    assert shared["gpu_memory_utilization"] == 0.6


@pytest.mark.parametrize("flag", ["--async", "--enable-graph"])
def test_device_options(monkeypatch, flag):
    with pytest.raises(ValueError, match="Ascend"):
        example.engine_kwargs(_args(monkeypatch, "--device", "npu", flag), 4096)
    kwargs = example.engine_kwargs(_args(monkeypatch, flag), 4096)
    if flag == "--async":
        assert kwargs["async_scheduling"]
    else:
        assert not kwargs["enforce_eager"]
        assert kwargs["compilation_config"] == {"cudagraph_mode": "FULL_DECODE_ONLY"}


def test_config_precedence(tmp_path):
    path = tmp_path / "config.json"
    data = {
        "task_config": {"embedding_configs": [{"table_name": "item", "vocab_size": 10}]},
        "max_model_len": 11,
        "max_seq_len": 22,
        "max_position_embeddings": 33,
        "vocab_size": 18,
        "action_weights": [1, 2],
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    assert example._config_path(tmp_path) == example._config_path(path) == path
    assert example._item_vocab_size(path) == 10
    assert example._action_vocab_size(path, 10) == 8 and example._model_max_len(path) == 11
    del data["vocab_size"], data["max_model_len"]
    path.write_text(json.dumps(data), encoding="utf-8")
    assert example._action_vocab_size(path, 10) == 4 and example._model_max_len(path) == 22
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="positive item"):
        example._item_vocab_size(path)
    assert example._model_max_len(path) is None
    assert example._action_vocab_size(path, 10) == 32


@pytest.mark.parametrize(
    ("items", "actions", "tokens"),
    [
        ([1, 2, 7, 8], [1, 35, 5, 5, 9], [1, 11, 2, 13, 7, 8]),
        ([1, 2], [], [1, 10, 2, 10, 1, 2]),
        ([1, 2, 7, 8], [1], [1, 11, 2, 10, 7, 8]),
    ],
)
def test_csv_encoding(tmp_path, items, actions, tokens):
    path = tmp_path / "seq.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(
            [["user_id", "video_id", "action_weights"], [9, json.dumps(items), json.dumps(actions)]]
        )
    result = example.load_example_request(
        path, history_length=2, candidate_length=2, item_vocab_size=10
    )
    assert result == (tokens, {"uid": [9], "candidate_num": [2]})


@pytest.mark.parametrize("item_id", [-1, 10, 4097])
def test_csv_item_id_outside_table(tmp_path, item_id):
    path = tmp_path / "seq.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(
            [
                ["user_id", "video_id", "action_weights"],
                [9, json.dumps([1, item_id]), "[]"],
            ]
        )
    with pytest.raises(ValueError, match="--item-vocab-size"):
        example.load_example_request(path, history_length=1, candidate_length=1, item_vocab_size=10)


def test_build_inputs_keeps_selected_uid(monkeypatch):
    """Replicated batch requests score the selected user, not uid + index."""

    class SamplingParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    def tokens_prompt(**kwargs):
        return kwargs

    vllm = ModuleType("vllm")
    vllm.SamplingParams = SamplingParams
    inputs = ModuleType("vllm.inputs")
    inputs.TokensPrompt = tokens_prompt
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.inputs", inputs)

    gr_params = {"uid": [7], "candidate_num": [2]}
    prompts, sampling_params = example.build_inputs([1, 10, 2, 11, 3, 4], gr_params, batch_size=2)
    assert len(prompts) == len(sampling_params) == 2
    for prompt, params in zip(prompts, sampling_params, strict=True):
        assert prompt["additional_information"]["uid"] == [7]
        assert params.kwargs["extra_args"]["gr_params"]["uid"] == [7]
    assert gr_params["uid"] == [7]


@pytest.mark.parametrize(
    ("data", "match"),
    [
        ("user_id\n1\n", "required columns"),
        ("user_id,video_id\n9,[]\n", "no usable"),
        ("user_id,video_id\n1,3\n", "JSON list"),
        ("user_id,video_id\n1,[\n", "Expecting value"),
    ],
)
def test_bad_csv(tmp_path, data, match):
    path = tmp_path / "seq.csv"
    params = {"history_length": 1, "candidate_length": 1, "item_vocab_size": 8}
    with pytest.raises(IsADirectoryError):
        example.load_example_request(tmp_path, **params)
    with pytest.raises(FileNotFoundError):
        example.load_example_request(path, **params)
    path.write_text(data, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        example.load_example_request(path, **params)


def test_csv_uid_grouping_and_action_alignment(tmp_path):
    """A multi-row CSV picks one user and keeps every action on its own row.

    Item ids are below ``item_vocab_size`` (V=10) so the encoded action token is
    ``10 + action``: item 1 without an action is ``[1, 10]`` and item 2 with
    action 3 is ``[2, 13]``.
    """

    def encode(rows, uid=None):
        path = tmp_path / "seq.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["user_id", "video_id", "action_weights"])
            for row_uid, items, actions in rows:
                writer.writerow([row_uid, json.dumps(items), json.dumps(actions)])
        return example.load_example_request(
            path, history_length=2, candidate_length=2, item_vocab_size=10, uid=uid
        )

    # The first row has no actions: it pads zero for item 1 and must not pull
    # the second row's action back onto it.
    assert encode([(9, [1], []), (9, [2, 7, 8], [3])]) == (
        [1, 10, 2, 13, 7, 8],
        {"uid": [9], "candidate_num": [2]},
    )
    assert encode([(9, [1], [3]), (9, [2, 7, 8], [])]) == (
        [1, 13, 2, 10, 7, 8],
        {"uid": [9], "candidate_num": [2]},
    )
    # A row that over-supplies actions is still cropped to its own item count,
    # and a short row pads rather than borrowing the next row's actions.
    assert encode([(9, [1], [3, 4]), (9, [2], []), (9, [7, 8], [5])]) == (
        [1, 13, 2, 10, 7, 8],
        {"uid": [9], "candidate_num": [2]},
    )
    # Two users interleaved in one CSV: every row of the first user is kept and
    # the other user's items never reach the request or its UID.
    two_users = [(7, [1, 2], [1, 2]), (8, [3, 4], [3, 4]), (7, [5, 6], [3, 4])]
    assert encode(two_users) == (
        [1, 11, 2, 12, 5, 6],
        {"uid": [7], "candidate_num": [2]},
    )
    # The user can be chosen explicitly when the CSV holds several of them.
    assert encode([(7, [1, 2], [1, 2]), (8, [3, 4, 7, 8], [3])], uid=8) == (
        [3, 13, 4, 10, 7, 8],
        {"uid": [8], "candidate_num": [2]},
    )
    # A user that is not in the CSV is reported instead of silently reusing
    # another user's history.
    with pytest.raises(ValueError, match="no rows for user_id 11"):
        encode([(9, [1], [])], uid=11)


def test_score_formats_and_topk(capsys):
    out = SimpleNamespace(
        request_id="a",
        prompt_token_ids=[9, 10, 7, 8, 7],
        prompt_logprobs=[None, {1: SimpleNamespace(logprob=0.1)}, 0.25, 0.75, 0.75],
    )
    assert example._candidate_ranking_values(out, 3) == [0.25, 0.75, 0.75]
    out.prompt_logprobs = torch.tensor([[0.1], [0.25], [0.75], [0.75]])
    example.print_results([out], 3, 4)
    result = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert result["request_id"] == "a"
    assert result["top_candidates"] == [
        {"item_id": 8, "score": 0.75},
        {"item_id": 7, "score": 0.75},
        {"item_id": 7, "score": 0.25},
    ]
    for invalid in (None, [0.5]):
        out.prompt_logprobs = invalid
        with pytest.raises(RuntimeError, match="ranking values"):
            example.print_results([out], 3, 1)


def test_report_math(monkeypatch):
    args = _args(
        monkeypatch,
        "--runs",
        "2",
        "--batch-size",
        "2",
        "--warmup-runs",
        "1",
        "--candidate-length",
        "2",
        "--uid",
        "9",
    )
    report = example.benchmark_report(
        args,
        prompt_tokens=3698,
        max_model_len=4096,
        latencies_ms=[30.0, 10.0],
        returned_candidates=[4, 4],
    )
    assert report["batch_latency_ms"] == {
        "min": 10.0,
        "max": 30.0,
        "mean": 20.0,
        "p50": 20.0,
        "p95": 29.0,
    }
    assert report["user_id"] == 9, "the scored user is recorded with the report"
    assert report["gpu_memory_utilization"] == 0.9, "the memory budget is recorded too"
    assert report["total_timed_seconds"] == pytest.approx(0.04)
    assert report["requests_per_second"] == 100 and report["candidates_per_second"] == 200
    assert [r["batch_latency_ms"] for r in report["run_details"]] == [30.0, 10.0]
