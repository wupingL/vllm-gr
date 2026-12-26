# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Device-free coverage for the HSTU offline ranking example CLI."""

import argparse
import sys
from pathlib import Path

import pytest

from examples.offline_inference.ranking import offline_ranking as example

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _parse_args(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *options: str
) -> argparse.Namespace:
    monkeypatch.setattr(
        sys,
        "argv",
        ["offline_ranking.py", "--model-path", str(tmp_path), *options],
    )
    return example.parse_args()


@pytest.mark.parametrize(
    ("options", "expected_graph"),
    [
        ((), False),
        (("--enable-graph",), True),
    ],
)
def test_enable_graph_option_is_plumbed_to_engine_and_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    options: tuple[str, ...],
    expected_graph: bool,
) -> None:
    args = _parse_args(monkeypatch, tmp_path, *options)
    assert args.enable_graph is expected_graph
    expected_eager = not expected_graph
    kwargs = example.engine_kwargs(args, 8192)
    assert kwargs["enforce_eager"] is expected_eager
    assert kwargs["max_num_seqs"] == 1
    if expected_graph:
        assert kwargs["compilation_config"] == {
            "cudagraph_mode": "FULL",
            "prefill_cudagraph_capture_token_sizes": [3896],
        }
        assert kwargs["additional_config"] == {
            "hstu_ranking_graph": {"candidate_capacity": 200},
        }
    else:
        assert "compilation_config" not in kwargs
        assert "additional_config" not in kwargs
    report = example.benchmark_report(
        args,
        prompt_tokens=2,
        user_ids=[1],
        requests_per_run=1,
        max_model_len=8,
        latencies_ms=[1.0],
        returned_candidates=[1],
        ranking_graph_runtime={"full_replays": 1} if expected_graph else None,
    )
    assert report["enable_graph"] is expected_graph
    assert report["capture_token_sizes"] == ([3896] if expected_graph else [])
    assert report.get("ranking_graph_runtime") == ({"full_replays": 1} if expected_graph else None)
    assert "enforce_eager" not in report


def test_graph_runtime_delta_reports_only_timed_steps() -> None:
    before = {
        "captured_token_sizes": [3896],
        "slot_hits": 12,
        "slot_misses": 0,
        "full_replays": 12,
        "unrefreshed_full_replays": 0,
        "full_replay_tokens": {"3896": 12},
    }
    after = {
        "captured_token_sizes": [3896],
        "slot_hits": 22,
        "slot_misses": 1,
        "full_replays": 27,
        "unrefreshed_full_replays": 2,
        "full_replay_tokens": {"3896": 25, "544": 2},
    }
    delta = example._graph_stats_delta(before, after)
    assert delta is not None
    assert delta["slot_hits"] == 10
    assert delta["slot_misses"] == 1
    assert delta["full_replays"] == 15
    assert delta["unrefreshed_full_replays"] == 2
    assert delta["full_replay_tokens"] == {"3896": 13, "544": 2}


@pytest.mark.parametrize(
    "options",
    [
        ("--enable-graph", "--batch-size", "2"),
        ("--enable-graph", "--device", "npu"),
    ],
)
def test_enable_graph_rejects_unsupported_singleton_cuda_configuration(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    options: tuple[str, ...],
) -> None:
    with pytest.raises(SystemExit) as exc:
        _parse_args(monkeypatch, tmp_path, *options)
    assert exc.value.code == 2
    assert "--enable-graph requires --device gpu and --batch-size 1" in capsys.readouterr().err
