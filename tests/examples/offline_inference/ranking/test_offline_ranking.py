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
    assert example.engine_kwargs(args, 2048)["enforce_eager"] is expected_eager
    report = example.benchmark_report(
        args,
        prompt_tokens=2,
        user_ids=[1],
        requests_per_run=1,
        max_model_len=8,
        latencies_ms=[1.0],
        returned_candidates=[1],
    )
    assert report["enable_graph"] is expected_graph
    assert "enforce_eager" not in report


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
