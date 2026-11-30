# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Single-device HSTU smoke test with random or checkpoint weights."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.l3
@pytest.mark.model_test
@pytest.mark.parametrize(
    ("load_format", "runner", "pd_split"),
    [
        pytest.param("dummy", "pooling", False, id="random-pooling"),
        pytest.param("dummy", "auto", False, id="random-auto"),
        pytest.param("dummy", "pooling", True, id="random-pd-split"),
        pytest.param("auto", "pooling", False, id="checkpoint"),
        pytest.param("auto", "pooling", True, id="checkpoint-pd-split"),
    ],
)
@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cuda", marks=pytest.mark.gpu_test),
        pytest.param("npu", marks=pytest.mark.npu_test),
    ],
)
def test_hstu_native_pooling(device, load_format, runner, pd_split):
    from vllm.platforms import current_platform

    if current_platform.device_type != device:
        pytest.skip(f"requires the {device} vLLM platform")
    repo_root = Path(__file__).resolve().parents[2]
    example_dir = repo_root / "examples/offline_inference/hstu"
    if load_format == "dummy":
        model_path = example_dir / "dummy_model"
        item_vocab_size, action_vocab_size = "1024", "128"
    else:
        checkpoint = os.environ.get("VLLM_GR_TEST_HSTU_MODEL")
        if not checkpoint:
            pytest.skip("set VLLM_GR_TEST_HSTU_MODEL to a Dense HSTU checkpoint")
        model_path = Path(checkpoint).resolve(strict=True)
        item_vocab_size = os.environ.get("VLLM_GR_TEST_HSTU_ITEM_VOCAB", "100000")
        action_vocab_size = os.environ.get("VLLM_GR_TEST_HSTU_ACTION_VOCAB", "1024")

    result = subprocess.run(
        [
            sys.executable,
            str(example_dir / "rank_candidates.py"),
            "--model",
            str(model_path),
            "--load-format",
            load_format,
            "--runner",
            runner,
            "--item-vocab-size",
            item_vocab_size,
            "--action-vocab-size",
            action_vocab_size,
            *(["--pd-split"] if pd_split else []),
        ],
        cwd=repo_root,
        env={**os.environ, "VLLM_USE_V2_MODEL_RUNNER": "0"},
        capture_output=True,
        text=True,
        timeout=480 if pd_split else 240,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    rows = json.loads(next(line for line in result.stdout.splitlines() if line.startswith("[{")))
    assert [row["candidate_index"] for row in rows] == [0, 1, 2]
    assert [row["item_id"] for row in rows] == [3, 4, 3]
    assert all(math.isfinite(row["score"]) and 0 <= row["score"] <= 1 for row in rows)
