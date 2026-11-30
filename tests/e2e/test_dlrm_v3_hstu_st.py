# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""CUDA smoke and dense-checkpoint parity for MLCommons DLRM-v3."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.gpu_test
@pytest.mark.model_test
@pytest.mark.l3
@pytest.mark.parametrize("real_weights", [False, True], ids=["dummy", "dense-checkpoint"])
def test_dlrm_v3_native_pooling(real_weights):
    from vllm.platforms import current_platform

    if current_platform.device_type != "cuda":
        pytest.skip("requires CUDA")
    root = Path(__file__).resolve().parents[2]
    example = root / "examples/offline_inference/dlrm_v3_hstu"
    model = os.getenv("VLLM_GR_TEST_DLRM_V3_MODEL") if real_weights else example / "dummy_model"
    if not model:
        pytest.skip("set VLLM_GR_TEST_DLRM_V3_MODEL to the converted dense checkpoint")
    result = subprocess.run(
        [
            sys.executable,
            str(example / "rank_candidates.py"),
            "--model",
            str(model),
            *(["--check-reference"] if real_weights else ["--load-format", "dummy"]),
        ],
        cwd=root,
        env={**os.environ, "VLLM_USE_V2_MODEL_RUNNER": "0"},
        capture_output=True,
        text=True,
        timeout=360,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    batches = json.loads(
        next(line for line in result.stdout.splitlines() if line.startswith("[[{"))
    )
    assert [[row["item_id"] for row in batch] for batch in batches] == [[7, 7, 8], [9, 1]]
    for batch in batches:
        assert [row["candidate_index"] for row in batch] == list(range(len(batch)))
        assert all(math.isfinite(row["score"]) and 0 <= row["score"] <= 1 for row in batch)
