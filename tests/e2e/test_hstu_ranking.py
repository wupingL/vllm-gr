# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Run a converted HSTU model in an isolated offline V2 process."""

import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.l3, pytest.mark.model_test, pytest.mark.timeout(600)]


@pytest.mark.parametrize(
    ("device", "flags"),
    [
        pytest.param("gpu", [], marks=pytest.mark.gpu_test, id="cuda-sync"),
        pytest.param("gpu", ["--async"], marks=pytest.mark.gpu_test, id="cuda-async"),
        pytest.param("npu", [], marks=pytest.mark.npu_test, id="ascend-sync"),
    ],
)
def test_offline_ranking(tmp_path, device, flags):
    if device == "gpu" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if device == "npu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("requires Ascend")
        from vllm_ascend.utils import get_ascend_device_type

        kind = get_ascend_device_type()
        if "a5" not in str(getattr(kind, "name", kind)).lower():
            pytest.skip("requires Ascend A5")
    model = os.getenv("HSTU_MODEL_PATH")
    if not model:
        pytest.skip("set HSTU_MODEL_PATH to a converted HSTU directory")
    path = Path(model).resolve()
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    assert cfg["model_type"] == "hstu" and not cfg.get("use_random_model")
    assert (path / "model.safetensors").is_file()
    item_vocab = next(
        t["vocab_size"]
        for t in cfg["task_config"]["embedding_configs"]
        if t["table_name"] == "item"
    )
    dataset = tmp_path / "seq.csv"
    with dataset.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(
            [["user_id", "video_id", "action_weights"], [9, "[1,2,7,8]", "[1,3]"]]
        )
    report = tmp_path / "result.json"
    cmd = [
        sys.executable,
        "-m",
        "examples.offline_inference.ranking.offline_ranking",
        "--model-path",
        str(path),
        "--device",
        device,
        "--dataset",
        str(dataset),
        "--history-length",
        "2",
        "--candidate-length",
        "2",
        "--batch-size",
        "2",
        "--top-k",
        "2",
        "--runs",
        "2",
        "--warmup-runs",
        "1",
        "--output-json",
        str(report),
        *flags,
    ]
    proc = subprocess.run(
        cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=550, check=False
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["prompt_tokens"] == 6 and data["device"] == device
    assert [row["returned_candidates"] for row in data["run_details"]] == [4, 4]
    results = [
        json.loads(line)
        for line in proc.stdout.splitlines()
        if line.startswith("{") and '"top_candidates"' in line
    ]
    assert len(results) == 2 and len({row["request_id"] for row in results}) == 2
    for row in results:
        candidates = row["top_candidates"]
        assert sorted(c["item_id"] for c in candidates) == sorted([7 % item_vocab, 8 % item_vocab])
        scores = [c["score"] for c in candidates]
        assert scores == sorted(scores, reverse=True)
        assert all(math.isfinite(s) and 0 <= s <= 1 for s in scores)
