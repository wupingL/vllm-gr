# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Run a converted HSTU model in an isolated offline V2 process."""

import csv
import hashlib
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

# BF16 ranking scores are compared per candidate position, not just as a Top-K
# ordering: |actual - reference| <= atol + rtol * |reference|.
_PARITY_ATOL = _PARITY_RTOL = 0.02
_TIE = 1e-6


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
    assert data["user_id"] == 9, "the report names the user that was scored"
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


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _available(device: str) -> None:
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


def _ranking_run(tmp_path: Path, device: str, model: Path, item_vocab: int) -> dict:
    """Score sample A twice on this device and return the unsorted candidates."""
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
        str(model),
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
        "1",
        "--output-json",
        str(report),
    ]
    proc = subprocess.run(
        cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=550, check=False
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["device"] == device
    assert [row["returned_candidates"] for row in data["run_details"]] == [4]
    outputs = [
        json.loads(line)
        for line in proc.stdout.splitlines()
        if line.startswith("{") and '"top_candidates"' in line
    ]
    assert len(outputs) == 2
    assert sorted(c["item_id"] for c in outputs[0]["top_candidates"]) == sorted(
        [7 % item_vocab, 8 % item_vocab]
    )
    return {
        "device": device,
        "dtype": "bfloat16",
        "model_sha256": _digest(model / "model.safetensors"),
        "config_sha256": _digest(model / "config.json"),
        "user_id": data["user_id"],
        "history_length": data["history_length"],
        "candidate_length": data["candidate_length"],
        "batch_size": data["batch_size"],
        "prompt_tokens": data["prompt_tokens"],
        "requests": [
            {
                "request_id": row["request_id"],
                "candidates": [
                    {"item_id": c["item_id"], "score": c["score"]} for c in row["top_candidates"]
                ],
            }
            for row in outputs
        ],
    }


def _compare(actual: dict, reference: dict) -> list[dict]:
    """Compare every candidate position and return the largest deviations."""
    for field in ("model_sha256", "config_sha256", "dtype"):
        assert actual[field] == reference[field], f"{field} differs from the baseline"
    for field in ("user_id", "history_length", "candidate_length", "batch_size", "prompt_tokens"):
        assert actual[field] == reference[field], f"{field} differs from the baseline"
    actual_requests = {row["request_id"]: row for row in actual["requests"]}
    reference_requests = {row["request_id"]: row for row in reference["requests"]}
    assert set(actual_requests) == set(reference_requests)

    deviations = []
    for request_id, expected_row in reference_requests.items():
        expected = {c["item_id"]: c["score"] for c in expected_row["candidates"]}
        measured = {c["item_id"]: c["score"] for c in actual_requests[request_id]["candidates"]}
        # IDs and counts are exact; only the scores carry a tolerance.
        assert len(measured) == len(expected) == actual["candidate_length"]
        assert sorted(measured) == sorted(expected), f"request {request_id} candidates changed"
        for item_id, score in measured.items():
            assert math.isfinite(score) and 0.0 <= score <= 1.0
            deviation = abs(score - expected[item_id])
            assert deviation <= _PARITY_ATOL + _PARITY_RTOL * abs(expected[item_id]), (
                f"request {request_id} candidate {item_id}: {score} vs {expected[item_id]}"
            )
            deviations.append(
                {
                    "request_id": request_id,
                    "item_id": item_id,
                    "score": score,
                    "baseline": expected[item_id],
                    "deviation": deviation,
                    "tie": deviation <= _TIE,
                }
            )
    return sorted(deviations, key=lambda row: row["deviation"], reverse=True)


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("gpu", marks=pytest.mark.gpu_test, id="cuda"),
        pytest.param("npu", marks=pytest.mark.npu_test, id="ascend"),
    ],
)
def test_ranking_score_parity(tmp_path, device):
    """Align every candidate score with a run of the same weights elsewhere.

    ``HSTU_PARITY_BASELINE`` names the JSON artifact recorded on the other
    platform; the run on this device must reproduce each request's candidate
    IDs exactly and each candidate's score within the BF16 contract.  Record a
    baseline with ``HSTU_PARITY_RECORD`` instead of comparing, for example a
    CUDA run with ``HSTU_PARITY_RECORD=parity_cuda.json`` and an Ascend run
    with ``HSTU_PARITY_BASELINE=parity_cuda.json``.

    The example replicates one sample across the batch, so this covers request
    attribution, candidate identity and cross-end numerics; heterogeneous
    request lengths are covered by the ranking worker and scheduler tests.
    """
    baseline_path = os.getenv("HSTU_PARITY_BASELINE")
    record_path = os.getenv("HSTU_PARITY_RECORD")
    if not baseline_path and not record_path:
        pytest.skip(
            "set HSTU_PARITY_BASELINE to compare, or HSTU_PARITY_RECORD to record a baseline"
        )
    _available(device)
    model = os.getenv("HSTU_MODEL_PATH")
    if not model:
        pytest.skip("set HSTU_MODEL_PATH to a converted HSTU directory")
    path = Path(model).resolve()
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    item_vocab = next(
        table["vocab_size"]
        for table in config["task_config"]["embedding_configs"]
        if table["table_name"] == "item"
    )

    artifact = _ranking_run(tmp_path, device, path, item_vocab)
    if record_path:
        Path(record_path).resolve().write_text(
            json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return
    reference = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    deviations = _compare(artifact, reference)
    print(
        json.dumps(
            {
                "device": device,
                "baseline_device": reference["device"],
                "candidates": len(deviations),
                "ties": sum(row["tie"] for row in deviations),
                "max_deviation": deviations[0]["deviation"],
                "worst": deviations[0],
            },
            sort_keys=True,
        )
    )
