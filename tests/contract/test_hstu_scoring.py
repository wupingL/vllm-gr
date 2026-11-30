# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""HSTU request and V1 eager batch contracts."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm_gr.entrypoints.hstu import RankRequest, decode_result, encode_request
from vllm_gr.models.hstu import HSTU_METADATA_KEY, candidate_count, candidate_rows
from vllm_gr.v1.worker.runner_binding import (
    ScoringBatch,
    ScoringBinding,
    scheduled_scoring_tokens,
    scoring_batch,
)

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_candidate_positions_preserve_duplicate_ids():
    request = RankRequest("req", ((4, 2),), (7, 7, 8))
    tokens, metadata = encode_request(request, 10, 3)
    assert tokens == [4, 12, 7, 7, 8]
    assert candidate_count(metadata, len(tokens)) == 3
    assert [(x.candidate_index, x.item_id) for x in decode_result(request, [0.1, 0.2, 0.3])] == [
        (0, 7),
        (1, 7),
        (2, 8),
    ]


def test_forward_metadata_uses_runner_order_and_resets_after_error():
    two = RankRequest("two", ((4, 2),), (7, 8))
    one = RankRequest("one", ((3, 1),), (6,))
    ordered = [two, one]
    metadata = SimpleNamespace(
        prompt_lens=SimpleNamespace(tolist=lambda: [4, 3]),
        pooling_params=[
            SimpleNamespace(extra_kwargs=encode_request(item, 10, 3)[1]) for item in ordered
        ],
    )
    runner = SimpleNamespace(
        input_batch=SimpleNamespace(
            req_ids=["two", "one"],
            get_pooling_metadata=lambda: metadata,
        )
    )
    binding = ScoringBinding(candidate_rows, {})
    with binding.forward_scope(runner):
        assert scoring_batch.get() is None  # Native warmup.
    token = scheduled_scoring_tokens.set({"one": 3, "two": 4})
    try:
        with pytest.raises(RuntimeError, match="forward failed"), binding.forward_scope(runner):
            assert scoring_batch.get() == ScoringBatch(
                ("two", "one"),
                (0, 4, 7),
                (range(2, 4), range(2, 3)),
                tuple(params.extra_kwargs for params in metadata.pooling_params),
            )
            raise RuntimeError("forward failed")
        assert scoring_batch.get() is None
    finally:
        scheduled_scoring_tokens.reset(token)


@pytest.mark.parametrize(
    ("stage", "count", "length", "rows"),
    [
        (0, 0, 4, range(1)),
        (1, 3, 3, range(3)),
        (1, 1, 2, None),
        (0, 0, 2, None),
    ],
)
def test_pd_stage_contract(stage, count, length, rows):
    extra = {
        HSTU_METADATA_KEY: {
            "stage": stage,
            "cache_id": "a" * 32,
            "history_length": 4,
            "candidate_count": count,
        }
    }
    if rows is None:
        with pytest.raises(ValueError, match="HSTU"):
            candidate_rows(extra, length)
    else:
        assert candidate_rows(extra, length) == rows


@pytest.mark.parametrize("backend", ["cuda", "npu"])
def test_paged_attention_packs_a_partial_page(backend, monkeypatch):
    torch = pytest.importorskip("torch")
    from vllm_gr.v1.attention.backends import hstu_attn

    def kernel(**kwargs):
        return kwargs

    monkeypatch.setattr(hstu_attn, "_cuda_operator", lambda: kernel)
    monkeypatch.setattr(hstu_attn, "_load_npu_ops", lambda: SimpleNamespace(hstu_paged=kernel))
    loader = getattr(hstu_attn, f"load_{backend}_paged_attention")
    query = torch.ones((3, 1, 2))
    history = torch.ones((34, 1, 2))
    args = loader()(query, query, query, (history, history * 2), 32, 2)
    assert args["page_offsets"].tolist() == [0, 2]
    assert args["page_ids"].tolist() == [0, 1]
    if backend == "cuda":
        assert args["kv_cache"].shape == (2, 2, 32, 1, 2)
        assert args["cu_seqlens_k"].tolist() == [0, 37]
        assert args["last_page_lens"].tolist() == [2]
        torch.testing.assert_close(args["kv_cache"][1, 1, :2], history[-2:] * 2)
    else:
        assert args["k_cache"].shape == (2, 32, 1, 2)
        assert args["seq_offset_k"].tolist() == [0, 37]
        assert args["last_page_len"].tolist() == [2]
        torch.testing.assert_close(args["v_cache"][1, :2], history[-2:] * 2)


def test_split_connector_snapshot_is_immutable_and_checks_version(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")

    class NativeConnector:
        def __init__(self, *_):
            pass

    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.kv_transfer.kv_connector.v1.base",
        SimpleNamespace(
            KVConnectorBase_V1=NativeConnector,
            KVConnectorMetadata=object,
            SupportsHMA=type("SupportsHMA", (), {}),
        ),
    )
    path = Path(__file__).resolve().parents[2] / "vllm_gr/models/hstu/kv_connector.py"
    spec = importlib.util.spec_from_file_location("_test_hstu_kv", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def connector(version):
        return module.HSTUKVConnector(
            SimpleNamespace(
                kv_transfer_config=SimpleNamespace(
                    kv_connector_extra_config={
                        "cache_dir": str(tmp_path),
                        "cache_version": version,
                    },
                    is_kv_producer=True,
                    is_kv_consumer=True,
                )
            ),
            None,
            None,
        )

    writer, reader = connector("test-v1"), connector("test-v1")
    cache_id = "a" * 32
    key = torch.arange(68, dtype=torch.float32).reshape(34, 1, 2)
    with pytest.raises(FileNotFoundError, match="cache miss"):
        reader.load_history(cache_id, 34, 1)
    writer.publish_history(cache_id, 34, [(key, key + 1)])
    with pytest.raises(FileExistsError):
        writer.publish_history(cache_id, 34, [(key + 2, key + 3)])
    with pytest.raises(ValueError, match="mismatch"):
        connector("test-v2").load_history(cache_id, 34, 1)
    with pytest.raises(ValueError, match="mismatch"):
        reader.load_history(cache_id, 32, 1)
    ((loaded_key, loaded_value),) = reader.load_history(cache_id, 34, 1)
    torch.testing.assert_close(loaded_key, key)
    torch.testing.assert_close(loaded_value, key + 1)
    assert len(list(tmp_path.iterdir())) == 1
