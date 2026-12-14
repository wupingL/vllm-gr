# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""HSTU config parsing and registry classification without device imports."""

from types import SimpleNamespace

import pytest

from vllm_gr.models.config.hstu import HSTUConfig, HSTUEmbeddingConfig, RankingConfig
from vllm_gr.models.registry import MODEL_REGISTRY, ranking_model_registration

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_config_round_trip() -> None:
    cfg = HSTUConfig(max_seq_len=120, input_item_vocab_size=100)
    assert cfg.max_position_embeddings == 120
    assert cfg.action_weights == [1, 2, 4, 8, 16]
    data = cfg.to_dict()
    assert data["model_type"] == "hstu"
    tables = data["task_config"]["embedding_configs"]
    assert [(t["table_name"], t["vocab_size"], t["dim"]) for t in tables] == [
        ("item", 4096, 512),
        ("user", 1024, 512),
        ("category", 128, 512),
    ]
    restored = HSTUConfig.from_dict(data)
    assert restored.task_config == cfg.task_config
    assert restored.input_item_vocab_size == 100
    assert HSTUConfig(max_seq_len=1, max_position_embeddings=32).max_position_embeddings == 32
    assert HSTUConfig().input_item_vocab_size == 4096


@pytest.mark.parametrize("bad", [True, 0, -2, "2", 1.5])
def test_embedding_dimensions_are_positive_integers(bad) -> None:
    with pytest.raises(ValueError, match="vocab_size"):
        HSTUEmbeddingConfig("item", bad, 16)
    with pytest.raises(ValueError, match="dim"):
        HSTUEmbeddingConfig("user", 16, bad)
    with pytest.raises(ValueError, match="input_item_vocab_size"):
        HSTUConfig(input_item_vocab_size=bad)


def test_required_embedding_tables() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        HSTUEmbeddingConfig("", 1, 2)
    item = HSTUEmbeddingConfig("item", 1, 2)
    with pytest.raises(ValueError, match="unique"):
        RankingConfig(embedding_configs=[item, item])
    for missing in ("item", "user", "category"):
        tables = [t for t in RankingConfig().embedding_configs if t.table_name != missing]
        with pytest.raises(ValueError, match=missing):
            HSTUConfig(task_config=RankingConfig(tables))


def test_embedding_mixed_declarations() -> None:
    """Dicts and dataclasses mix, an extra table survives, order is kept."""
    brand = HSTUEmbeddingConfig(table_name="brand", vocab_size=9, dim=2)
    cfg = HSTUConfig(
        task_config={
            "embedding_configs": [
                {"table_name": "user", "vocab_size": 4, "dim": 2},
                brand,
                {"table_name": "item", "vocab_size": 10, "dim": 2},
                {"table_name": "category", "vocab_size": 3, "dim": 2},
            ]
        }
    )
    assert [t.table_name for t in cfg.task_config.embedding_configs] == [
        "user",
        "brand",
        "item",
        "category",
    ]
    assert cfg.embedding_config("brand") == brand
    assert cfg.embedding_config("item").vocab_size == 10
    assert cfg.input_item_vocab_size == 10

    data = cfg.to_dict()
    assert data["task_config"]["embedding_configs"][1] == {
        "table_name": "brand",
        "vocab_size": 9,
        "dim": 2,
    }
    restored = HSTUConfig.from_dict(data)
    assert [t.table_name for t in restored.task_config.embedding_configs] == [
        "user",
        "brand",
        "item",
        "category",
    ]
    assert restored.embedding_config("brand") == brand

    with pytest.raises(ValueError, match="'device'"):
        cfg.embedding_config("device")
    # An extra table does not relax the duplicate-name rule.
    with pytest.raises(ValueError, match="unique"):
        HSTUConfig(
            task_config={
                "embedding_configs": [
                    {"table_name": "item", "vocab_size": 1, "dim": 2},
                    {"table_name": "user", "vocab_size": 1, "dim": 2},
                    {"table_name": "category", "vocab_size": 1, "dim": 2},
                    brand,
                    brand,
                ]
            }
        )


def test_registry_scope() -> None:
    cfg = SimpleNamespace(model_config=SimpleNamespace(hf_config=HSTUConfig()))
    entry = ranking_model_registration(cfg)
    assert entry is MODEL_REGISTRY["hstu"]
    assert entry.config_cls is HSTUConfig
    assert entry.max_ranking_uids == 1 and entry.publishes_ranking_attention_metadata
    assert entry.architectures["HSTUForCausalLM"] == "vllm_gr.models.model.hstu:HSTUForCausalLM"
    assert entry.attention_backends["cuda"].endswith(".CudaHSTUAttentionBackend")
    assert entry.attention_backends["ascend"].endswith(".AscendHSTUAttentionBackend")
    cfg.model_config.hf_config = SimpleNamespace(model_type="other")
    assert ranking_model_registration(cfg) is None
    assert ranking_model_registration(None) is None
