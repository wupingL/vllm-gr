# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disallow_untyped_decorators=False

"""HSTU geometry, table versions and legacy configuration round trips."""

from typing import Any

import pytest

from vllm_gr.models.config.hstu import HSTUConfig, HSTUEmbeddingConfig, RankingConfig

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
def test_embedding_dimensions_are_positive_integers(bad: Any) -> None:
    with pytest.raises(ValueError, match="vocab_size"):
        HSTUEmbeddingConfig("item", bad, 16)
    with pytest.raises(ValueError, match="dim"):
        HSTUEmbeddingConfig("user", 16, bad)
    with pytest.raises(ValueError, match="input_item_vocab_size"):
        HSTUConfig(input_item_vocab_size=bad)


def _tables(config: RankingConfig) -> list[HSTUEmbeddingConfig]:
    assert config.embedding_configs is not None
    tables: list[HSTUEmbeddingConfig] = []
    for table in config.embedding_configs:
        assert isinstance(table, HSTUEmbeddingConfig)
        tables.append(table)
    return tables


def test_required_embedding_tables() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        HSTUEmbeddingConfig("", 1, 2)
    item = HSTUEmbeddingConfig("item", 1, 2)
    with pytest.raises(ValueError, match="unique"):
        RankingConfig(embedding_configs=[item, item])
    for missing in ("item", "user", "category"):
        tables = [table for table in _tables(RankingConfig()) if table.table_name != missing]
        with pytest.raises(ValueError, match=missing):
            HSTUConfig(task_config={"embedding_configs": tables})


@pytest.mark.parametrize("bad", [True, -1, "20", 1.5])
def test_user_embedding_threshold_is_non_negative_integer(bad: Any) -> None:
    with pytest.raises(ValueError, match="user_embedding_min_length"):
        RankingConfig(user_embedding_min_length=bad)


@pytest.mark.parametrize("bad", [0, 2, True, "1", 1.0])
def test_contextual_seq_len_must_be_one(bad: Any) -> None:
    with pytest.raises(ValueError, match="contextual_seq_len"):
        HSTUConfig(contextual_seq_len=bad)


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
    assert [t.table_name for t in _tables(cfg.task_config)] == [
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
    assert [t.table_name for t in _tables(restored.task_config)] == [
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


@pytest.mark.parametrize("weights", [[], [True], [0], [1, 1], [1, 3], [-1], [2**63]])
def test_action_weights_are_distinct_bits(weights: list[int]) -> None:
    with pytest.raises(ValueError, match="action_weights"):
        HSTUConfig(action_weights=weights)


@pytest.mark.parametrize("value", [True, -1, 0, float("inf"), float("nan")])
def test_invalid_layernorm_epsilon(value: float) -> None:
    with pytest.raises(ValueError, match="layernorm_epsilon"):
        HSTUConfig(layernorm_epsilon=value)


def test_table_versions_round_trip_and_must_match() -> None:
    tables = [
        {"table_name": name, "dim": 2, "vocab_size": 4, "version": "2026-12-31"}
        for name in ("item", "user", "category")
    ]
    cfg = HSTUConfig(
        embedding_version="2026-12-31",
        synthetic_tables=["user"],
        task_config={"embedding_configs": tables},
    )
    restored = HSTUConfig.from_dict(cfg.to_dict())
    assert restored.embedding_version == "2026-12-31"
    assert restored.synthetic_tables == ["user"]
    assert restored.task_config == cfg.task_config
    for bad in ("other", None, " "):
        tables[0]["version"] = bad
        with pytest.raises(ValueError, match="version"):
            HSTUConfig(embedding_version="2026-12-31", task_config={"embedding_configs": tables})


@pytest.mark.parametrize("bad", [["unknown"], ["user", "user"], "item", False])
def test_synthetic_table_manifest_validates_names(bad: Any) -> None:
    with pytest.raises(ValueError, match="synthetic_tables"):
        HSTUConfig(synthetic_tables=bad)
