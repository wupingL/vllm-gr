# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disallow_untyped_decorators=False

"""Host-side contracts for the standalone HSTU input adapter."""

from collections import UserList
from collections.abc import Sequence
from typing import Any

import pytest
import torch

from vllm_gr.models.adapters.hstu import HSTUFeatures, HSTUInputAdapter, HSTUModelInputs
from vllm_gr.models.config.hstu import HSTUConfig
from vllm_gr.models.embedding.hstu import LocalHSTUEmbeddingProvider
from vllm_gr.ranking.contracts import (
    RankingBudget,
    RankingBudgetError,
    RankingRequest,
    RankingValidationError,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _config(*, user_dim: int = 4, **overrides: Any) -> HSTUConfig:
    kwargs: dict[str, Any] = {
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "head_dim": 4,
        "num_position_buckets": 32,
        "num_time_buckets": 8,
        "contextual_seq_len": 1,
        "preprocessor_hidden_dim": 8,
        "action_embedding_dim": 2,
        "action_weights": [1, 2, 4],
        "max_position_embeddings": 64,
        "task_config": {
            "user_embedding_min_length": 2,
            "embedding_configs": [
                {"table_name": "item", "vocab_size": 64, "dim": 4},
                {"table_name": "user", "vocab_size": 16, "dim": user_dim},
                {"table_name": "category", "vocab_size": 8, "dim": 4},
            ],
        },
    }
    kwargs.update(overrides)
    return HSTUConfig(**kwargs)


def _request(request_id: str, features: object, candidates: Sequence[int]) -> RankingRequest:
    return RankingRequest(request_id=request_id, features=features, candidate_ids=candidates)


def test_prepare_builds_host_layout_and_preserves_request_and_candidate_order() -> None:
    config = _config()
    adapter = HSTUInputAdapter(config)
    history: Any = [[11, 1], [18, 2]]
    a = HSTUFeatures(uid=7, history=history)
    history[0][1] = 3
    b = HSTUFeatures(uid=9, history=((21, 4),))
    requests = [
        _request("A", a, [42, 17, 42]),
        _request("B", b, [8]),
    ]
    prepared = adapter.prepare(requests)
    assert isinstance(prepared.inputs, HSTUModelInputs)
    inputs = prepared.inputs
    inputs.validate_metadata()
    assert inputs.user_ids == (7, 9)
    assert inputs.item_ids == (11, 18, 42, 17, 42, 21, 8)
    assert inputs.actions == (1, 2, 0, 0, 0, 4, 0)
    assert inputs.folded_lengths == (5, 2)
    assert inputs.candidate_num == (3, 1)
    assert inputs.feature_offsets == (0, 5, 7)
    assert inputs.feature_candidate_indices == (2, 3, 4, 6)
    assert inputs.backbone_offsets == (0, 6, 9)
    assert inputs.backbone_candidate_indices == (3, 4, 5, 8)
    assert inputs.candidate_offsets == (0, 3, 4)
    assert prepared.resources.batch_size == 2
    assert prepared.resources.total_candidates == 4
    assert prepared.resources.total_tokens == 9
    assert prepared.resources.max_request_tokens == 6
    assert prepared.resources.padded_tokens == 12
    assert prepared.resources.feature_bytes == 2 * (7 * (4 + 4) + 2 * 4)
    assert prepared.resources.workspace_bytes > prepared.resources.feature_bytes


def test_workspace_budget_includes_masked_user_embeddings() -> None:
    user_dim = 8192
    adapter = HSTUInputAdapter(_config(user_dim=user_dim))
    requests = [
        _request("A", HSTUFeatures(uid=7, history=()), [42]),
        _request("B", HSTUFeatures(uid=9, history=()), [17]),
    ]
    resources = adapter.prepare(requests).resources
    workspace = resources.workspace_bytes
    assert workspace >= 2 * len(requests) * user_dim
    with pytest.raises(RankingBudgetError, match="workspace_bytes"):
        RankingBudget(max_workspace_bytes=workspace - 1).check(resources)
    RankingBudget(max_workspace_bytes=workspace).check(resources)


def test_user_list_history_is_snapshotted_at_construction() -> None:
    adapter = HSTUInputAdapter(_config())
    events = ((11, 1), (18, 2))
    history = UserList(events)
    features = HSTUFeatures(uid=7, history=history)
    history.clear()

    assert features.history == events
    actual = adapter.prepare([_request("A", features, [42])])
    expected = adapter.prepare([_request("A", HSTUFeatures(uid=7, history=events), [42])])
    assert actual.inputs == expected.inputs
    assert actual.resources == expected.resources


def _invalid_features(uid: Any, history: Any) -> HSTUFeatures:
    """Supply malformed values through the same boundary used by decoded JSON."""
    return HSTUFeatures(uid=uid, history=history)


@pytest.mark.parametrize(
    ("features", "candidates", "match"),
    [
        (_invalid_features(uid=1.5, history=()), (1,), "uid must be a single integer"),
        (_invalid_features(uid=-1, history=()), (1,), "outside the user table"),
        (_invalid_features(uid=1, history=((1, True),)), (1,), "action must be an integer"),
        (_invalid_features(uid=1, history=((1, -1),)), (1,), "unsupported bits"),
        (_invalid_features(uid=True, history=()), (1,), "uid must be a single integer"),
        (_invalid_features(uid=[7], history=()), (1,), "uid must be a single integer"),
        (_invalid_features(uid=16, history=()), (1,), "outside the user table"),
        (_invalid_features(uid=7, history=((64, 0),)), (1,), "outside the item table"),
        (_invalid_features(uid=7, history=((1, 8),)), (1,), "action mask"),
        (_invalid_features(uid=7, history=UserList([(1, 8)])), (1,), "action mask"),
        (_invalid_features(uid=7, history=((1, 0, 0),)), (1,), "pair"),
        (_invalid_features(uid=7, history=((1.0, 0),)), (1,), "item id must be an integer"),
        (_invalid_features(uid=7, history=()), (1.0,), "candidate\\[0\\]"),
        (_invalid_features(uid=7, history=()), (64,), "candidate 64 is outside"),
        (_invalid_features(uid=7, history=()), (), "at least one candidate"),
        (object(), (1,), "require HSTUFeatures"),
    ],
)
def test_rejects_invalid_hstu_inputs(
    features: object, candidates: Sequence[Any], match: str
) -> None:
    adapter = HSTUInputAdapter(_config())
    with pytest.raises(RankingValidationError, match=match):
        adapter.validate(_request("A", features, candidates))


def test_folded_history_candidate_length_must_fit_position_capacity() -> None:
    adapter = HSTUInputAdapter(_config(max_position_embeddings=4))
    at_limit = _request("A", HSTUFeatures(uid=7, history=((1, 0), (2, 1))), [3, 4])
    adapter.validate(at_limit)  # H + C == 4
    too_long = _request("A", HSTUFeatures(uid=7, history=((1, 0), (2, 1))), [3, 4, 5])
    with pytest.raises(
        RankingValidationError, match="folded length 5 exceeds max_position_embeddings=4"
    ):
        adapter.validate(too_long)


def test_position_capacity_falls_back_to_num_position_buckets() -> None:
    adapter = HSTUInputAdapter(_config(max_position_embeddings=None, num_position_buckets=3))
    allowed = _request("A", HSTUFeatures(uid=7, history=((1, 0),)), [3, 4])
    adapter.validate(allowed)  # H + C == 3
    too_long = _request("A", HSTUFeatures(uid=7, history=((1, 0),)), [3, 4, 5])
    with pytest.raises(
        RankingValidationError, match="folded length 4 exceeds num_position_buckets=3"
    ):
        adapter.validate(too_long)


def test_action_mask_allows_only_configured_bits() -> None:
    adapter = HSTUInputAdapter(_config(action_weights=[1, 4]))
    adapter.validate(_request("A", HSTUFeatures(uid=7, history=((1, 4),)), [3]))
    adapter.validate(_request("A", HSTUFeatures(uid=7, history=((1, 5),)), [3]))
    with pytest.raises(RankingValidationError, match="unsupported bits"):
        adapter.validate(_request("A", HSTUFeatures(uid=7, history=((1, 2),)), [3]))


def test_embedding_provider_skips_action_tokens_and_keeps_item_order() -> None:
    config = _config()
    adapter = HSTUInputAdapter(config)
    request = _request("A", HSTUFeatures(uid=7, history=((11, 1), (18, 3))), [42, 17, 42])
    prepared = adapter.prepare([request])
    items = torch.arange(64 * 4, dtype=torch.float32).reshape(64, 4)
    users = torch.arange(16 * 4, dtype=torch.float32).reshape(16, 4) + 1000
    categories = torch.arange(8 * 4, dtype=torch.float32).reshape(8, 4) + 2000
    provider = LocalHSTUEmbeddingProvider(
        config, item_weight=items, user_weight=users, category_weight=categories
    )
    looked = provider.lookup(prepared.inputs)
    expected = torch.tensor([11, 18, 42, 17, 42])
    assert looked.item_embeddings.shape == (5, 4)  # H + C, action slots skipped
    assert torch.equal(looked.item_embeddings, items[expected])
    assert torch.equal(looked.category_embeddings, categories[expected % 8])
    assert torch.equal(looked.user_embeddings, users[torch.tensor([7])])


def test_mixed_batches_require_opt_in_even_when_lengths_match() -> None:
    a = _request("A", HSTUFeatures(7, [(11, 1)]), [42])
    b = _request("B", HSTUFeatures(7, []), [42, 42])
    adapter = HSTUInputAdapter(_config(), allow_mixed_batches=False)
    with pytest.raises(RankingValidationError, match="row 1 .*B.*mixed HSTU"):
        adapter.prepare([a, b])
    assert adapter.prepare([b]).inputs.actions == (0, 0)


@pytest.mark.parametrize(
    ("user", "match"),
    [
        (None, "missing"),
        (torch.zeros(16, 5), "shape"),
        (torch.zeros(16, 4, dtype=torch.long), "floating"),
        (torch.zeros(16, 4, dtype=torch.float16), "dtype"),
        (torch.empty(16, 4, device="meta"), "device"),
    ],
)
def test_provider_rejects_mismatched_table(user: torch.Tensor | None, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        LocalHSTUEmbeddingProvider(
            _config(),
            item_weight=torch.zeros(64, 4),
            user_weight=user,
            category_weight=torch.zeros(8, 4),
        )
