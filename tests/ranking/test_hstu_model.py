# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disallow_untyped_decorators=False

"""Exercise the real lookup, packed dense stack and position-preserving score heads."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from vllm_gr.models.adapters.hstu import HSTUFeatures, HSTUInputAdapter
from vllm_gr.models.config.hstu import HSTUConfig
from vllm_gr.models.embedding.hstu import LocalHSTUEmbeddingProvider
from vllm_gr.models.model import hstu
from vllm_gr.ranking.contracts import RankingRequest
from vllm_gr.v1.attention.backends.hstu_metadata import (
    HSTUAttentionMetadata,
    build_hstu_attention_metadata,
)


def _requests() -> list[RankingRequest]:
    return [
        RankingRequest("A", HSTUFeatures(7, [(11, 1), (18, 2)]), [42, 17, 42]),
        RankingRequest("B", HSTUFeatures(9, [(21, 4)]), [8]),
    ]


@pytest.fixture
def loaded(
    tiny_hstu_config: HSTUConfig, hstu_checkpoint: dict[str, torch.Tensor]
) -> hstu.HSTUForCausalLM:
    model = hstu.HSTUForCausalLM(tiny_hstu_config)
    model.load_weights(hstu_checkpoint.items())
    return model.eval()


def _reference_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    metadata: HSTUAttentionMetadata,
    scale: float,
) -> torch.Tensor:
    """Small reference for packed offsets, causal masking and batch scaling."""
    assert all(t.is_contiguous() for t in (query, key, value))
    assert query.shape == key.shape == value.shape == (metadata.packed_tokens, 2, 64)
    pieces = []
    offsets = metadata.cu_seqlens_q.tolist()
    for row, count in enumerate(metadata.num_targets.tolist()):
        start, end = offsets[row : row + 2]
        q, k, v = [t[start:end].float() for t in (query, key, value)]
        positions = torch.arange(end - start, device=q.device)
        causal = positions[:, None] >= positions[None, :]
        causal[:, -count:] = False
        causal.fill_diagonal_(True)
        scores = torch.einsum("thd,shd->hts", q, k) * scale
        scores = torch.nn.functional.silu(scores) * causal[None] / metadata.scaling_seqlen
        pieces.append(torch.einsum("hts,shd->thd", scores, v))
    return torch.cat(pieces).to(query.dtype)


@pytest.mark.l2
@pytest.mark.cpu_test
def test_one_lookup_and_dense_pass_keep_raw_candidate_vectors(
    loaded: hstu.HSTUForCausalLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = HSTUInputAdapter(loaded.config).prepare(_requests()).inputs
    attention = Mock(side_effect=_reference_attention)
    monkeypatch.setattr(hstu, "_attention", attention)
    assert isinstance(loaded.provider, LocalHSTUEmbeddingProvider)
    lookup = Mock(wraps=loaded.provider.lookup)
    monkeypatch.setattr(loaded.provider, "lookup", lookup)
    dense = Mock(wraps=loaded.model.forward_ranking)
    monkeypatch.setattr(loaded.model, "forward_ranking", dense)
    captured: dict[str, torch.Tensor] = {}

    def record_head(module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        captured["items"] = args[1].clone()

    def record_users(module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        captured["users"] = args[0].clone()

    def record_positions(
        module: torch.nn.Module,
        args: tuple[torch.Tensor, ...],
        outputs: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        captured["timestamps"] = outputs[1].clone()

    def record_actions(module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        captured["actions"] = args[0].clone()

    pre = loaded.model._input_preprocessor
    loaded.model._prediction_head.register_forward_pre_hook(record_head)
    pre._batched_contextual_linear.register_forward_pre_hook(record_users)
    loaded.model._positional_encoder.register_forward_hook(record_positions)
    pre._action_embedding_mlp.register_forward_pre_hook(record_actions)
    result = loaded.forward_ranking(inputs)
    assert result.shape == (4, 1)
    assert torch.isfinite(result).all() and result[0] == result[2]
    lookup.assert_called_once_with(inputs)
    assert dense.call_count == attention.call_count == 1
    metadata = attention.call_args.args[3]
    assert metadata.cu_seqlens_q.tolist() == [0, 6, 9]
    assert metadata.num_targets.tolist() == [3, 1]
    assert metadata.scaling_seqlen == metadata.max_seq_len == 6
    ids = torch.tensor([42, 17, 42, 8])
    tables = loaded.provider.tables
    expected = torch.cat((tables["item"][ids], tables["category"][ids % 8]), dim=1)
    assert torch.equal(captured["items"], expected)
    assert torch.equal(captured["users"], tables["user"][[7, 9]])
    assert captured["timestamps"].tolist() == [0, 0, 2, 2, 2, 2, 0, 0, 0]
    actions = captured["actions"]
    encoder = pre._action_encoder
    assert torch.equal(actions[[2, 3, 4, 6]], encoder._target_action_embedding_table.expand(4, -1))
    assert torch.equal(actions[[0, 1, 5]], encoder(torch.tensor([1, 2, 4])))


@pytest.mark.l2
@pytest.mark.cpu_test
def test_zero_history_user_gate_and_reversed_batch(
    loaded: hstu.HSTUForCausalLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hstu, "_attention", _reference_attention)
    adapter = HSTUInputAdapter(loaded.config)
    users: list[torch.Tensor] = []

    def keep(module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        users.append(args[0].clone())

    loaded.model._input_preprocessor._batched_contextual_linear.register_forward_pre_hook(keep)
    requests = [RankingRequest("short", HSTUFeatures(9, []), [42]), _requests()[1]]
    normal = loaded.forward_ranking(adapter.prepare(requests).inputs)
    reverse = loaded.forward_ranking(adapter.prepare(requests[::-1]).inputs)
    assert users[0][0].count_nonzero() == 0
    assert isinstance(loaded.provider, LocalHSTUEmbeddingProvider)
    assert torch.equal(users[0][1], loaded.provider.tables["user"][9])
    torch.testing.assert_close(normal, reverse.flip(0))


@pytest.mark.l2
@pytest.mark.cpu_test
def test_lookup_error_aborts_before_dense(
    loaded: hstu.HSTUForCausalLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    dense = Mock()
    monkeypatch.setattr(loaded.model, "forward_ranking", dense)
    monkeypatch.setattr(loaded.provider, "lookup", Mock(side_effect=KeyError("missing ID")))
    with pytest.raises(KeyError, match="missing ID"):
        loaded.forward_ranking(HSTUInputAdapter(loaded.config).prepare(_requests()).inputs)
    dense.assert_not_called()


@pytest.mark.l2
@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "changes",
    [
        None,
        {"candidate_num": None},
        {"candidate_num": (0, 1)},
        {"folded_lengths": ()},
        {"feature_offsets": (0, 4, 7)},
        {"backbone_offsets": None},
        {"candidate_offsets": (0, 1, 4)},
        {"feature_candidate_indices": (1, 3, 4, 6)},
        {"backbone_candidate_indices": (3, 4, 5, 7)},
    ],
)
def test_missing_or_inconsistent_metadata_cannot_enter_lookup(
    loaded: hstu.HSTUForCausalLM, monkeypatch: pytest.MonkeyPatch, changes: dict[str, object] | None
) -> None:
    inputs = HSTUInputAdapter(loaded.config).prepare(_requests()).inputs
    lookup = Mock()
    monkeypatch.setattr(loaded.provider, "lookup", lookup)
    with pytest.raises(ValueError, match="HSTU"):
        invalid = replace(inputs, **changes) if changes else None
        loaded.forward_ranking(invalid)
    lookup.assert_not_called()


@pytest.mark.l1
@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("lengths", "targets", "scaling"),
    [
        ([9], [1], 10),
        ([9], [7], 10),
        ([9, 9], [1, 7], 16),
        ([9, 9], [7, 1], 16),
    ],
)
def test_scaling_tracks_batch_composition(
    lengths: list[int], targets: list[int], scaling: int
) -> None:
    metadata = build_hstu_attention_metadata(
        lengths, targets, context_len=1, device=torch.device("cpu")
    )
    assert metadata.max_seq_len == 10
    assert metadata.scaling_seqlen == scaling


@pytest.mark.l2
@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("dtype", "logits"),
    [(torch.bfloat16, (7.0, 8.0)), (torch.float16, (9.0, 10.0))],
)
def test_multitask_sigmoid_preserves_high_logit_order(
    dtype: torch.dtype, logits: tuple[float, float]
) -> None:
    module = hstu._MultitaskModule(hidden_size=16).to(dtype=dtype)
    combined = torch.zeros(1, 16, dtype=dtype)
    final = module._prediction_module[-1]
    assert isinstance(final, torch.nn.Linear) and final.bias is not None
    outputs: list[torch.Tensor] = []
    with torch.no_grad():
        final.weight.zero_()
        for logit in logits:
            final.bias.fill_(logit)
            outputs.append(module(combined))

    scores = torch.cat(outputs).squeeze(1)
    assert scores.dtype == torch.float32
    assert torch.isfinite(scores).all()
    assert scores[1] > scores[0]
    expected = torch.sigmoid(torch.tensor(logits, dtype=torch.float32))
    torch.testing.assert_close(scores, expected, rtol=0, atol=1e-6)


@pytest.mark.l2
@pytest.mark.gpu_test
def test_single_layer_cuda_hstu_matches_synthetic_reference(
    tiny_hstu_config: HSTUConfig,
    hstu_checkpoint: dict[str, torch.Tensor],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("hstu", reason="requires the HSTU CUDA extension")
    from vllm_gr.v1.attention.backends.cuda.hstu_attn import validate_hstu_device

    device = torch.device("cuda", torch.accelerator.current_device_index())
    dtype = torch.float16
    validate_hstu_device(device, dtype, tiny_hstu_config.head_dim)
    model = hstu.HSTUForCausalLM(tiny_hstu_config).to(device=device, dtype=dtype)
    model.load_weights(hstu_checkpoint.items())
    inputs = HSTUInputAdapter(tiny_hstu_config).prepare(_requests()).inputs
    actual = model.forward_ranking(inputs)
    with monkeypatch.context() as patch:
        patch.setattr(hstu, "_attention", _reference_attention)
        expected = model.forward_ranking(inputs)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.002)
