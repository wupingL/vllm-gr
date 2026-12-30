# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""HSTU input validation and explicit ranking-batch preparation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from vllm_gr.models.config.hstu import HSTUConfig
from vllm_gr.ranking.contracts import (
    RankingPrepared,
    RankingRequest,
    RankingResources,
    RankingValidationError,
)


@dataclass(frozen=True, slots=True)
class HSTUFeatures:
    """Structured HSTU request features: one UID and item/action history."""

    uid: int
    history: Sequence[tuple[int, int]]

    def __post_init__(self) -> None:
        if isinstance(self.history, Sequence) and not isinstance(
            self.history, (str, bytes, bytearray)
        ):
            events = tuple(tuple(e) if isinstance(e, list) else e for e in self.history)
            object.__setattr__(self, "history", events)


@dataclass(frozen=True, slots=True)
class HSTUModelInputs:
    """One immutable host snapshot. All three layouts are in request order."""

    item_ids: tuple[int, ...]
    actions: tuple[int, ...]
    user_ids: tuple[int, ...]
    folded_lengths: tuple[int, ...]
    candidate_num: tuple[int, ...]
    feature_offsets: tuple[int, ...]
    backbone_offsets: tuple[int, ...]
    candidate_offsets: tuple[int, ...]
    feature_candidate_indices: tuple[int, ...]
    backbone_candidate_indices: tuple[int, ...]

    def validate_metadata(self) -> None:
        """Reject absent or inconsistent metadata before any device work."""
        if not self.user_ids or not self.item_ids or not self.actions:
            raise ValueError("missing HSTU feature metadata")
        rows = len(self.user_ids)
        offsets = (self.feature_offsets, self.backbone_offsets, self.candidate_offsets)
        if (
            not self.folded_lengths
            or len(self.folded_lengths) != rows
            or not self.candidate_num
            or len(self.candidate_num) != rows
            or any(not seq or len(seq) != rows + 1 or seq[0] != 0 for seq in offsets)
            or any(type(value) is not int for seq in offsets for value in seq)
            or self.feature_offsets[-1] != len(self.item_ids)
            or len(self.actions) != len(self.item_ids)
            or not self.feature_candidate_indices
            or not self.backbone_candidate_indices
            or len(self.feature_candidate_indices) != self.candidate_offsets[-1]
            or len(self.backbone_candidate_indices) != self.candidate_offsets[-1]
        ):
            raise ValueError("missing or inconsistent HSTU batch metadata")
        for row, (length, count) in enumerate(
            zip(self.folded_lengths, self.candidate_num, strict=True)
        ):
            start, end = self.candidate_offsets[row : row + 2]
            if (
                type(count) is not int
                or type(length) is not int
                or not 0 < count <= length
                or end - start != count
                or self.feature_offsets[row + 1] - self.feature_offsets[row] != length
                or self.backbone_offsets[row + 1] - self.backbone_offsets[row] != length + 1
            ):
                raise ValueError(f"inconsistent HSTU lengths at row {row}")
            for indices, stop in (
                (self.feature_candidate_indices, self.feature_offsets[row + 1]),
                (self.backbone_candidate_indices, self.backbone_offsets[row + 1]),
            ):
                if any(
                    type(indices[i]) is not int or indices[i] != stop - end + i
                    for i in range(start, end)
                ):
                    raise ValueError(f"inconsistent HSTU candidate positions at row {row}")


class HSTUInputAdapter:
    """Validate structured features and freeze one packed layout for the model."""

    def __init__(self, config: HSTUConfig, *, allow_mixed_batches: bool = True) -> None:
        self.config = config
        self.allow_mixed_batches = allow_mixed_batches

    def validate(self, request: RankingRequest) -> None:
        """Reject malformed HSTU requests before the pipeline submits anything."""
        features = request.features
        if not isinstance(features, HSTUFeatures):
            raise RankingValidationError("HSTU requests require HSTUFeatures")
        item_vocab = self.config.embedding_config("item").vocab_size
        user_vocab = self.config.embedding_config("user").vocab_size
        uid = features.uid
        if type(uid) is not int:
            raise RankingValidationError("HSTU uid must be a single integer")
        if not 0 <= uid < user_vocab:
            raise RankingValidationError(
                f"HSTU uid {uid} is outside the user table [0, {user_vocab})"
            )
        history = features.history
        if not isinstance(history, tuple):
            raise RankingValidationError("HSTU history must be a sequence of (item, action) pairs")
        allowed_bits = 0
        for weight in self.config.action_weights:
            allowed_bits |= weight
        for index, event in enumerate(history):
            if not isinstance(event, (tuple, list)) or len(event) != 2:
                raise RankingValidationError(
                    f"HSTU history[{index}] must be an (item_id, action_mask) pair"
                )
            item_id, action_mask = event
            if type(item_id) is not int:
                raise RankingValidationError(f"HSTU history[{index}] item id must be an integer")
            if not 0 <= item_id < item_vocab:
                raise RankingValidationError(
                    f"HSTU history item {item_id} is outside the item table [0, {item_vocab})"
                )
            if type(action_mask) is not int:
                raise RankingValidationError(
                    f"HSTU history[{index}] action must be an integer bit mask"
                )
            if action_mask < 0 or action_mask & ~allowed_bits:
                raise RankingValidationError(
                    f"HSTU history[{index}] action mask {action_mask} contains unsupported bits"
                )
        candidates = request.candidate_ids
        if not candidates:
            raise RankingValidationError("HSTU ranking requires at least one candidate")
        for index, candidate in enumerate(candidates):
            if type(candidate) is not int:
                raise RankingValidationError(f"HSTU candidate[{index}] must be an integer item id")
            if not 0 <= candidate < item_vocab:
                raise RankingValidationError(
                    f"HSTU candidate {candidate} is outside the item table [0, {item_vocab})"
                )
        # The preprocessor folds each pair into one slot. The positional
        # encoder allocates its context slots separately.
        folded_length = len(history) + len(candidates)
        limit_name = "max_position_embeddings"
        if getattr(self.config, limit_name, None) is None:
            limit_name = "num_position_buckets"
        max_positions = getattr(self.config, limit_name)
        if folded_length > max_positions:
            raise RankingValidationError(
                f"HSTU folded length {folded_length} exceeds {limit_name}={max_positions}"
            )

    def _resources(self, inputs: HSTUModelInputs) -> RankingResources:
        """Budget packed vectors and temporary storage for FP16/BF16 inference.

        Account for both lookup branches, action expansion, MLP intermediates,
        residuals, packed UVQK, contiguous Q/K/V, attention and the 3-way
        projection. Layer scratch is reused. These are planning estimates,
        excluding device-specific kernel workspaces and allocator overhead.
        """
        cfg = self.config
        batch = len(inputs.user_ids)
        tokens = inputs.backbone_offsets[-1]
        candidates = inputs.candidate_offsets[-1]
        pair_width = cfg.embedding_config("item").dim + cfg.embedding_config("category").dim
        user_elements = batch * cfg.embedding_config("user").dim
        vectors = len(inputs.item_ids) * pair_width + user_elements
        actions = len(cfg.action_weights) * cfg.action_embedding_dim
        projection = cfg.head_dim * cfg.num_attention_heads
        encoding = 2 * actions + 4 * cfg.preprocessor_hidden_dim + 6 * cfg.hidden_size
        backbone = 4 * cfg.hidden_size + 14 * projection
        prediction = 2 * pair_width + 4 * cfg.hidden_size + 4 * 512
        # masked_fill creates a second user tensor alongside the lookup vectors.
        scratch = user_elements + tokens * (encoding + backbone) + candidates * prediction
        # Allow 16 int64 vectors for packed indices, IDs and time buckets.
        return RankingResources(
            batch_size=batch,
            total_candidates=candidates,
            total_tokens=tokens,
            max_request_tokens=max(inputs.folded_lengths) + 1,
            feature_bytes=2 * vectors,
            workspace_bytes=2 * scratch + 16 * 8 * tokens,
        )

    def prepare(self, requests: Sequence[RankingRequest]) -> RankingPrepared:
        """Preserve raw action masks and never materialize generation tokens."""
        if not requests:
            raise RankingValidationError("HSTU preparation requires at least one request")
        item_ids: list[int] = []
        actions: list[int] = []
        users: list[int] = []
        lengths: list[int] = []
        counts: list[int] = []
        feature_offsets = [0]
        backbone_offsets = [0]
        candidate_offsets = [0]
        feature_indices: list[int] = []
        backbone_indices: list[int] = []
        for row, request in enumerate(requests):
            try:
                self.validate(request)
            except RankingValidationError as exc:
                raise RankingValidationError(f"row {row} ({request.request_id!r}): {exc}") from exc
            features = request.features
            count = len(request.candidate_ids)
            length = len(features.history) + count
            if not self.allow_mixed_batches and row and (length, count) != (lengths[0], counts[0]):
                raise RankingValidationError(
                    f"row {row} ({request.request_id!r}): mixed HSTU batch shapes require "
                    "explicit opt-in because attention scaling depends on batch composition"
                )
            users.append(features.uid)
            lengths.append(length)
            counts.append(count)
            for item, mask in features.history:
                item_ids.append(item)
                actions.append(mask)
            item_ids.extend(request.candidate_ids)
            actions.extend([0] * count)
            feature_offsets.append(len(item_ids))
            backbone_offsets.append(backbone_offsets[-1] + length + 1)
            candidate_offsets.append(candidate_offsets[-1] + count)
            # Both native raw offsets and packed CUDA offsets use int32.
            if max(backbone_offsets[-1], 2 * len(item_ids) - candidate_offsets[-1]) >= 2**31:
                raise RankingValidationError(f"row {row} exceeds HSTU int32 offset limit")
            feature_indices.extend(range(feature_offsets[-1] - count, feature_offsets[-1]))
            backbone_indices.extend(range(backbone_offsets[-1] - count, backbone_offsets[-1]))

        inputs = HSTUModelInputs(
            item_ids=tuple(item_ids),
            actions=tuple(actions),
            user_ids=tuple(users),
            folded_lengths=tuple(lengths),
            candidate_num=tuple(counts),
            feature_offsets=tuple(feature_offsets),
            backbone_offsets=tuple(backbone_offsets),
            candidate_offsets=tuple(candidate_offsets),
            feature_candidate_indices=tuple(feature_indices),
            backbone_candidate_indices=tuple(backbone_indices),
        )
        return RankingPrepared(inputs=inputs, resources=self._resources(inputs))
