# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Local HSTU embedding-table provider for the standalone ranking path."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

from vllm_gr.models.adapters.hstu import HSTUModelInputs
from vllm_gr.models.config.hstu import HSTUConfig


@dataclass(frozen=True, slots=True)
class HSTULookupResult:
    """Item and category tensors have shape [sum(H + C), table_dim].

    Each row contributes its history items followed by its candidates in
    input order, without action tokens. Users have shape [batch, user_dim].
    """

    item_embeddings: torch.Tensor
    category_embeddings: torch.Tensor
    user_embeddings: torch.Tensor


class EmbeddingProvider(Protocol):
    """Resolve HSTU item and user features against local tables."""

    def lookup(self, inputs: HSTUModelInputs) -> HSTULookupResult: ...


class LocalHSTUEmbeddingProvider:
    """Thin lookup view over the three tables owned by the model."""

    def __init__(
        self,
        config: HSTUConfig,
        *,
        item_weight: torch.Tensor | None = None,
        user_weight: torch.Tensor | None = None,
        category_weight: torch.Tensor | None = None,
    ) -> None:
        self.config = config
        supplied = {"item": item_weight, "user": user_weight, "category": category_weight}
        self.tables: dict[str, torch.Tensor] = {}
        for name, weight in supplied.items():
            table = config.embedding_config(name)
            if table.version != config.embedding_version:
                raise ValueError(f"HSTU {name} table version does not match embedding_version")
            if weight is None:
                raise ValueError(f"missing local HSTU {name} embedding table")
            if tuple(weight.shape) != (table.vocab_size, table.dim):
                raise ValueError(
                    f"HSTU {name} table shape {tuple(weight.shape)} does not match "
                    f"({table.vocab_size}, {table.dim})"
                )
            if not weight.is_floating_point():
                raise ValueError(f"HSTU {name} table must be floating point")
            if item_weight is not None and (
                weight.dtype != item_weight.dtype or weight.device != item_weight.device
            ):
                raise ValueError(f"HSTU {name} table dtype and device must match the item table")
            self.tables[name] = weight

    def lookup(self, inputs: HSTUModelInputs) -> HSTULookupResult:
        # Reject missing IDs on the host, before GPU indexing can poison the
        # device context. Only categories have a modulo mapping.
        for name, ids in (("item", inputs.item_ids), ("user", inputs.user_ids)):
            size = self.tables[name].shape[0]
            if any(type(k) is not int or not 0 <= k < size for k in ids):
                raise ValueError(f"HSTU {name} ID outside the local table [0, {size})")
        device = self.tables["item"].device
        item_ids = torch.tensor(inputs.item_ids, device=device, dtype=torch.long)
        user_ids = torch.tensor(inputs.user_ids, device=device, dtype=torch.long)
        category_ids = item_ids.remainder(self.tables["category"].shape[0])
        return HSTULookupResult(
            item_embeddings=torch.nn.functional.embedding(item_ids, self.tables["item"]),
            category_embeddings=torch.nn.functional.embedding(
                category_ids, self.tables["category"]
            ),
            user_embeddings=torch.nn.functional.embedding(user_ids, self.tables["user"]),
        )
