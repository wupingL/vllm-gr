# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""CUDA eager adapter for MLCommons DLRM-v3 with generated sparse rows."""

import numpy as np
import torch
from torch import nn

from vllm_gr.models.dlrm_v3_hstu import (
    CANDIDATE_KEYS,
    HISTORY_KEYS,
    METADATA_KEY,
    TABLES,
    candidate_rows,
    sparse_row_bytes,
    validate_columns,
)
from vllm_gr.models.score_pooler import TokenScorePooler
from vllm_gr.v1.worker.runner_binding import scheduled_scoring_tokens, scoring_batch


class RandomSparseLookup(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.seed = config.sparse_seed
        self.width = config.embedding_dim
        self.scale = config.sparse_scale

    def forward(self, features):
        from torchrec.sparse.jagged_tensor import JaggedTensor

        columns = features.to_dict()
        result = {}
        for table, rows, names in TABLES:
            values = [columns[name].values() for name in names]
            indices = torch.cat(values).clamp(0, rows - 1)
            unique, inverse = torch.unique(indices, return_inverse=True)
            raw = b"".join(
                sparse_row_bytes(self.seed, table, row, self.width) for row in unique.tolist()
            )
            matrix = np.frombuffer(raw, dtype="<u2").astype(np.float32)
            matrix = (matrix * (2.0 / 65535) - 1.0) * self.scale
            embeddings = torch.from_numpy(matrix.reshape(len(unique), self.width)).to(torch.float16)
            for name, embedding in zip(
                names, embeddings[inverse].split([len(value) for value in values]), strict=True
            ):
                result[name] = JaggedTensor(values=embedding, lengths=columns[name].lengths())
        return result


def build_reference_model(config):
    try:
        import fbgemm_gpu  # noqa: F401
        from generative_recommenders.modules.dlrm_hstu import DlrmHSTU, DlrmHSTUConfig
        from generative_recommenders.modules.multitask_module import MultitaskTaskType, TaskConfig
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "DLRM-v3 requires the pinned MLCommons code, TorchRec and FBGEMM"
        ) from exc

    reference_config = DlrmHSTUConfig(
        max_seq_len=config.max_position_embeddings,
        max_num_candidates=config.max_candidates,
        max_num_candidates_inference=config.max_candidates,
        hstu_num_heads=config.num_attention_heads,
        hstu_attn_linear_dim=config.value_head_dim,
        hstu_attn_qk_dim=config.head_dim,
        hstu_attn_num_layers=config.num_hidden_layers,
        hstu_embedding_table_dim=config.embedding_dim,
        hstu_preprocessor_hidden_dim=config.preprocessor_dim,
        hstu_transducer_embedding_dim=config.hidden_size,
        hstu_linear_dropout_rate=0.1,
        contextual_feature_to_max_length={"user_id": 1},
        contextual_feature_to_min_uih_length={"user_id": 20},
        candidates_weight_feature_name="item_action_weights",
        candidates_watchtime_feature_name="item_rating",
        candidates_querytime_feature_name="item_query_time",
        multitask_configs=[
            TaskConfig(
                task_name="rating", task_weight=1, task_type=MultitaskTaskType.BINARY_CLASSIFICATION
            )
        ],
        user_embedding_feature_names=["item_id", "user_id", "item_category_id"],
        item_embedding_feature_names=["item_candidate_id", "item_candidate_category_id"],
        uih_post_id_feature_name="item_id",
        uih_action_time_feature_name="action_timestamp",
        uih_weight_feature_name="item_weights",
        hstu_uih_feature_names=["user_id", *HISTORY_KEYS],
        hstu_candidate_feature_names=list(CANDIDATE_KEYS),
        merge_uih_candidate_feature_mapping=list(zip(HISTORY_KEYS, CANDIDATE_KEYS, strict=True)),
        action_weights=[1, 2, 4, 8, 16],
        action_embedding_init_std=5.0,
    )
    model = DlrmHSTU(
        hstu_configs=reference_config, embedding_tables={}, is_inference=True, is_dense=True
    )
    model._embedding_collection = RandomSparseLookup(config)
    model.recursive_setattr("_use_triton_cc", False)
    return model.eval()


def _kjt(keys, samples):
    from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

    columns = [sample[key] for key in keys for sample in samples]
    return KeyedJaggedTensor.from_lengths_sync(
        keys=list(keys),
        values=torch.tensor(
            [value for column in columns for value in column], dtype=torch.int64, device="cpu"
        ),
        lengths=torch.tensor([len(column) for column in columns], dtype=torch.int64, device="cpu"),
    )


def reference_predictions(model, history, candidates, *, device, dtype):
    from generative_recommenders.modules.dlrm_hstu import SequenceEmbedding

    embeddings, payload, max_history, history_lens, max_candidates, candidate_lens = (
        model.preprocess(
            _kjt(("user_id", *HISTORY_KEYS), history), _kjt(CANDIDATE_KEYS, candidates)
        )
    )
    _, _, _, preds, _, _ = model.main_forward(
        {
            name: SequenceEmbedding(value.lengths.to(device), value.embedding.to(device, dtype))
            for name, value in embeddings.items()
        },
        {name: value.to(device) for name, value in payload.items()},
        max_history,
        history_lens.to(device),
        max_candidates,
        candidate_lens.to(device),
    )
    return preds


class DLRMv3HSTUForRanking(nn.Module):
    is_pooling_model = True
    is_attention_free = True  # The reference HSTU owns attention and uses no vLLM KV cache.
    default_tok_pooling_type = "ALL"

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        if vllm_config.device_config.device_type != "cuda":
            raise ValueError("DLRM-v3 HSTU currently requires CUDA")
        if vllm_config.model_config.dtype != torch.bfloat16:
            raise ValueError("DLRM-v3 HSTU requires bfloat16 dense inference")
        config = self.config = vllm_config.model_config.hf_config
        if vllm_config.load_config.load_format != "dummy" and not config.dense_checkpoint_id:
            raise ValueError("Convert a real DLRM-v3 dense checkpoint before loading")
        self.model = build_reference_model(config)
        self.pooler = TokenScorePooler(candidate_rows)

    def embed_input_ids(self, input_ids):
        return next(self.parameters()).new_zeros((len(input_ids), self.config.hidden_size))

    def forward(self, input_ids, positions, **kwargs):
        param = next(self.parameters())
        scores = param.new_zeros((positions.numel(), 1))
        batch = scoring_batch.get()
        if batch is None:
            if scheduled_scoring_tokens.get() is not None:
                raise RuntimeError("DLRM-v3 forward is missing its scoring batch")
            return scores
        if batch.offsets[-1] != len(scores):
            raise ValueError("DLRM-v3 scheduled offsets do not match the model input")
        histories, candidates = [], []
        for extra, rows in zip(batch.metadata, batch.candidate_rows, strict=True):
            features = extra[METADATA_KEY]
            history, candidate = features["history"], features["candidates"]
            if (
                validate_columns(history, HISTORY_KEYS) != features["history_length"]
                or validate_columns(candidate, CANDIDATE_KEYS) != len(rows)
                or len(rows) > self.config.max_candidates
                or type(features["user_id"]) is not int
                or not 0 <= features["user_id"] < 2**63
            ):
                raise ValueError("Invalid DLRM-v3 request features")
            histories.append({"user_id": (features["user_id"],), **history})
            candidates.append(candidate)
        predictions = reference_predictions(
            self.model, histories, candidates, device=param.device, dtype=param.dtype
        ).reshape(-1, 1)
        counts = [len(rows) for rows in batch.candidate_rows]
        for base, rows, values in zip(
            batch.offsets[:-1], batch.candidate_rows, predictions.split(counts), strict=True
        ):
            scores[base + rows.start : base + rows.stop] = values
        return scores

    def load_weights(self, weights):
        state = self.model.state_dict()
        loaded = set()
        with torch.no_grad():
            for name, tensor in weights:
                if name not in state or name in loaded or tensor.shape != state[name].shape:
                    raise ValueError(f"Unexpected, duplicate or mismatched DLRM-v3 tensor {name!r}")
                state[name].copy_(tensor)
                loaded.add(name)
        if missing := state.keys() - loaded:
            raise ValueError(f"Missing DLRM-v3 dense tensors: {sorted(missing)}")
        return {f"model.{name}" for name in loaded}
