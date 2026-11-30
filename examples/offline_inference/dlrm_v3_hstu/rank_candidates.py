# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Rank candidates with the MLCommons DLRM-v3 pooling adapter on one CUDA GPU."""

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path

from vllm_gr.entrypoints.dlrm_v3_hstu import DLRMv3RankRequest, rank


def sample(request_id, length, candidates):
    return DLRMv3RankRequest(
        request_id=request_id,
        user_id=12,
        history={
            "item_id": [index % 5 + 1 for index in range(length)],
            "item_rating": [0] * length,
            "action_timestamp": list(range(1, length + 1)),
            "item_weights": [1] * length,
            "dummy_watch_time": [0] * length,
            "item_category_id": [2] * length,
        },
        candidates={
            "item_candidate_id": candidates,
            "item_candidate_rating": [0] * len(candidates),
            "item_query_time": [length + 1] * len(candidates),
            "item_action_weights": [0] * len(candidates),
            "item_dummy_watchtime": [0] * len(candidates),
            "item_candidate_category_id": [2] * len(candidates),
        },
    )


def check_reference(model_path, requests, results):
    import torch
    from safetensors.torch import load_file

    from vllm_gr.models.dlrm_v3_hstu.config import DLRMv3HSTUConfig
    from vllm_gr.models.dlrm_v3_hstu.model import build_reference_model, reference_predictions

    config = DLRMv3HSTUConfig.from_pretrained(model_path)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    model = build_reference_model(config).to(device=device, dtype=dtype)
    model.load_state_dict(load_file(Path(model_path) / "model.safetensors"), strict=True)
    with torch.inference_mode():
        expected = reference_predictions(
            model,
            [{"user_id": [request.user_id], **request.history} for request in requests],
            [request.candidates for request in requests],
            device=device,
            dtype=dtype,
        ).reshape(-1)
    actual = torch.tensor([row.score for result in results for row in result])
    torch.testing.assert_close(actual, expected.float().cpu(), atol=0.005, rtol=0.01)


async def main(args):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    from vllm_gr.plugin import initialize_runtime

    if args.check_reference and args.load_format == "dummy":
        raise ValueError("Reference comparison requires a shared dense checkpoint")
    initialize_runtime()
    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=args.model,
            load_format=args.load_format,
            runner="pooling",
            dtype="bfloat16",
            seed=42,
            skip_tokenizer_init=True,
            enforce_eager=True,
            async_scheduling=False,
            enable_prefix_caching=False,
            enable_chunked_prefill=False,
            tensor_parallel_size=1,
            max_model_len=128,
            max_num_batched_tokens=256,
        )
    )
    requests = [sample("short", 4, [7, 7, 8]), sample("long", 22, [9, 1])]
    try:
        results = await asyncio.gather(*(rank(engine, request) for request in requests))
    finally:
        engine.shutdown()
    if args.check_reference:
        check_reference(args.model, requests, results)
    print(json.dumps([[asdict(item) for item in result] for result in results]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--load-format", choices=("auto", "dummy"), default="auto")
    parser.add_argument("--check-reference", action="store_true")
    asyncio.run(main(parser.parse_args()))
