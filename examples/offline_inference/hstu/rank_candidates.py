# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Run Dense HSTU on one CUDA GPU or Ascend NPU using native pooling."""

import argparse
import asyncio
import json
from dataclasses import asdict
from math import isclose
from tempfile import TemporaryDirectory

from vllm_gr.entrypoints.hstu import (
    RankRequest,
    history_transfer_config,
    prefill_history,
    rank,
    rank_from_history,
)


def create_engine(args, transfer=None):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    return AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=args.model,
            load_format=args.load_format,
            seed=args.seed,
            runner=args.runner,
            dtype=args.dtype,
            skip_tokenizer_init=True,
            enforce_eager=True,
            async_scheduling=False,
            enable_prefix_caching=False,
            enable_chunked_prefill=False,
            tensor_parallel_size=1,
            max_model_len=args.max_model_len,
            max_num_batched_tokens=args.max_model_len,
            block_size=32,
            kv_transfer_config=transfer,
        )
    )


async def split_and_compare(args, request, vocab):
    with TemporaryDirectory(prefix="hstu-pd-") as cache_dir:
        producer = create_engine(args, history_transfer_config(cache_dir, "demo", "kv_producer"))
        try:
            handle = await prefill_history(producer, "prefill", request.history, **vocab)
        finally:
            producer.shutdown()
        consumer = create_engine(args, history_transfer_config(cache_dir, "demo", "kv_consumer"))
        try:
            split = await rank_from_history(
                consumer,
                "decode",
                handle,
                request.candidate_ids,
                item_vocab_size=args.item_vocab_size,
            )
            merged = await rank(consumer, request, **vocab)
        finally:
            consumer.shutdown()
    for split_row, merged_row in zip(split, merged, strict=True):
        if (split_row.candidate_index, split_row.item_id) != (
            merged_row.candidate_index,
            merged_row.item_id,
        ) or not isclose(split_row.score, merged_row.score, rel_tol=0.01, abs_tol=0.005):
            raise RuntimeError(f"HSTU PD split differs from merge: {split_row} vs {merged_row}")
    return split


async def main(args):
    from vllm_gr.plugin import initialize_runtime

    initialize_runtime()
    # Split tests cover a complete page and a partial page, with duplicate targets.
    history = (
        tuple((1 + index % 2, 1) for index in range(17)) if args.pd_split else ((1, 1), (2, 1))
    )
    request = RankRequest("hstu-example", history, (3, 4, 3))
    vocab = {"item_vocab_size": args.item_vocab_size, "action_vocab_size": args.action_vocab_size}
    if args.pd_split:
        result = await split_and_compare(args, request, vocab)
        print(json.dumps([asdict(item) for item in result]))
        return
    engine = create_engine(args)
    try:
        result = await rank(engine, request, **vocab)
        print(json.dumps([asdict(item) for item in result]))
    finally:
        engine.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="Dense HSTU model directory with config.json"
    )
    parser.add_argument(
        "--load-format",
        default="auto",
        choices=("auto", "dummy"),
        help="Use dummy for seeded random weights without a checkpoint",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runner", default="pooling", choices=("pooling", "auto"))
    parser.add_argument("--dtype", default="float16", choices=("float16", "bfloat16"))
    parser.add_argument("--item-vocab-size", type=int, required=True)
    parser.add_argument("--action-vocab-size", type=int, required=True)
    parser.add_argument("--max-model-len", type=int, default=128)
    parser.add_argument(
        "--pd-split",
        action="store_true",
        help="Run prefill and decode on separate engines and compare with merge",
    )
    asyncio.run(main(parser.parse_args()))
