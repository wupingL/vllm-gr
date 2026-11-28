# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Run Dense HSTU on one CUDA GPU or Ascend NPU using native pooling."""

import argparse
import asyncio
import json
from dataclasses import asdict

from vllm_gr.entrypoints.hstu import RankRequest, rank


async def main(args):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    from vllm_gr.plugin import initialize_runtime

    initialize_runtime()
    engine = AsyncLLM.from_engine_args(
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
        )
    )
    try:
        request = RankRequest("hstu-example", ((1, 1), (2, 1)), (3, 4, 3))
        result = await rank(
            engine,
            request,
            item_vocab_size=args.item_vocab_size,
            action_vocab_size=args.action_vocab_size,
        )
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
    asyncio.run(main(parser.parse_args()))
