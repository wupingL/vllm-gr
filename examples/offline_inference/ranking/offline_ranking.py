#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Run a fixed HSTU batch on one CUDA device.

Read one or more CSV users or construct deterministic requests with --num-users.
The latter changes the inputs only. Checkpoints containing synthetic tables
require a separate --allow-synthetic-tables flag and are for development only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm_gr.entrypoints.ranking import RankingOutput, RankingRequest

_DEFAULT_ACTION_BITS = 1 | 2 | 4 | 8 | 16
_INT32_LIMIT = 2**31


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        choices=("gpu",),
        default="gpu",
        help="Target accelerator type",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Converted HSTU model directory",
    )
    parser.add_argument(
        "--allow-synthetic-tables",
        action="store_true",
        help="Allow a development checkpoint with random embedding tables",
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--dataset",
        type=Path,
        help="Sequence CSV, for example processed_seqs.csv",
    )
    inputs.add_argument(
        "--num-users",
        type=int,
        default=0,
        help="Generate this many synthetic users instead of reading --dataset",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed of the synthetic users; (seed, uid) fixes every request",
    )
    parser.add_argument(
        "--history-length",
        type=int,
        default=1848,
        help="Number of history interactions per request",
    )
    parser.add_argument("--candidate-length", type=int, default=200)
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of highest-scoring candidates printed per request",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Number of copies of each user's request per batch",
    )
    users = parser.add_mutually_exclusive_group()
    users.add_argument(
        "--uid",
        type=_user_id,
        help="user_id to build the request from; defaults to the first one in the CSV",
    )
    users.add_argument(
        "--uids",
        type=_int_list,
        help="Comma-separated user_ids, one request each in the specified order",
    )
    parser.add_argument("--runs", "--repeat", dest="runs", type=int, default=10)
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=0,
        help="Untimed warmup batches before the measured runs",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        help="Write the E2E benchmark report as JSON",
    )
    args = parser.parse_args()
    for name in ("candidate_length", "batch_size", "runs", "top_k"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.warmup_runs < 0 or args.history_length < 0:
        parser.error("--warmup-runs and --history-length must be nonnegative")
    if args.dataset is None and args.num_users <= 0:
        parser.error("--num-users must be positive")
    if args.num_users and (args.uid is not None or args.uids):
        parser.error("--uid and --uids require --dataset")
    return args


def configure_runtime() -> None:
    """Set device selection before importing torch or vLLM."""

    os.environ["VLLM_GR_TARGET_DEVICE"] = "cuda"
    os.environ["USE_TF"] = "0"
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")


def _sequence_file(path: Path) -> Path:
    """Require the sequence CSV itself; a directory is never searched."""
    if path.is_dir():
        raise IsADirectoryError(
            f"--dataset must name the sequence CSV, not a directory: {path}; "
            f"pass the file itself, for example {path / 'processed_seqs.csv'}"
        )
    if not path.is_file():
        raise FileNotFoundError(f"sequence CSV not found: {path}")
    return path


def _json_list(value: str) -> list[Any]:
    parsed = json.loads(value)
    if not isinstance(parsed, list):
        raise ValueError("expected a JSON list in sequence CSV")
    return parsed


def _as_int(value: Any, field: str) -> int:
    """Accept JSON integers and ASCII decimal strings without coercing other values."""
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        return int(value)
    if type(value) is not int:
        raise ValueError(f"{field} {value!r} must be an integer or ASCII decimal digits")
    return value


def _user_id(value: str) -> int:
    try:
        return _as_int(value, "user_id")
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def _int_list(value: str) -> list[int]:
    """Preserve the requested order and reject missing IDs."""
    return [_user_id(part.strip()) for part in value.split(",")]


MAX_SYNTHETIC_USERS = 16
"""Upper bound on --num-users for one device."""

MAX_SYNTHETIC_HISTORY = 10_000
"""Upper bound on --history-length for generated inputs."""


def _synthetic_rng(seed: int, uid: int) -> random.Random:
    """Derive one request-local generator from the seed and the uid.

    Hashing instead of seeding with ``seed + uid`` keeps neighbouring users
    from sharing a stream, and SHA-256 keeps the result stable across
    processes, platforms and PYTHONHASHSEED.
    """
    digest = hashlib.sha256(f"{seed}:{uid}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def build_synthetic_requests(
    *,
    num_users: int,
    seed: int,
    history_length: int,
    candidate_length: int,
    item_vocab_size: int,
    uid_start: int = 0,
    allowed_action_bits: int = _DEFAULT_ACTION_BITS,
) -> list[RankingRequest]:
    """Build one deterministic request per (seed, uid) without reading a CSV."""
    from vllm_gr.entrypoints.ranking import HSTUFeatures, RankingRequest

    if num_users <= 0:
        raise ValueError(f"num_users must be positive, got {num_users}")
    if history_length < 0 or candidate_length <= 0:
        raise ValueError("history_length must be nonnegative and candidate_length positive")
    if uid_start < 0:
        raise ValueError(f"uid_start must be non-negative, got {uid_start}")
    if num_users > MAX_SYNTHETIC_USERS:
        raise ValueError(f"num_users must not exceed {MAX_SYNTHETIC_USERS}, got {num_users}")
    if history_length > MAX_SYNTHETIC_HISTORY:
        raise ValueError(
            f"history_length must not exceed {MAX_SYNTHETIC_HISTORY}, got {history_length}"
        )

    action_vocab_size = 1 << allowed_action_bits.bit_length()
    requests = []
    for index in range(num_users):
        uid = uid_start + index
        rng = _synthetic_rng(seed, uid)
        history_items = [rng.randrange(item_vocab_size) for _ in range(history_length)]
        history_actions = [
            rng.randrange(action_vocab_size) & allowed_action_bits for _ in range(history_length)
        ]
        candidates = [rng.randrange(item_vocab_size) for _ in range(candidate_length)]
        requests.append(
            RankingRequest(
                request_id=f"user-{uid}",
                features=HSTUFeatures(
                    uid=uid, history=tuple(zip(history_items, history_actions, strict=True))
                ),
                candidate_ids=tuple(candidates),
            )
        )
    return requests


def load_example_request(
    dataset: Path,
    *,
    history_length: int,
    candidate_length: int,
    item_vocab_size: int,
    allowed_action_bits: int = _DEFAULT_ACTION_BITS,
    uid: int | None = None,
) -> RankingRequest:
    """Read one user's ordered history and candidates, keeping duplicate IDs.

    Rows are grouped by ``user_id`` and exactly one user builds the request:
    ``uid`` when given, otherwise the first ``user_id`` in file order.  Once
    that user is selected every row of the other users is skipped, so one
    user's history is never scored against another user's candidates. The
    selected user must supply enough items for both history and candidates.
    ``action_weights`` is aligned per row: a list is cropped to that row's
    item count or padded with zero, so a short list never borrows the next
    row's actions.  Item ids must fall inside the model item table
    (``0 <= id < item_vocab_size``); an out-of-range id raises instead of
    wrapping into another item. History actions must use only configured bits.
    """

    from vllm_gr.entrypoints.ranking import HSTUFeatures, RankingRequest

    if history_length < 0 or candidate_length <= 0:
        raise ValueError("history_length must be nonnegative and candidate_length positive")
    selected = uid
    required_items = history_length + candidate_length
    seen: set[int] = set()
    items: list[int] = []
    actions: list[int] = []
    with _sequence_file(dataset).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = Counter(reader.fieldnames or ())
        duplicates = [name for name, count in columns.items() if count > 1]
        if duplicates:
            raise ValueError("sequence CSV has duplicate columns: " + ", ".join(duplicates))
        missing = {"user_id", "video_id"} - columns.keys()
        if missing:
            raise ValueError(
                "sequence CSV is missing required columns: " + ", ".join(sorted(missing))
            )
        for row in reader:
            row_uid = _as_int(row["user_id"], "user_id")
            seen.add(row_uid)
            if selected is None:
                selected = row_uid
            if row_uid != selected:
                continue
            row_items = [_as_int(value, "item id") for value in _json_list(row["video_id"])]
            for item_id in row_items:
                if not 0 <= item_id < item_vocab_size:
                    raise ValueError(
                        f"item id {item_id} is outside the model item table of size "
                        f"{item_vocab_size}; re-run convert_hstu.py with a larger "
                        "--item-vocab-size or use item ids inside the table"
                    )
            raw_actions = row.get("action_weights", "[]")
            row_actions = _json_list(raw_actions) if raw_actions else []
            row_actions = row_actions[: len(row_items)]
            row_actions += [0] * (len(row_items) - len(row_actions))
            items.extend(row_items)
            actions.extend(row_actions)
            if len(items) >= required_items:
                break

    if uid is not None and uid not in seen:
        available = ", ".join(str(value) for value in sorted(seen)) or "none"
        raise ValueError(f"sequence CSV has no rows for user_id {uid}; it holds {available}")
    if selected is None:
        raise ValueError("sequence CSV contains no usable rows")
    if len(items) < required_items:
        raise ValueError(
            f"user_id {selected} has {len(items)} items, needs {required_items} "
            f"({history_length} history + {candidate_length} candidates)"
        )

    events = []
    for item, action in zip(
        items[:history_length],
        actions[:history_length],
        strict=True,
    ):
        action = _as_int(action, "action mask")
        if action < 0 or action & ~allowed_action_bits:
            raise ValueError(
                f"action mask {action} contains unsupported bits for user_id {selected}"
            )
        events.append((item, action))
    return RankingRequest(
        request_id=f"user-{selected}",
        features=HSTUFeatures(uid=selected, history=tuple(events)),
        candidate_ids=tuple(items[history_length:required_items]),
    )


def build_requests(args: argparse.Namespace, config: dict[str, Any]) -> list[RankingRequest]:
    """Repeat the requested users as a unit and assign unique row IDs."""
    from vllm_gr.models.config.hstu import HSTUConfig

    model = HSTUConfig.from_dict(config.copy())
    limit = getattr(model, "max_position_embeddings", None) or model.num_position_buckets
    folded = args.history_length + args.candidate_length
    if folded > limit:
        raise ValueError(f"folded length {folded} exceeds model limit {limit}")
    item_vocab_size = model.embedding_config("item").vocab_size
    user_vocab_size = model.embedding_config("user").vocab_size
    bits = 0
    for weight in model.action_weights:
        bits |= weight
    if args.num_users:
        requests = build_synthetic_requests(
            num_users=args.num_users,
            seed=args.seed,
            history_length=args.history_length,
            candidate_length=args.candidate_length,
            item_vocab_size=item_vocab_size,
            allowed_action_bits=bits,
        )
    else:
        requests = [
            load_example_request(
                args.dataset,
                history_length=args.history_length,
                candidate_length=args.candidate_length,
                item_vocab_size=item_vocab_size,
                allowed_action_bits=bits,
                uid=uid,
            )
            for uid in (args.uids or [args.uid])
        ]

    for request in requests:
        uid = request.features.uid
        if not 0 <= uid < user_vocab_size:
            raise ValueError(
                f"user id {uid} is outside the model user table of size {user_vocab_size}"
            )
    batch_rows = len(requests) * args.batch_size
    backbone_tokens = batch_rows * (1 + folded)
    packed_tokens = batch_rows * (2 * args.history_length + args.candidate_length)
    if max(backbone_tokens, packed_tokens) >= _INT32_LIMIT:
        raise ValueError(
            f"--batch-size {args.batch_size} produces {batch_rows} rows exceeding the "
            f"HSTU int32 offset limit (backbone={backbone_tokens}, packed={packed_tokens})"
        )
    return [
        replace(request, request_id=f"rank-{repeat}-{index}")
        for repeat in range(args.batch_size)
        for index, request in enumerate(requests)
    ]


def _validate_outputs(requests: list[RankingRequest], outputs: list[RankingOutput]) -> int:
    """Exclude failed or incomplete runs from latency and throughput measurements."""
    if len(outputs) != len(requests):
        raise RuntimeError(f"expected {len(requests)} outputs, got {len(outputs)}")
    returned = 0
    for request, output in zip(requests, outputs, strict=True):
        if output.request_id != request.request_id or output.candidate_ids != request.candidate_ids:
            raise RuntimeError(f"{request.request_id}: unexpected request or candidate order")
        if output.scores is None or len(output.scores) != len(request.candidate_ids):
            raise RuntimeError(f"{request.request_id}: missing candidate scores")
        returned += len(output.scores)
    return returned


def print_results(outputs: list[RankingOutput], top_k: int) -> None:
    """Sort only for presentation. Keep the original position of repeated IDs."""
    for output in outputs:
        if output.scores is None:
            print(f"request_id={output.request_id} status={output.status.value}: no scores")
            continue
        ranked = sorted(
            (
                {"position": i, "item_id": item_id, "score": score}
                for i, (item_id, score) in enumerate(
                    zip(output.candidate_ids, output.scores, strict=True)
                )
            ),
            key=lambda candidate: candidate["score"],
            reverse=True,
        )[:top_k]
        print(
            f"request_id={output.request_id} top_{len(ranked)}_of_{len(output.scores)} "
            "(score descending):",
            flush=True,
        )
        for rank, candidate in enumerate(ranked, start=1):
            print(
                f"  rank={rank:>2} item_id={candidate['item_id']:<8} "
                f"position={candidate['position']} score={candidate['score']:.6f}"
            )
        print(json.dumps({"request_id": output.request_id, "top_candidates": ranked}))


def _percentile(ordered: list[float], fraction: float) -> float:
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def benchmark_report(
    args: argparse.Namespace,
    *,
    config: dict[str, Any],
    requests: list[RankingRequest],
    latencies_ms: list[float],
    returned_candidates: list[int],
) -> dict[str, Any]:
    ordered = sorted(latencies_ms)
    total_seconds = sum(latencies_ms) / 1000.0
    requests_per_run = len(requests)
    dtype = str(config.get("dtype") or config.get("torch_dtype") or "bfloat16")
    dtype = dtype.lower().removeprefix("torch.")
    digest = hashlib.sha256()
    for row in requests:
        data = (row.request_id, row.features.uid, row.features.history, row.candidate_ids)
        digest.update(json.dumps(data, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    report: dict[str, Any] = {
        "model_path": str(args.model_path.resolve()),
        "embedding_version": config.get("embedding_version"),
        "synthetic_tables": config.get("synthetic_tables"),
        "dtype": {"fp16": "float16", "half": "float16", "bf16": "bfloat16"}.get(dtype, dtype),
        "dataset": str(args.dataset.resolve()) if args.dataset else None,
        "num_users": args.num_users,
        "seed": args.seed,
        "device": args.device,
        "user_ids": [row.features.uid for row in requests],
        "requests_sha256": digest.hexdigest(),
        "batch_size": requests_per_run,
        "batch_repeat": args.batch_size,
        "history_length": args.history_length,
        "candidate_length": args.candidate_length,
        "tokens_per_row": 1 + args.history_length + args.candidate_length,
        "warmup_runs": args.warmup_runs,
        "runs": args.runs,
        "timing_scope": "Ranker.rank call until RankingOutput objects return; "
        "excludes Ranker initialization, warmup, and result printing",
        "batch_latency_ms": {
            "mean": mean(latencies_ms),
            "p50": _percentile(ordered, 0.50),
            "p95": _percentile(ordered, 0.95),
            "p99": _percentile(ordered, 0.99),
            "min": ordered[0],
            "max": ordered[-1],
        },
        "total_timed_seconds": total_seconds,
        "requests_per_second": requests_per_run * len(latencies_ms) / total_seconds,
        "candidates_per_second": sum(returned_candidates) / total_seconds,
        "run_details": [
            {
                "run": index + 1,
                "batch_latency_ms": latency,
                "returned_candidates": returned,
            }
            for index, (latency, returned) in enumerate(
                zip(latencies_ms, returned_candidates, strict=True)
            )
        ],
    }
    return report


def main() -> None:
    args = parse_args()
    configure_runtime()

    config = json.loads((args.model_path / "config.json").read_text(encoding="utf-8"))
    if config.get("synthetic_tables"):
        if not args.allow_synthetic_tables:
            raise ValueError("synthetic tables require --allow-synthetic-tables for development")
        print(f"Development only. Synthetic embedding tables: {config['synthetic_tables']}")
    requests = build_requests(args, config)
    request_uids = [row.features.uid for row in requests]
    requests_per_run = len(requests)

    from vllm_gr.entrypoints.ranking import Ranker, RankingBudget, RankingParams

    row_tokens = 1 + args.history_length + args.candidate_length
    print(
        f"device={args.device} uids={request_uids} "
        f"tokens_per_row={row_tokens} candidates={args.candidate_length} "
        f"batch_size={requests_per_run} batch_repeat={args.batch_size}"
    )
    budget = RankingBudget(
        max_batch_size=requests_per_run,
        max_request_tokens=row_tokens,
        max_total_tokens=row_tokens * requests_per_run,
        max_padded_tokens=row_tokens * requests_per_run,
        max_total_candidates=args.candidate_length * requests_per_run,
    )
    ranker = Ranker(
        model=str(args.model_path),
        budget=budget,
        allow_synthetic_tables=args.allow_synthetic_tables,
    )
    try:
        outputs = []
        timings = []
        returned_candidates: list[int] = []
        params = RankingParams()
        for _ in range(args.warmup_runs):
            _validate_outputs(requests, ranker.rank(requests, params))
        for run_index in range(1, args.runs + 1):
            started = time.perf_counter()
            outputs = ranker.rank(requests, params)
            latency_ms = (time.perf_counter() - started) * 1000
            returned = _validate_outputs(requests, outputs)
            timings.append(latency_ms)
            returned_candidates.append(returned)
            print(
                f"run={run_index}/{args.runs} "
                f"batch_size={requests_per_run} batch_repeat={args.batch_size} "
                f"history_len={args.history_length} "
                f"candidate_num={args.candidate_length} "
                f"latency_ms={latency_ms:.3f}",
                flush=True,
            )
    finally:
        ranker.shutdown()

    report = benchmark_report(
        args,
        config=config,
        requests=requests,
        latencies_ms=timings,
        returned_candidates=returned_candidates,
    )
    print(json.dumps({"ranking_benchmark": report}, ensure_ascii=False, sort_keys=True))
    if args.output_json is not None:
        output_path = args.output_json.resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"benchmark_json={output_path}")
    print_results(outputs, args.top_k)


if __name__ == "__main__":
    main()
