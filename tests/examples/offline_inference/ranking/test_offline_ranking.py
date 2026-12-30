# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disallow_untyped_decorators=False

"""Exercise the standalone ranking example without creating a CUDA worker."""

import csv
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from examples.offline_inference.ranking import offline_ranking as example
from vllm_gr.entrypoints import ranking

pytestmark = pytest.mark.cpu_test


def _write_rows(path: Path, rows: list[tuple[int, list[Any], list[Any]]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["user_id", "video_id", "action_weights"])
        for uid, items, actions in rows:
            writer.writerow([uid, json.dumps(items), json.dumps(actions)])
    return path


@pytest.mark.l2
def test_csv_keeps_user_boundaries_and_unshifted_actions(tmp_path: Path) -> None:
    path = _write_rows(
        tmp_path / "users.csv",
        [(7, ["11", 12], ["1"]), (9, [2, 4], [8]), (7, [18, "042", 17, 42], [3])],
    )
    row = example.load_example_request(
        path, history_length=3, candidate_length=3, item_vocab_size=50
    )
    assert row.features == ranking.HSTUFeatures(uid=7, history=((11, 1), (12, 0), (18, 3)))
    assert row.candidate_ids == (42, 17, 42)


@pytest.mark.l1
@pytest.mark.parametrize(
    ("column", "value"), [("user_id", "9"), ("video_id", "[3,4]"), ("action_weights", "[2]")]
)
def test_csv_rejects_duplicate_headers(tmp_path: Path, column: str, value: str) -> None:
    path = tmp_path / "users.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["user_id", "video_id", "action_weights", column])
        writer.writerow(["7", "[1,2]", "[1]", value])
    with pytest.raises(ValueError, match=f"duplicate.*{column}"):
        example.load_example_request(path, history_length=1, candidate_length=1, item_vocab_size=50)


@pytest.mark.l2
def test_csv_never_recycles_history_or_borrows_candidates(tmp_path: Path) -> None:
    path = _write_rows(
        tmp_path / "users.csv",
        [(7, [1, 2, 3, 4, 5], []), (9, [2, 4], [8]), (7, [6, 7, 8], [])],
    )
    with pytest.raises(ValueError, match="user_id 9 has 2 items, needs 5"):
        example.load_example_request(
            path, uid=9, history_length=2, candidate_length=3, item_vocab_size=50
        )
    row = example.load_example_request(
        path, uid=9, history_length=0, candidate_length=2, item_vocab_size=50
    )
    assert row.features == ranking.HSTUFeatures(uid=9, history=())
    assert row.candidate_ids == (2, 4)


@pytest.mark.l1
@pytest.mark.parametrize(
    ("item", "mask", "error"),
    [
        (7.1, 0, "integer"),
        (False, 0, "integer"),
        ("1_2", 0, "integer"),
        ("+7", 0, "integer"),
        (" 7", 0, "integer"),
        ("\uff17", 0, "integer"),
        (50, 0, "outside"),
        (7, 2.5, "integer"),
        (7, False, "integer"),
        (7, "0_1", "integer"),
        (7, -1, "unsupported bits"),
        (7, 2, "unsupported bits"),
    ],
)
def test_csv_rejects_invalid_features(tmp_path: Path, item: Any, mask: Any, error: str) -> None:
    path = _write_rows(tmp_path / "users.csv", [(7, [item, 12], [mask])])
    with pytest.raises(ValueError, match=error):
        example.load_example_request(
            path, history_length=1, candidate_length=1, item_vocab_size=50, allowed_action_bits=5
        )


@pytest.mark.l1
def test_synthetic_requests_are_seeded_per_user_and_respect_sparse_masks() -> None:
    kwargs = dict(
        seed=12, history_length=64, candidate_length=3, item_vocab_size=50, allowed_action_bits=5
    )
    first, second = example.build_synthetic_requests(num_users=2, **kwargs)
    assert first.features != second.features
    assert second == example.build_synthetic_requests(num_users=1, uid_start=1, **kwargs)[0]
    assert all(action in (0, 1, 4, 5) for _, action in second.features.history)


@pytest.mark.l1
def test_display_preserves_duplicate_positions_and_scores(
    capsys: pytest.CaptureFixture[str],
) -> None:
    row = ranking.RankingOutput("A", (42, 17, 42), (0.8, 0.1, 0.9))
    example.print_results([row], top_k=2)
    data = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert data["top_candidates"] == [
        {"position": 2, "item_id": 42, "score": 0.9},
        {"position": 0, "item_id": 42, "score": 0.8},
    ]
    assert row.scores == (0.8, 0.1, 0.9)


def _cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *options: str) -> None:
    config = {
        "embedding_version": "fixture-3",
        "synthetic_tables": ["user"],
        "task_config": {
            "embedding_configs": [
                {"table_name": name, "vocab_size": size, "dim": 512, "version": "fixture-3"}
                for name, size in (("item", 50), ("user", 10), ("category", 5))
            ]
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(example, "configure_runtime", lambda: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "offline_ranking",
            "--model-path",
            str(tmp_path),
            "--history-length",
            "2",
            "--candidate-length",
            "3",
            "--batch-size",
            "2",
            "--runs",
            "2",
            "--warmup-runs",
            "1",
            "--output-json",
            str(tmp_path / "report.json"),
            *options,
        ],
    )


@pytest.mark.l1
@pytest.mark.parametrize(("flag", "value"), [("--uid", "1_2"), ("--uids", "7,,9")])
def test_cli_rejects_invalid_user_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str, value: str
) -> None:
    _cli(tmp_path, monkeypatch, "--dataset", "users.csv", flag, value)
    with pytest.raises(SystemExit) as error:
        example.parse_args()
    assert error.value.code == 2


@pytest.mark.l2
def test_oversized_request_rejected_before_building_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _cli(tmp_path, monkeypatch, "--num-users", "1", "--allow-synthetic-tables")
    with pytest.raises(ValueError, match="folded length 5 exceeds model limit 4"):
        example.build_requests(example.parse_args(), {"max_seq_len": 4})


@pytest.mark.l2
def test_synthetic_users_do_not_permit_synthetic_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _cli(tmp_path, monkeypatch, "--num-users", "1")
    monkeypatch.setattr(ranking, "Ranker", lambda **kwargs: pytest.fail("unexpected worker"))
    with pytest.raises(ValueError, match="allow-synthetic-tables"):
        example.main()


@pytest.mark.l2
def test_legacy_tables_do_not_enable_development_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _cli(tmp_path, monkeypatch, "--num-users", "1")
    (tmp_path / "config.json").write_text('{"model_type":"hstu"}', encoding="utf-8")
    ranker = Mock(side_effect=ValueError("unversioned tables"))
    monkeypatch.setattr(ranking, "Ranker", ranker)
    with pytest.raises(ValueError, match="unversioned tables"):
        example.main()
    assert ranker.call_args.kwargs["allow_synthetic_tables"] is False


@pytest.mark.l2
def test_legacy_tables_use_default_vocabularies_with_explicit_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write_rows(tmp_path / "users.csv", [(1023, [1, 2, 3, 4, 4095], [])])
    _cli(tmp_path, monkeypatch, "--dataset", str(path), "--allow-synthetic-tables")
    (tmp_path / "config.json").write_text('{"model_type":"hstu"}', encoding="utf-8")
    ranker = Mock()
    ranker.return_value.rank.side_effect = lambda requests, params: [
        ranking.RankingOutput(row.request_id, row.candidate_ids, (0.1, 0.2, 0.3))
        for row in requests
    ]
    monkeypatch.setattr(ranking, "Ranker", ranker)
    example.main()
    assert ranker.call_args.kwargs["allow_synthetic_tables"] is True
    row = ranker.return_value.rank.call_args.args[0][0]
    assert row.features.uid == 1023 and row.candidate_ids == (3, 4, 4095)

    _write_rows(path, [(1024, [1, 2, 3, 4, 4095], [])])
    with pytest.raises(ValueError, match="user table of size 1024"):
        example.main()
    _write_rows(path, [(1023, [1, 2, 3, 4, 4096], [])])
    with pytest.raises(ValueError, match="item table of size 4096"):
        example.main()
    ranker.assert_called_once()


@pytest.mark.l2
@pytest.mark.parametrize(("history", "largest_offset"), [(0, 16), (2, 28)])
def test_repeated_batch_checks_both_offsets_before_expansion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, history: int, largest_offset: int
) -> None:
    _cli(
        tmp_path,
        monkeypatch,
        "--num-users",
        "2",
        "--history-length",
        str(history),
        "--allow-synthetic-tables",
    )
    args = example.parse_args()
    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(example, "_INT32_LIMIT", largest_offset + 1)
    assert len(example.build_requests(args, config)) == 4

    ranker = Mock()
    monkeypatch.setattr(ranking, "Ranker", ranker)
    monkeypatch.setattr(example, "replace", lambda *a, **kw: pytest.fail("expanded batch"))
    for limit in (largest_offset, largest_offset - 1):
        monkeypatch.setattr(example, "_INT32_LIMIT", limit)
        with pytest.raises(ValueError, match="int32 offset"):
            example.main()
    ranker.assert_not_called()


@pytest.mark.l1
@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({}, "bfloat16"),
        ({"dtype": None, "torch_dtype": None}, "bfloat16"),
        ({"dtype": None, "torch_dtype": "float16"}, "float16"),
        ({"dtype": "float16", "torch_dtype": "bfloat16"}, "float16"),
        ({"dtype": "torch.bfloat16"}, "bfloat16"),
        ({"torch_dtype": "FP16"}, "float16"),
        ({"dtype": "BF16"}, "bfloat16"),
        ({"dtype": "half"}, "float16"),
    ],
)
def test_report_effective_dtype(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: dict[str, Any], expected: str
) -> None:
    _cli(tmp_path, monkeypatch, "--num-users", "1")
    report = example.benchmark_report(
        example.parse_args(),
        config=config,
        requests=[],
        latencies_ms=[1.0],
        returned_candidates=[0],
    )
    assert report["dtype"] == expected


@pytest.mark.l2
@pytest.mark.parametrize("incomplete", [False, True])
def test_main_scores_fixed_batch_and_closes_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, incomplete: bool
) -> None:
    dataset = _write_rows(
        tmp_path / "users.csv",
        [(7, [11, 18, 42, 17, 42], [1, 2]), (9, [21, 22, 8, 7, 6], [4, 1])],
    )
    _cli(
        tmp_path,
        monkeypatch,
        "--dataset",
        str(dataset),
        "--uids",
        "9,7",
        "--allow-synthetic-tables",
    )
    batches: list[Any] = []
    closed: list[bool] = []

    class RecordingRanker:
        def __init__(self, *, model: str, budget: Any, allow_synthetic_tables: bool) -> None:
            assert model == str(tmp_path) and allow_synthetic_tables
            assert (budget.max_batch_size, budget.max_total_candidates) == (4, 12)
            assert (budget.max_total_tokens, budget.max_padded_tokens) == (24, 24)

        def rank(self, requests: list[Any], params: Any) -> list[Any]:
            assert isinstance(params, ranking.RankingParams)
            batches.append(requests)
            return [
                ranking.RankingOutput(
                    row.request_id, row.candidate_ids, (0.1,) if incomplete else (0.3, 0.9, 0.1)
                )
                for row in requests
            ]

        def shutdown(self) -> None:
            closed.append(True)

    monkeypatch.setattr(ranking, "Ranker", RecordingRanker)
    report_path = tmp_path / "report.json"
    if incomplete:
        with pytest.raises(RuntimeError, match="missing candidate scores"):
            example.main()
        assert not report_path.exists()
    else:
        example.main()
        assert len(batches) == 3
        assert batches[0] == batches[1] == batches[2]
        assert len({row.request_id for row in batches[0]}) == 4
        assert [row.features.uid for row in batches[0]] == [9, 7, 9, 7]
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["embedding_version"] == "fixture-3"
        assert report["synthetic_tables"] == ["user"]
        assert report["batch_size"] == 4 and report["batch_repeat"] == 2
        assert len(report["requests_sha256"]) == 64
        assert [run["returned_candidates"] for run in report["run_details"]] == [12, 12]
        assert report["batch_latency_ms"]["p99"] >= report["batch_latency_ms"]["p50"]
    assert closed == [True]
