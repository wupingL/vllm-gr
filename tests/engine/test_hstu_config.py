# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Verify early local detection and late ranking defaults are scoped to HSTU."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture
def engine():
    pytest.importorskip("vllm")
    from vllm_gr.engine import arg_utils

    return arg_utils


def test_local_detection(engine, tmp_path):
    path = tmp_path / "config.json"
    for item in (None, "", str(tmp_path), tmp_path):
        assert not engine._ranking_model_requested(item)
    for data, expected in [
        ("{", False),
        ("{}", False),
        ('{"model_type":"other"}', False),
        ('{"model_type":"hstu"}', True),
    ]:
        path.write_text(data, encoding="utf-8")
        assert engine._ranking_model_requested(str(tmp_path)) is expected


@pytest.mark.parametrize("name", ["other", "hstu"])
def test_ranking_defaults(engine, monkeypatch, name):
    platform = Mock()
    monkeypatch.setattr(engine, "get_current_gr_platform", lambda required: platform)
    config = NS(
        model_config=NS(hf_config=NS(model_type=name), runner_type="auto", max_logprobs=20),
        cache_config=NS(enable_prefix_caching=True),
        scheduler_config=NS(enable_chunked_prefill=True),
    )
    assert engine._apply_ranking_model_defaults(config) is config
    ranking = name == "hstu"
    assert config.scheduler_config.enable_chunked_prefill is not ranking
    assert config.cache_config.enable_prefix_caching is not ranking
    assert config.model_config.runner_type == ("generate" if ranking else "auto")
    assert config.model_config.max_logprobs == (1 if ranking else 20)
    assert platform.configure_ranking_model.call_count == int(ranking)


def test_ascend_policy(engine):
    from tests.helpers.ascend_platform import AscendGRPlatform

    config = NS(
        model_config=NS(hf_config=NS(model_type="hstu")),
        scheduler_config=NS(async_scheduling=True),
        parallel_config=NS(tensor_parallel_size=1),
    )
    AscendGRPlatform.configure_ranking_model(None, config)
    assert not config.scheduler_config.async_scheduling
    config.parallel_config.tensor_parallel_size = 2
    with pytest.raises(ValueError, match="TP=1"):
        AscendGRPlatform.configure_ranking_model(None, config)
