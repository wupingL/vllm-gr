# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Exercise scoring admission and pooling with an attention-free fixture."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm_gr.config.backend_plan import BACKEND_PLAN_KEY, read_backend_plan
from vllm_gr.entrypoints.ranking import pool_candidate_scores
from vllm_gr.models import registry
from vllm_gr.models.hstu import (
    HSTU_ATTENTION,
    HSTU_KV_CONNECTOR,
    HSTU_PAGED_ATTENTION,
    HSTU_SCORING,
    candidate_rows,
)
from vllm_gr.platforms import loader
from vllm_gr.platforms.ascend import NPU_BACKEND
from vllm_gr.platforms.config import BackendConfigService
from vllm_gr.platforms.cuda import CUDA_BACKEND
from vllm_gr.platforms.planning import admit_backend_plan
from vllm_gr.v1.engine.worker_readiness import validate_worker_readiness
from vllm_gr.v1.worker import runner_binding
from vllm_gr.v1.worker.runner_binding import (
    bind_backend_services,
    scheduled_scoring_tokens,
    scoring_batch,
)
from vllm_gr.v1.worker.runner_lifecycle import install_runner_lifecycle

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


class AttentionFreeConfig:
    model_type = "test_attention_free"
    architectures = ["AttentionFreeScorer"]


class AttentionFreeScorer:
    """Deterministic raw scores, including values outside HSTU's range."""

    def forward(self, flat_tokens):
        assert scoring_batch.get().offsets[-1] == len(flat_tokens)
        return Rows([token - 10 for token in flat_tokens])


def fixture_candidate_rows(extra, length):
    return (*extra["rows"],)


def fixture_attention_loader():
    return object()


SPEC = registry.ScoringModelSpec(
    architecture="AttentionFreeScorer",
    model_type=AttentionFreeConfig.model_type,
    config_target=f"{__name__}:AttentionFreeConfig",
    model_target=f"{__name__}:AttentionFreeScorer",
    candidate_selector=f"{__name__}:fixture_candidate_rows",
)


class Rows(list):
    ndim = 1

    @property
    def shape(self):
        return (len(self),)

    def split(self, lengths):
        offset = 0
        for length in lengths:
            yield Rows(self[offset : offset + length])
            offset += length

    def __getitem__(self, indices):
        if isinstance(indices, list):
            return Rows([self[index] for index in indices])
        return super().__getitem__(indices)

    def reshape(self, *_):
        return self

    def tolist(self):
        return list(self)


def engine_config(hf_config=None):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=hf_config or AttentionFreeConfig(), runner_type="pooling", enforce_eager=True
        ),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        parallel_config=SimpleNamespace(),
    )


@pytest.fixture
def registrations(monkeypatch):
    configs = {}
    models = {}
    monkeypatch.setattr(registry, "_BY_ARCHITECTURE", {})
    monkeypatch.setattr(registry, "_BY_MODEL_TYPE", {})
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoConfig=SimpleNamespace(
                register=lambda name, target: configs.__setitem__(name, target)
            )
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers.models.auto.configuration_auto",
        SimpleNamespace(CONFIG_MAPPING=configs),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm",
        SimpleNamespace(
            ModelRegistry=SimpleNamespace(
                get_supported_archs=models.keys,
                register_model=lambda name, target: models.__setitem__(name, target),
            )
        ),
    )
    return configs, models


@pytest.fixture
def token_pooler(monkeypatch):
    # Load the real adapter in isolation with just the native Pooler base stubbed.
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.layers.pooler.abstract", SimpleNamespace(Pooler=object)
    )
    path = Path(registry.__file__).with_name("score_pooler.py")
    module = importlib.util.spec_from_file_location("_test_native_scoring_pooler", path)
    pooler = importlib.util.module_from_spec(module)
    module.loader.exec_module(pooler)
    return pooler.TokenScorePooler(fixture_candidate_rows)


@pytest.fixture
def engine_args(monkeypatch):
    class EngineArgs(SimpleNamespace):
        def create_engine_config(self, usage_context=None, headless=False):
            self.config.additional_config = getattr(self, "additional_config", None)
            return self.config

    # Exercise the production patch with only the upstream boundary stubbed.
    monkeypatch.setitem(
        sys.modules, "vllm.engine.arg_utils", SimpleNamespace(EngineArgs=EngineArgs)
    )
    path = Path(registry.__file__).parents[1] / "engine" / "arg_utils.py"
    spec = importlib.util.spec_from_file_location("_test_scoring_engine_args", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "engine_config_service", BackendConfigService)
    module.patch_create_engine_config()
    return EngineArgs


def test_native_registration_is_lazy_idempotent_and_checks_collisions(registrations):
    configs, models = registrations
    models[SPEC.architecture] = "another.module:Scorer"
    with pytest.raises(ValueError, match="already registered with vLLM"):
        registry.register_scoring_model(SPEC)
    models.clear()
    configs[SPEC.model_type] = object()
    with pytest.raises(ValueError, match="already registered with AutoConfig"):
        registry.register_scoring_model(SPEC)
    configs.clear()
    registry.register_scoring_model(SPEC)
    registry.register_scoring_model(SPEC)
    assert configs == {SPEC.model_type: AttentionFreeConfig}
    assert models == {SPEC.architecture: SPEC.model_target}
    with pytest.raises(ValueError, match="Conflicting scoring model registration"):
        registry.register_scoring_model(replace(SPEC, architecture="Alias"))
    with pytest.raises(ValueError, match="Conflicting scoring model registration"):
        registry.register_scoring_model(replace(SPEC, model_type="another_type"))
    with pytest.raises(ValueError, match="conflicts"):
        registry.scoring_model_for_config(
            engine_config(
                SimpleNamespace(model_type=SPEC.model_type, architectures=["UnknownScorer"])
            )
        )
    config = engine_config()
    config.model_config.hf_config.architectures = ["NativeModel", SPEC.architecture]
    config.model_config.architecture = "NativeModel"
    with pytest.raises(ValueError, match="vLLM selected 'NativeModel'"):
        registry.scoring_model_for_config(config)


@pytest.mark.parametrize("provider", [CUDA_BACKEND, NPU_BACKEND], ids=["cuda", "ascend"])
def test_attention_free_scoring_uses_shared_native_path(
    provider, registrations, token_pooler, engine_args, monkeypatch
):
    def load_scoring_target(target):
        assert target in (SPEC.model_target, SPEC.candidate_selector)
        return registry.load_target(target)

    monkeypatch.setattr(runner_binding, "load_target", load_scoring_target)
    monkeypatch.setattr(loader, "activate_current_backend", lambda: provider)
    registry.register_scoring_model(SPEC)
    config = engine_config()
    config.model_config.architecture = SPEC.architecture
    plan = read_backend_plan(engine_args(config=config).create_engine_config())
    assert plan is not None
    assert plan.required_services == {"runner": None, "scoring": SPEC.model_target}
    assert plan.choices.to_dict()["scoring_capabilities"] == {}
    metadata = SimpleNamespace(
        pooling_params=[
            SimpleNamespace(extra_kwargs={"rows": [3, 1]}),
            SimpleNamespace(extra_kwargs={"rows": [0, 2]}),
        ],
        prompt_lens=Rows([4, 3]),
        get_pooling_cursor=lambda: SimpleNamespace(is_partial_prefill=lambda: False),
    )

    class Runner:
        def _prepare_inputs(self): ...

        def execute_model(self):
            with self._gr_backend_binding.scoring.forward_scope(self):
                outputs = self.model.forward([11, 7, 12, 33, 18, 20, 3])
                assert scoring_batch.get().request_ids == ("b", "a")
            return token_pooler.forward(outputs, metadata)

    install_runner_lifecycle(Runner, plan.choices.to_dict()["runner"], prepare="_prepare_inputs")
    runner = Runner()
    runner.vllm_config = config
    runner.model = AttentionFreeScorer()
    runner.input_batch = SimpleNamespace(req_ids=["b", "a"], get_pooling_metadata=lambda: metadata)
    binding = bind_backend_services(runner)
    validate_worker_readiness(plan, [binding.report()], expected_workers=1)

    token = scheduled_scoring_tokens.set({"a": 3, "b": 4})
    try:
        assert runner.execute_model() == [[23, -3], [8, -7]]
        assert scoring_batch.get() is None
    finally:
        scheduled_scoring_tokens.reset(token)

    config.model_config.enforce_eager = False
    with pytest.raises(ValueError, match="V1 eager pooling"):
        bind_backend_services(SimpleNamespace(vllm_config=config))


def test_capabilities_are_pinned_and_mismatch_prevents_startup(registrations, monkeypatch):
    monkeypatch.setattr(loader, "activate_current_backend", lambda: CUDA_BACKEND)
    registry.register_scoring_model(replace(SPEC, capabilities=("example_capability",)))
    config = engine_config()
    with pytest.raises(ValueError, match="lacks scoring capabilities"):
        admit_backend_plan(config)
    factory = f"{__name__}:fixture_attention_loader"
    monkeypatch.setattr(type(CUDA_BACKEND), "scoring_capabilities", {"example_capability": factory})
    plan = admit_backend_plan(config)
    service = "scoring.example_capability"
    assert plan.required_services[service] == factory

    model = AttentionFreeScorer()
    model.bind_scoring_capabilities = lambda capabilities: setattr(
        model, "capabilities", capabilities
    )
    bound = runner_binding.bind_scoring_services(SimpleNamespace(model=model), plan)
    assert bound.services[service] == factory
    assert set(model.capabilities) == {"example_capability"}

    monkeypatch.setattr(
        type(CUDA_BACKEND), "scoring_capabilities", {"example_capability": factory + "_changed"}
    )
    with pytest.raises(RuntimeError, match="plan mismatch"):
        bind_backend_services(SimpleNamespace(vllm_config=config))
    assert config.additional_config[BACKEND_PLAN_KEY]["fingerprint"] == plan.fingerprint


@pytest.mark.parametrize("provider", [CUDA_BACKEND, NPU_BACKEND], ids=["cuda", "ascend"])
@pytest.mark.parametrize(
    "additional_config",
    [None, {}, {"native_setting": "preserved"}, {"vllm_gr": {"gr": {}}}],
    ids=["omitted", "empty", "native-setting", "explicit-gr"],
)
@pytest.mark.parametrize("split", [False, True], ids=["merged", "split"])
def test_hstu_plan_pins_only_its_scoring_attention(
    registrations, monkeypatch, provider, additional_config, engine_args, split
):
    monkeypatch.setitem(registry._BY_MODEL_TYPE, HSTU_SCORING.model_type, HSTU_SCORING)
    monkeypatch.setitem(registry._BY_ARCHITECTURE, HSTU_SCORING.architecture, HSTU_SCORING)
    monkeypatch.setattr(loader, "activate_current_backend", lambda: provider)
    config = engine_config(
        SimpleNamespace(
            model_type=HSTU_SCORING.model_type, architectures=[HSTU_SCORING.architecture]
        )
    )
    config.model_config.architecture = HSTU_SCORING.architecture
    if split:
        module, name = HSTU_KV_CONNECTOR.split(":")
        config.kv_transfer_config = SimpleNamespace(
            kv_connector_module_path=module,
            kv_connector=name,
            kv_role="kv_both",
            kv_connector_extra_config={"cache_dir": "/tmp/hstu-cache", "cache_version": "v1"},
        )
    args = engine_args(config=config)
    if additional_config is not None:
        args.additional_config = additional_config
    plan = read_backend_plan(args.create_engine_config())
    assert plan is not None
    declared_scoring = plan.request.native.to_dict()["scoring"]
    assert declared_scoring["model_type"] == HSTU_SCORING.model_type
    assert registry.load_target(declared_scoring["candidate_selector"]) is candidate_rows
    if additional_config and "native_setting" in additional_config:
        assert config.additional_config["native_setting"] == "preserved"
        assert BACKEND_PLAN_KEY not in args.additional_config
    assert "attention" not in plan.required_services
    assert (
        plan.required_services[f"scoring.{HSTU_ATTENTION}"]
        == provider.scoring_capabilities[HSTU_ATTENTION]
    )
    assert (f"scoring.{HSTU_PAGED_ATTENTION}" in plan.required_services) is split
    if split:
        assert plan.request.native.to_dict()["scoring_transfer"]["connector"] == HSTU_KV_CONNECTOR


@pytest.mark.parametrize("runner_type", ["generate", "pooling"])
def test_native_models_keep_native_config(engine_args, monkeypatch, runner_type):
    monkeypatch.setattr(
        loader, "activate_current_backend", lambda: pytest.fail("native model activated GR")
    )
    config = engine_config(SimpleNamespace(model_type="qwen3", architectures=["Qwen3ForCausalLM"]))
    config.model_config.architecture = "Qwen3ForCausalLM"
    config.model_config.runner_type = runner_type
    extra = {"native_setting": "preserved"}
    assert engine_args(config=config, additional_config=extra).create_engine_config() is config
    assert config.additional_config is extra
    assert read_backend_plan(config) is None


def test_explicit_beam_keeps_beam_admission(engine_args, monkeypatch):
    monkeypatch.setattr(loader, "activate_current_backend", lambda: CUDA_BACKEND)
    config = engine_config(SimpleNamespace(model_type="qwen3", architectures=["Qwen3ForCausalLM"]))
    config.model_config.runner_type = "generate"
    config.scheduler_config.async_scheduling = True
    args = engine_args(
        config=config,
        additional_config={
            "vllm_gr": {
                "gr": {
                    "beam_width": [32] * 3,
                    "candidate_width": [32] * 3,
                    "constraint_mode": "none",
                }
            }
        },
    )
    plan = read_backend_plan(args.create_engine_config())
    assert plan is not None and plan.request.uses_beam_v1
    assert "scoring" not in plan.request.native.to_dict()


@pytest.mark.parametrize(
    ("runner_type", "attention_backend", "message"),
    [
        ("generate", None, "V1 eager pooling"),
        ("pooling", "CUSTOM", "without Beam services"),
    ],
)
def test_engine_args_rejects_incompatible_scoring_options(
    engine_args, registrations, monkeypatch, runner_type, attention_backend, message
):
    registry.register_scoring_model(SPEC)
    monkeypatch.setattr(loader, "activate_current_backend", lambda: NPU_BACKEND)
    config = engine_config()
    config.model_config.runner_type = runner_type
    with pytest.raises(ValueError, match=message):
        engine_args(config=config, attention_backend=attention_backend).create_engine_config()


def test_pooling_transport_preserves_candidate_positions_and_cancellation(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "vllm.pooling_params", SimpleNamespace(PoolingParams=SimpleNamespace)
    )

    class Engine:
        async def encode(self, prompt, params, request_id):
            assert prompt == {"prompt_token_ids": [1, 2]}
            assert request_id == "request"
            assert params.task == "token_classify" and not params.use_activation
            yield SimpleNamespace(finished=False)
            yield SimpleNamespace(finished=True, outputs=SimpleNamespace(data=Rows([-3, 23])))

    async def rank(engine):
        return await pool_candidate_scores(engine, "request", [1, 2], {"rows": [0, 1]}, (7, 7))

    result = asyncio.run(rank(Engine()))
    assert [(row.candidate_index, row.item_id, row.score) for row in result] == [
        (0, 7, -3),
        (1, 7, 23),
    ]

    class CanceledEngine:
        async def encode(self, *_):
            yield SimpleNamespace(finished=False)
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(rank(CanceledEngine()))
