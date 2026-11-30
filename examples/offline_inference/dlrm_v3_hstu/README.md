# MLCommons DLRM-v3 HSTU

This model uses one CUDA device, V1 eager execution, and native pooling
with complete requests. Its registry entry is `dlrm_v3_hstu` /
`DLRMv3HSTUForRanking`. Attention runs inside the reference transducer.
The adapter places scalar candidate scores at the tail of each scheduled
request so the shared token pooler can select them.

Use the MLCommons `recommendation/dlrm_v3` source at
[`824914b3`](https://github.com/mlcommons/inference/tree/824914b306f62669d9de67d8c468f2f4cb6be0b7/recommendation/dlrm_v3).
Add that directory to `PYTHONPATH` alongside the installed vLLM-GR checkout.
The CUDA environment needs TorchRec, FBGEMM and the reference transducer
dependencies compatible with its PyTorch and CUDA ABI. The benchmark's
requirements describe its own image. Keep the vLLM-GR runtime version pins
when preparing a compatible image.

## Random-weight smoke

```bash
export VLLM_USE_V2_MODEL_RUNNER=0
python examples/offline_inference/dlrm_v3_hstu/rank_candidates.py \
  --model examples/offline_inference/dlrm_v3_hstu/dummy_model --load-format dummy
```

Each request carries user context, history columns, and candidate columns.
The front end sends one scheduler placeholder for the context and one per
history or candidate row. The model builds two KJTs in scheduled order.
Sparse lookup generates only the queried rows using the table name,
row ID, fixed seed, and `shake256-uniform-v1`. Historical and candidate
item features share the same logical table and vector for a given ID.
The lookup clamps IDs to table bounds and returns FP16 vectors. The
reference dense stage receives BF16 embeddings.

## Real dense weights

Run the converter on `non_sparse.ckpt` from the trusted MLCommons artifact.
It exports `config.json`, `model.safetensors` and `dense_manifest.json`.
Only the dense state is exported. A trusted legacy checkpoint that
requires custom pickle objects can be exported with `--trusted-pickle`.

```bash
python tools/convert_dlrm_v3_hstu.py /path/to/non_sparse.ckpt /path/to/export
python examples/offline_inference/dlrm_v3_hstu/rank_candidates.py \
  --model /path/to/export --check-reference
```

The shared sparse vectors and identical dense checkpoint are used for
the direct reference and native-pooling comparison. The CLI covers a
variable-length batch and duplicate candidates. For CI, run
`tests/e2e/test_dlrm_v3_hstu_st.py` with the reference dependencies and
set `VLLM_GR_TEST_DLRM_V3_MODEL` to enable the converted-checkpoint case.
Random sparse embeddings change the model's benchmark accuracy.
Ascend and DLRM-v3 PD separation remain separate validation milestones.

## Validation status

The Windows source checkout passed 98 host tests with 3 skips. Both
CUDA test cases stopped before model startup because vLLM was absent.
The local GTX 1060 cannot run the configured native BF16 CUDA path.
The real checkpoint export, startup and numerical parity remain pending.

On the target CUDA environment with native BF16 support, run both cases
with the converted checkpoint available.

```bash
VLLM_GR_TEST_DLRM_V3_MODEL=/path/to/export \
  python -m pytest -q tests/e2e/test_dlrm_v3_hstu_st.py
```
