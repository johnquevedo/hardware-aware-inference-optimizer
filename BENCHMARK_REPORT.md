# Superseded Development Benchmark Report

> **Not resume-safe.** This synthetic-fixture benchmark is retained for development
> provenance only. It compared batched per-item latency with a batch-one baseline,
> measured behavioral agreement rather than task quality, and treated CPU thread
> settings as hardware configurations.

## Result

On 2026-07-25, the full local matrix measured:

- **91.0321%** median reduction in p50 per-request latency;
- **67.8181%** median reduction in CPU model working-set memory;
- **0.0 percentage-point** maximum behavioral-agreement loss;
- **3** model fixtures (`tiny_mlp`, `tiny_cnn`, `residual_mlp`);
- **2** executed hardware configurations (Apple Silicon CPU with 1 and 4
  intra-op threads).

These numbers must not appear in the resume entry.

## Method

For each model/thread pair, the optimizer established an eager FP32 PyTorch,
batch-1 baseline. It searched:

- PyTorch and ONNX Runtime;
- FP32 and dynamic INT8;
- 0% and 25% global L1 unstructured pruning;
- batch sizes 1, 4, and 16;
- eager and PyTorch Inductor compilation.

Each result used five untimed warmups and 20 timed iterations. Quality is agreement
with the deterministic FP32 fixture labels. Per-request latency is batch wall time
divided by batch size; throughput is samples divided by timed wall duration. CPU
model working set is the measured artifact plus maximum live input/output tensors.
Peak process RSS is retained separately in trial metadata.

Recommendations came only from the quality-constrained Pareto frontier and used the
documented deterministic weighted-knee policy.

## Reproduction

```bash
UV_CACHE_DIR=.uv-cache uv sync --python 3.12 --extra dev
.venv/bin/pytest -q
.venv/bin/hwopt benchmark \
  --output benchmarks/local --thread-counts 1 4 --no-ray
```

Primary evidence:

- `benchmarks/local/resume_metrics.json`
- `benchmarks/local/*/environment.json`
- `benchmarks/local/*/trials.jsonl`
- `benchmarks/local/*/pareto.json`
- `benchmarks/local/*/recommendation.json`
- `benchmarks/local/*/service/manifest.json`

## Interpretation

Most latency improvement comes from batching, so 91.0% is a per-request latency
result under batch availability, not an online batch-1 claim. The working-set
reduction is a portable model-footprint measure, not whole-process RSS. The fixture
quality metric is model-behavior preservation, not application accuracy.

CUDA and TensorRT code paths are implemented but were not executable on this Apple
Silicon host. They remain excluded from the resume numbers and marked
`blocked-by-hardware` in the evidence ledger. The NVIDIA container workflow is the
required next validation step before claiming measured GPU acceleration.
