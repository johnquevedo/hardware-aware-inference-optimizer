# Recruiting Specification

## Target resume claim

> **Python, PyTorch, CUDA, ONNX, TensorRT, Ray**
>
> - Built a system that automatically selects quantization, pruning, compilation,
>   batching, and runtime configurations for a model, evaluation set, and target
>   device.
> - Implemented multi-objective optimization across accuracy, latency, throughput,
>   and memory, then exported the best configuration as a deployable inference
>   service.
> - Reduced batch-one median latency by **[X]%** and peak device memory by
>   **[Y]%** while limiting task-quality loss to **[Z] percentage points** across
>   **[N] real pretrained models** and **[N] physical hardware targets**.

This exact third bullet remains unsupported because the corrected matrix did not
establish a positive, apples-to-apples cross-target memory reduction. Brackets
are not replaced selectively. The evidence-supported alternative is:

> Reduced median batch-one latency by **79.6%** and deployable artifact size by
> **21.0%** while limiting task-quality loss to **0.0 percentage points** across
> **3 real pretrained models** and **2 physical hardware targets**.

The earlier 91.0%/67.8% synthetic-fixture result remains development-only.

## Hiring signal

The project should give an ML systems or inference-platform interviewer evidence
that the candidate can:

1. Turn an ambiguous deployment objective into explicit quality and resource
   constraints.
2. Detect device capabilities instead of assuming that an optimization is useful.
3. Search a mixed configuration space and make a defensible Pareto trade-off.
4. Measure warm inference correctly and preserve raw trial evidence.
5. Export an independently loadable artifact with a health endpoint and inference
   contract.
6. Treat optional accelerators honestly: unsupported CUDA/TensorRT trials are
   recorded, not silently replaced by CPU work.

## User needs

### Primary user: inference engineer

- Supplies a PyTorch model, representative evaluation tensors and labels, and a
  quality metric.
- Declares a target device and a maximum acceptable quality loss.
- Wants a ranked Pareto set, a recommended configuration, and the raw evidence
  needed to reproduce the decision.
- Needs failed and unsupported configurations to be visible.

### Secondary user: application engineer

- Receives a self-contained service bundle.
- Can start it without importing the optimizer.
- Can inspect `/health`, send JSON batches to `/predict`, and see the exact
  optimization manifest used to build the artifact.

### Reviewer/recruiter

- Can run a smoke benchmark locally.
- Can trace each resume statement to source, test, or benchmark evidence.
- Can distinguish implemented capability from hardware-validated capability.

## Functional acceptance criteria

| Area | Acceptance criterion |
|---|---|
| Inputs | Python API and CLI accept a model bundle, evaluation set, device target, search budget, and quality-loss constraint. |
| Device discovery | Records CPU architecture/core count and, when available, CUDA device name, compute capability, and memory. |
| Quantization | Executes a real PyTorch dynamic INT8 or ONNX Runtime INT8 transformation; incompatible trials are rejected with a reason. |
| Pruning | Uses PyTorch pruning parametrizations, makes masks permanent, records realized sparsity, and re-evaluates quality. |
| Compilation | Benchmarks eager and `torch.compile` modes after separate warmup; compilation time is reported separately. |
| Batching | Searches at least two batch sizes and reports per-request latency and sample throughput. |
| ONNX | Exports a real ONNX graph, validates it, and runs it with ONNX Runtime. |
| CUDA | Uses CUDA execution, synchronization, CUDA events, and NVML process-level peak GPU memory. |
| TensorRT | Builds a serialized engine from ONNX with `trtexec` and runs inference through TensorRT Python bindings. |
| Ray | Uses Ray tasks to execute independent trials and returns structured trial records. |
| Optimization | Computes the non-dominated set over quality, p50 latency, throughput, and peak memory, then selects a constrained recommendation deterministically. |
| Export | Writes an artifact, manifest, JSON schema, requirements, and FastAPI service; a fresh process can load it and infer. |
| Evidence | Raw environment, trial, Pareto, recommendation, and resume-metric JSON are immutable outputs of a run. |

## Non-functional acceptance criteria

- Deterministic synthetic fixtures and seeded transforms.
- No network dependency during normal optimization.
- Unit tests run without a GPU; accelerator tests skip with explicit reasons.
- No external deployment, publication, telemetry, or user claims.
- Benchmark reports include software versions, timestamp, warmup/iteration counts,
  device identity, and failures.
- A percentage is never copied into the resume claim unless computed from raw
  successful trial records.

## Metric definitions

- **Quality**: task accuracy over the supplied evaluation labels.
- **Quality loss (%)**: `(baseline_accuracy - candidate_accuracy) * 100`; percentage
  points, clamped at zero for improvements.
- **p50 latency (ms/request)**: median wall-clock batch duration divided by batch
  size. CUDA trials synchronize around timed regions and additionally retain CUDA
  event time.
- **Throughput (samples/s)**: total evaluated samples divided by total timed
  inference duration.
- **Peak memory (MiB)**:
  - CUDA: peak visible process GPU memory sampled through NVML during timed inference.
  - CPU: portable model working-set lower bound: measured model artifact bytes plus
    the maximum live input/output tensor bytes for the selected batch. Peak process
    RSS is retained as diagnostic metadata but excluded from comparisons because
    allocator and imported-runtime caches make sequential RSS unstable.
- **Resume latency reduction**: median, across eligible real model/physical-target
  pairs, of batch-one p50 against the matching eager FP32 batch-one baseline.
- **Batching result**: reported separately as maximum throughput whose batch p95
  satisfies an explicit latency bound.

## Guardrails

- A pruned dense tensor is not claimed to accelerate hardware merely because it
  contains zeros.
- Artifact size is not mislabeled as runtime memory.
- Warmup and compile time are excluded from steady-state latency but reported.
- CPU, CUDA, and TensorRT numbers are never merged without retaining device labels.
- Hardware configurations count only distinct, actually executed device/runtime
  capability records.
