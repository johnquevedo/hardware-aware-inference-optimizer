# Evidence Ledger

Status values: **planned**, **implemented**, **tested**, **benchmarked**, or
**blocked-by-hardware**. This ledger is updated as evidence is produced.

| Resume claim / technology | Required evidence | Evidence location | Status |
|---|---|---|---|
| Python system | Typed package, CLI, deterministic configuration serialization | `src/hwopt/`, 12 passing tests | tested |
| PyTorch model optimization | Real model transforms and inference trials | `benchmarks/real-cpu/`, `benchmarks/modal-t4-20260725T2200Z/` | benchmarked |
| Quantization selection | INT8 transform, artifact, quality and performance result | `tests/test_transforms.py`, benchmark trial JSON | benchmarked |
| Pruning selection | Permanent masks, measured sparsity, quality result | `tests/test_transforms.py`, benchmark trial JSON | benchmarked |
| Compilation selection | Eager vs `torch.compile` successful trials | CPU trial JSON | benchmarked |
| Batching selection | Batch-one latency and constrained batch-eight throughput | real-model trial JSON | benchmarked |
| ONNX | Checked model and ONNX Runtime inference parity | `tests/test_onnx.py`, exported `.onnx` files | benchmarked |
| CUDA | CUDA events, synchronization and NVML process memory on a Tesla T4 | corrected GPU trial JSON and environment files | benchmarked |
| TensorRT | `trtexec` engine build and real inference benchmark | 24/24 corrected TensorRT trials | benchmarked |
| Ray | Independent trials plus parallel public-dataset hashing | `tests/test_ray_runner.py`, corrected `ray-evidence.json` | benchmarked |
| Multi-objective optimization | Pareto correctness and deterministic constrained selection | `tests/test_pareto.py`, `pareto.json` | benchmarked |
| Deployable inference service | Health and prediction tests from export bundle | `tests/test_service_export.py`, bundle manifests | tested |
| Accuracy/latency/throughput/artifact claim | Raw samples, aggregation script and generated final metrics | `benchmarks/final-evidence.json` | benchmarked |
| Positive cross-target memory reduction | Device-specific RSS and GPU-memory comparison | `benchmarks/final-evidence.json` | unsupported |
| External users | Written approval plus verifiable usage evidence | none | not claimed |
| External deployment/publication | Written approval plus deployment record | none | not authorized |

## Research basis (official sources, accessed 2026-07-25)

- PyTorch `torch.compile` documents Inductor as the default backend and describes
  dynamic-shape specialization and recompilation behavior:
  <https://docs.pytorch.org/docs/stable/generated/torch.compile.html>
- PyTorch's pruning tutorial documents `torch.nn.utils.prune` masks and permanent
  parameter removal:
  <https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html>
- TorchAO documents current dynamic INT8 activation/weight quantization through
  `quantize_` and `Int8DynamicActivationInt8WeightConfig`:
  <https://docs.pytorch.org/ao/stable/api_reference/generated/torchao.quantization.Int8DynamicActivationInt8WeightConfig.html>
- ONNX Runtime recommends evaluating quantization choice by model type and hardware,
  and warns that quantization can regress performance on unsupported hardware:
  <https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html>
- ONNX Runtime Execution Providers partition graphs for hardware-specific
  acceleration:
  <https://onnxruntime.ai/docs/execution-providers/>
- NVIDIA recommends `trtexec` for end-to-end TensorRT benchmarking and documents
  dynamic-shape optimization profiles:
  <https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html>
- Ray Tune's function API runs trial functions in Ray actor processes and returns a
  result grid:
  <https://docs.ray.io/en/latest/tune/key-concepts.html>

## Evidence rules

1. A passing mocked test proves orchestration only, never accelerator execution.
2. Skipped trials remain in results with `status` and `reason`.
3. Generated resume metrics must carry a SHA-256 digest of the raw trial file.
4. Only successful trials with the requested runtime count toward model or hardware
   totals.
5. This file must link the final generated benchmark run before bracket replacement.

## Superseded synthetic development result

**Ineligible for resume use.** Run date: 2026-07-25. Host: Apple Silicon arm64,
CPU-only. Search matrix: three
deterministic model fixtures, CPU thread targets 1 and 4, PyTorch and ONNX Runtime,
FP32 and dynamic INT8, pruning 0% and 25%, batch sizes 1/4/16, and eager/Inductor.
Each steady-state result used five warmups and 20 measured iterations.

- Median per-request latency reduction: **91.0321%**
- Median model working-set reduction: **67.8181%**
- Maximum behavioral-agreement loss among recommendations: **0.0 percentage points**
- Models: **3**
- Executed hardware configurations: **2**

The aggregate file contains SHA-256 digests for all six raw `trials.jsonl` files.
See `BENCHMARK_REPORT.md` for the reasons these values were withdrawn.

## Real-model CPU evidence

Run date: 2026-07-25. One physical Apple Silicon CPU target, three pretrained
torchvision models, 256 deterministic validation images per model, Imagenette and
Imagewoof public datasets, 10 warmups, and 50 measured iterations.

- 54/54 configuration trials succeeded.
- Metrics include top-1 accuracy, macro-F1, raw timings, p50 bootstrap 95%
  intervals, p95 batch latency, throughput, artifact size, and process RSS.
- Batch-one latency selection is separate from throughput selection under a 100 ms
  p95 batch-latency constraint.
- Evidence: `benchmarks/real-cpu/`

This CPU run is one half of the final two-target evidence matrix.

## NVIDIA validation

Corrected Modal run `modal-t4-20260725T2200Z` executed on 2026-07-25:

- Tesla T4, CUDA 13.3, ONNX Runtime GPU 1.26.0, TensorRT 11.0.0.114;
- 60/60 trials succeeded: 24 PyTorch, 12 ONNX Runtime CUDA, 24 TensorRT;
- all ONNX Runtime trials recorded `CUDAExecutionProvider`;
- all trials retained artifact size, process RSS, and NVML peak GPU memory;
- evidence archive SHA-256:
  `db58f9a8689d0b45d598d90a15f00508b914933ef25fce3cff7c513070f95740`.

The first Modal pass is retained as a failed/unsupported development record:
ONNX Runtime fell back to CPU, TensorRT 11 rejected the removed `--fp16` flag,
and NVML PID namespacing required a sampler fix. It is excluded from final metrics.

Total metered list-price cost for both passes was **USD $0.84501807**, below the
USD $5 cap. Both apps are stopped with zero tasks, the running-container list is
empty, and the temporary volume was deleted after verified retrieval.

## Final combined result

- Median batch-one latency reduction: **79.616%**
- Median deployable artifact-size reduction: **20.987%**
- Maximum selected task-quality loss: **0.0 percentage points**
- Models: **3**
- Physical hardware configurations: **2**

No positive cross-target memory-reduction percentage is claimed. Process RSS and
peak GPU memory remain separate in the evidence.
