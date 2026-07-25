# Real-Model Evidence Report

## Status

**CPU and corrected NVIDIA T4 evidence complete.**

Google Cloud remained unprovisioned because its GPU quota was zero. Accelerator
validation ran in an ephemeral Modal T4 function. The corrected run completed
60/60 trials with real CUDA, ONNX Runtime CUDA, and TensorRT execution. Both Modal
apps are stopped, zero containers and volumes remain, and total metered list-price
cost was USD $0.84501807.

Run date: 2026-07-25. Physical target: one Apple Silicon CPU with four PyTorch
intra-op threads. Models and official weights:

- ResNet-18 / `ResNet18_Weights.IMAGENET1K_V1`
- MobileNetV3-Small / `MobileNet_V3_Small_Weights.IMAGENET1K_V1`
- EfficientNet-B0 / `EfficientNet_B0_Weights.IMAGENET1K_V1`

Datasets: deterministic 256-image samples from the public Imagenette and Imagewoof
validation splits. Dataset archive hashes, model-state hashes, selection seed, and
selected-file hash are in each `provenance.json`.

## Validation outcome

- 54 successful configuration trials
- 0 failed trials
- 0 unsupported CPU trials
- 12 TorchAO INT8 trials explicitly marked benchmark-valid but non-deployable
- All three selected service bundles loaded and returned predictions
- 10 warmups and 50 measured iterations per configuration

## Task quality

| Model | Dataset | Top-1 accuracy | Macro-F1 |
|---|---|---:|---:|
| ResNet-18 | Imagenette | 65.625% | 0.7748 |
| MobileNetV3-Small | Imagenette | 64.063% | 0.7569 |
| EfficientNet-B0 | Imagewoof | 69.531% | 0.7909 |

Quality is measured against real labels. Macro-F1 is averaged over ground-truth
classes in the evaluation subset.

## Batch-one latency

Only batch-one candidates are compared with the eager FP32 batch-one baseline.

| Model | Baseline | Best deployable batch-one | Baseline p50 | Best p50 | Best 95% CI |
|---|---|---|---:|---:|---:|
| ResNet-18 | PyTorch eager FP32 | PyTorch eager FP32 | 6.365 ms | 6.365 ms | [6.350, 6.435] ms |
| MobileNetV3-Small | PyTorch eager FP32 | ONNX Runtime FP32 | 37.891 ms | 1.459 ms | [1.397, 1.466] ms |
| EfficientNet-B0 | PyTorch eager FP32 | ONNX Runtime FP32 | 110.174 ms | 7.085 ms | [7.044, 7.217] ms |

Median batch-one latency reduction across these three CPU pairs: **93.569%**.

## NVIDIA T4 batch-one latency

Corrected run: `modal-t4-20260725T2200Z`. Every configuration used 10 warmups and
50 measurements.

| Model | Baseline p50 | Best deployable batch-one | Best p50 | Best 95% CI | Reduction |
|---|---:|---|---:|---:|---:|
| ResNet-18 | 4.299 ms | TensorRT FP16 | 1.692 ms | [1.673, 1.716] ms | 60.647% |
| MobileNetV3-Small | 7.895 ms | TensorRT FP16 | 1.445 ms | [1.421, 1.473] ms | 81.695% |
| EfficientNet-B0 | 11.443 ms | TensorRT FP16, 10% pruning | 2.570 ms | [2.545, 2.605] ms | 77.537% |

All selected GPU configurations matched or improved top-1 accuracy; recorded
quality loss is 0.0 percentage points.

## Throughput under p95 constraint

Throughput was optimized separately with a 100 ms batch p95 constraint:

| Model | Selected runtime / batch | Throughput | Batch p95 |
|---|---|---:|---:|
| ResNet-18 | PyTorch / 8 | 171.48 samples/s | 47.56 ms |
| MobileNetV3-Small | ONNX Runtime / 1 | 693.26 samples/s | 1.56 ms |
| EfficientNet-B0 | ONNX Runtime / 1 | 139.49 samples/s | 9.12 ms |

T4 throughput was also optimized separately under the same 100 ms constraint:

| Model | Selected runtime / batch | Throughput | Batch p95 |
|---|---|---:|---:|
| ResNet-18 | TensorRT FP16 / 8 | 2,071.27 samples/s | 4.44 ms |
| MobileNetV3-Small | TensorRT FP16, 10% pruning / 8 | 3,170.62 samples/s | 2.85 ms |
| EfficientNet-B0 | TensorRT FP16 / 8 | 1,592.50 samples/s | 6.07 ms |

## Memory reporting

Artifact size, sampled process peak RSS, and NVML process GPU memory are stored as
separate fields. CPU RSS and GPU memory are not merged into one percentage. The
selected latency configurations yield a median **20.987% deployable artifact-size
reduction**, but they do not establish a positive cross-target runtime-memory
reduction. The original resume memory phrase therefore remains unsupported.

## Combined result

Across 3 real pretrained models and 2 physical targets:

- median batch-one latency reduction: **79.616%**;
- median deployable artifact-size reduction: **20.987%**;
- maximum selected task-quality loss: **0.0 percentage points**.

## Evidence

- `benchmarks/real-cpu/summary-cpu.json`
- `benchmarks/real-cpu/*/trials.jsonl`
- `benchmarks/real-cpu/*/environment.json`
- `benchmarks/real-cpu/*/provenance.json`
- `benchmarks/real-cpu/*/pareto.json`
- `benchmarks/real-cpu/*/recommendation.json`
- `benchmarks/real-cpu/*/service/manifest.json`
- `benchmarks/modal-t4-20260725T2200Z/`
- `benchmarks/final-evidence.json`
- `benchmarks/gpu-cost-and-termination.json`

The summaries contain SHA-256 digests for every raw trial file. The corrected
archive SHA-256 is
`db58f9a8689d0b45d598d90a15f00508b914933ef25fce3cff7c513070f95740`.
