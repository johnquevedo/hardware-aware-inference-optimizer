from __future__ import annotations

import gc
import os
import statistics
import threading
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import psutil
import torch

from .backends import (
    OnnxRuntimeBackend,
    PyTorchBackend,
    TensorRTBackend,
    build_tensorrt_engine,
)
from .models import ModelBundle
from .schema import TrialConfig, TrialResult
from .transforms import (
    UnsupportedConfiguration,
    apply_pruning,
    apply_quantization,
    export_onnx,
    serialized_size_mib,
)


class RssSampler:
    def __init__(self, interval_s: float = 0.002) -> None:
        self.interval_s = interval_s
        self.peak = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> RssSampler:
        process = psutil.Process(os.getpid())
        self.peak = process.memory_info().rss

        def sample() -> None:
            while not self._stop.is_set():
                self.peak = max(self.peak, process.memory_info().rss)
                self._stop.wait(self.interval_s)

        self._thread = threading.Thread(target=sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)


class GpuProcessMemorySampler:
    """Sample total device memory owned by this process, regardless of runtime."""

    def __init__(self, device_index: int, interval_s: float = 0.01) -> None:
        self.device_index = device_index
        self.interval_s = interval_s
        self.peak_mib = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: str | None = None

    def __enter__(self) -> GpuProcessMemorySampler:
        def sample() -> None:
            try:
                import pynvml

                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
                while not self._stop.is_set():
                    processes = (
                        pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
                        + pynvml.nvmlDeviceGetGraphicsRunningProcesses(handle)
                    )
                    # Container-visible NVML reports host PIDs, while os.getpid()
                    # is namespaced. A Modal function has an exclusive visible
                    # GPU process set, so sum the visible compute allocations.
                    visible_bytes = sum(
                        process.usedGpuMemory or 0
                        for process in processes
                        if process.usedGpuMemory is not None
                    )
                    if visible_bytes:
                        self.peak_mib = max(self.peak_mib, visible_bytes / 2**20)
                    self._stop.wait(self.interval_s)
                pynvml.nvmlShutdown()
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"

        self._thread = threading.Thread(target=sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)


def _batched(inputs: torch.Tensor, batch_size: int) -> list[torch.Tensor]:
    return [inputs[index : index + batch_size] for index in range(0, len(inputs), batch_size)]


def _predictions(backend: object, bundle: ModelBundle, batch_size: int) -> torch.Tensor:
    predictions = []
    for values in _batched(bundle.inputs, batch_size):
        predictions.append(backend(values).argmax(dim=1))  # type: ignore[operator]
    return torch.cat(predictions)


def _macro_f1(predicted: torch.Tensor, labels: torch.Tensor) -> float:
    # Standard macro-F1 over classes present in the ground-truth evaluation set.
    # Predictions outside the subset count as false negatives for the true class.
    classes = torch.unique(labels)
    scores = []
    for label in classes:
        true_positive = int(((predicted == label) & (labels == label)).sum())
        false_positive = int(((predicted == label) & (labels != label)).sum())
        false_negative = int(((predicted != label) & (labels == label)).sum())
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return statistics.mean(scores) if scores else 0.0


def _bootstrap_median_ci(values: list[float], seed: int = 20260725) -> tuple[float, float]:
    if len(values) < 2:
        return (values[0], values[0])
    rng = np.random.default_rng(seed)
    samples = np.asarray(values)
    medians = np.median(rng.choice(samples, size=(2000, len(samples)), replace=True), axis=1)
    return float(np.percentile(medians, 2.5)), float(np.percentile(medians, 97.5))


def evaluate_trial(
    bundle: ModelBundle,
    config: TrialConfig,
    trial_dir: str | Path,
    baseline_accuracy: float = 1.0,
    warmup_iterations: int = 5,
    benchmark_iterations: int = 20,
) -> TrialResult:
    result = TrialResult(model_name=bundle.name, config=config, status="failed")
    path = Path(trial_dir)
    path.mkdir(parents=True, exist_ok=True)
    try:
        if config.batch_size < 1:
            raise ValueError("batch size must be positive")
        if config.device.kind == "cuda" and not torch.cuda.is_available():
            raise UnsupportedConfiguration("CUDA is not available")
        if config.device.cpu_threads:
            torch.set_num_threads(config.device.cpu_threads)

        model = bundle.clone_model()
        model, sparsity = apply_pruning(model, config.pruning)
        result.realized_sparsity = sparsity
        compile_started = time.perf_counter()
        backend, artifact_size, backend_metadata = _make_backend(model, bundle, config, path)
        result.compile_time_s = time.perf_counter() - compile_started
        result.artifact_size_mib = artifact_size
        result.metadata.update(backend_metadata)

        sample = bundle.inputs[: config.batch_size]
        sample_output = None
        for _ in range(warmup_iterations):
            sample_output = backend(sample)
        if config.device.kind == "cuda":
            torch.cuda.synchronize(config.device.index)
            torch.cuda.reset_peak_memory_stats(config.device.index)

        timings: list[float] = []
        batch_timings: list[float] = []
        total_samples = 0
        gpu_context = (
            GpuProcessMemorySampler(config.device.index)
            if config.device.kind == "cuda"
            else nullcontext(None)
        )
        with RssSampler() as rss, gpu_context as gpu_memory:
            for _ in range(benchmark_iterations):
                start = time.perf_counter()
                if config.device.kind == "cuda":
                    event_start = torch.cuda.Event(enable_timing=True)
                    event_end = torch.cuda.Event(enable_timing=True)
                    event_start.record()
                sample_output = backend(sample)
                if config.device.kind == "cuda":
                    event_end.record()
                    torch.cuda.synchronize(config.device.index)
                    result.metadata.setdefault("cuda_event_timings_ms", []).append(
                        event_start.elapsed_time(event_end)
                    )
                duration = time.perf_counter() - start
                batch_timings.append(duration * 1000)
                timings.append(duration * 1000 / len(sample))
                total_samples += len(sample)

        predicted = _predictions(backend, bundle, config.batch_size)
        result.accuracy = float((predicted == bundle.labels).float().mean())
        result.macro_f1 = _macro_f1(predicted, bundle.labels)
        result.quality_loss_pct = max(0.0, baseline_accuracy - result.accuracy) * 100
        result.timings_ms = timings
        result.batch_timings_ms = batch_timings
        result.p50_latency_ms = statistics.median(timings)
        result.latency_ci95_ms = _bootstrap_median_ci(timings)
        result.p95_batch_latency_ms = float(np.percentile(batch_timings, 95))
        total_seconds = sum(timings) / 1000 * config.batch_size
        result.throughput_samples_s = total_samples / total_seconds
        result.process_peak_rss_mib = rss.peak / 2**20
        result.metadata["process_peak_rss_mib"] = result.process_peak_rss_mib
        if config.device.kind == "cuda":
            torch_peak = torch.cuda.max_memory_allocated(config.device.index) / 2**20
            result.metadata["torch_peak_allocated_mib"] = torch_peak
            if gpu_memory and gpu_memory.peak_mib > 0:
                result.peak_gpu_memory_mib = gpu_memory.peak_mib
                result.metadata["gpu_memory_measurement"] = "NVML process usedGpuMemory"
            else:
                result.peak_gpu_memory_mib = torch_peak
                result.metadata["gpu_memory_measurement"] = "PyTorch allocator fallback"
                if gpu_memory and gpu_memory.error:
                    result.metadata["gpu_memory_sampler_error"] = gpu_memory.error
            result.peak_memory_mib = result.peak_gpu_memory_mib
        else:
            if sample_output is None:
                sample_output = backend(sample)
            live_io_mib = (
                sample.numel() * sample.element_size() + sample_output.numel() * sample_output.element_size()
            ) / 2**20
            result.metadata["live_io_mib"] = live_io_mib
            # Portable lower bound for the resident model working set. Process RSS
            # remains diagnostic because allocator and imported-runtime caches make
            # cross-trial RSS comparisons unstable in a long-lived worker.
            result.peak_memory_mib = (result.artifact_size_mib or 0.0) + live_io_mib
        result.status = "success"
    except UnsupportedConfiguration as exc:
        result.status = "unsupported"
        result.reason = str(exc)
    except Exception as exc:
        result.status = "failed"
        result.reason = f"{type(exc).__name__}: {exc}"
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return result


def _make_backend(
    model: torch.nn.Module,
    bundle: ModelBundle,
    config: TrialConfig,
    path: Path,
) -> tuple[object, float, dict[str, object]]:
    metadata: dict[str, object] = {}
    if config.runtime == "pytorch":
        model = apply_quantization(model, config.quantization, config.device.kind)
        if config.quantization == "dynamic_int8":
            metadata["deployable"] = False
            metadata["deployment_reason"] = (
                "TorchAO dynamic INT8 tensors are not portable through TorchScript "
                "or torch.save; use an ONNX Runtime INT8 candidate for export"
            )
        device = torch.device(config.device.torch_name)
        if config.compilation == "inductor":
            model = torch.compile(model, backend="inductor", mode="reduce-overhead")
        backend = PyTorchBackend(model, device)
        return backend, serialized_size_mib(model), metadata

    if config.compilation != "eager":
        raise UnsupportedConfiguration("torch.compile applies only to the PyTorch runtime")
    if config.quantization == "fp16" and config.runtime == "onnxruntime":
        raise UnsupportedConfiguration("ONNX Runtime FP16 graph conversion is not implemented")
    export_sample = bundle.inputs[: config.batch_size]
    if config.runtime == "tensorrt" and config.quantization == "fp16":
        # TensorRT 11 is strongly typed and removed the --fp16 builder flag.
        # Export an explicitly FP16 ONNX graph instead.
        model = apply_quantization(model, "fp16", config.device.kind).cpu()
        export_sample = export_sample.half()
    onnx_path = export_onnx(model, export_sample, path / "model.onnx")
    if config.quantization == "dynamic_int8":
        if config.device.kind != "cpu":
            raise UnsupportedConfiguration("ONNX dynamic INT8 is CPU-only")
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantized = path / "model.int8.onnx"
        quantize_dynamic(onnx_path, quantized, weight_type=QuantType.QInt8)
        onnx_path = quantized
    artifact_size = onnx_path.stat().st_size / 2**20

    if config.runtime == "onnxruntime":
        backend = OnnxRuntimeBackend(onnx_path, config.device.kind, config.device.cpu_threads)
        metadata["onnxruntime_providers"] = backend.providers
        return (
            backend,
            artifact_size,
            metadata,
        )
    if config.runtime == "tensorrt":
        if config.device.kind != "cuda":
            raise UnsupportedConfiguration("TensorRT requires a CUDA target")
        engine_path = path / "model.engine"
        metadata.update(
            build_tensorrt_engine(
                onnx_path,
                engine_path,
                tuple(bundle.inputs[: config.batch_size].shape),
                max_batch_size=max(config.batch_size, 32),
                fp16=config.quantization == "fp16",
            )
        )
        backend = TensorRTBackend(engine_path, config.device.index)
        metadata["tensorrt_version"] = backend.version
        return backend, engine_path.stat().st_size / 2**20, metadata
    raise UnsupportedConfiguration(f"unknown runtime {config.runtime}")
