from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Runtime = Literal["pytorch", "onnxruntime", "tensorrt"]
Quantization = Literal["none", "dynamic_int8", "fp16"]
Compilation = Literal["eager", "inductor"]
Status = Literal["success", "unsupported", "failed"]


@dataclass(frozen=True)
class DeviceTarget:
    kind: Literal["cpu", "cuda"] = "cpu"
    index: int = 0
    cpu_threads: int | None = None

    @property
    def torch_name(self) -> str:
        return "cpu" if self.kind == "cpu" else f"cuda:{self.index}"


@dataclass(frozen=True)
class TrialConfig:
    runtime: Runtime = "pytorch"
    quantization: Quantization = "none"
    pruning: float = 0.0
    compilation: Compilation = "eager"
    batch_size: int = 1
    device: DeviceTarget = field(default_factory=DeviceTarget)

    @property
    def key(self) -> str:
        threads = self.device.cpu_threads or 0
        return (
            f"{self.runtime}-{self.quantization}-p{self.pruning:g}-"
            f"{self.compilation}-b{self.batch_size}-{self.device.kind}{self.device.index}-t{threads}"
        )


@dataclass
class OptimizationRequest:
    model_name: str
    output_dir: str
    max_quality_loss_pct: float = 1.0
    warmup_iterations: int = 5
    benchmark_iterations: int = 20
    use_ray: bool = True


@dataclass
class TrialResult:
    model_name: str
    config: TrialConfig
    status: Status
    accuracy: float | None = None
    macro_f1: float | None = None
    quality_loss_pct: float | None = None
    p50_latency_ms: float | None = None
    latency_ci95_ms: tuple[float, float] | None = None
    p95_batch_latency_ms: float | None = None
    throughput_samples_s: float | None = None
    peak_memory_mib: float | None = None
    process_peak_rss_mib: float | None = None
    peak_gpu_memory_mib: float | None = None
    artifact_size_mib: float | None = None
    compile_time_s: float | None = None
    realized_sparsity: float | None = None
    reason: str | None = None
    timings_ms: list[float] = field(default_factory=list)
    batch_timings_ms: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
