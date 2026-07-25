from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from .device import discover_environment
from .evaluator import evaluate_trial
from .models import ModelBundle
from .pareto import pareto_front, select_recommendation
from .schema import DeviceTarget, OptimizationRequest, TrialConfig, TrialResult


def default_search_space(device: DeviceTarget, smoke: bool = False) -> list[TrialConfig]:
    batches = [1, 8] if smoke else [1, 4, 16]
    pruning = [0.0] if smoke else [0.0, 0.25]
    configs: list[TrialConfig] = []
    for runtime in ("pytorch", "onnxruntime"):
        for quantization in ("none", "dynamic_int8"):
            for amount in pruning:
                for batch in batches:
                    configs.append(
                        TrialConfig(
                            runtime=runtime,
                            quantization=quantization,
                            pruning=amount,
                            batch_size=batch,
                            device=device,
                        )
                    )
    for batch in batches:
        configs.append(
            TrialConfig(runtime="pytorch", compilation="inductor", batch_size=batch, device=device)
        )
    if device.kind == "cuda":
        for batch in batches:
            configs.append(
                TrialConfig(
                    runtime="pytorch",
                    quantization="fp16",
                    batch_size=batch,
                    device=device,
                )
            )
            configs.append(
                TrialConfig(
                    runtime="tensorrt",
                    quantization="fp16",
                    batch_size=batch,
                    device=device,
                )
            )
    return configs


def run_search(
    bundle: ModelBundle,
    request: OptimizationRequest,
    configs: list[TrialConfig],
) -> tuple[list[TrialResult], TrialResult]:
    output = Path(request.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _write_json(
        output / "environment.json",
        {
            "created_at": datetime.now(UTC).isoformat(),
            "request": asdict(request),
            "environment": discover_environment(),
        },
    )
    baseline_config = TrialConfig(
        runtime="pytorch",
        batch_size=1,
        device=configs[0].device if configs else DeviceTarget(),
    )
    baseline = evaluate_trial(
        bundle,
        baseline_config,
        output / "trials" / f"baseline-{baseline_config.key}",
        warmup_iterations=request.warmup_iterations,
        benchmark_iterations=request.benchmark_iterations,
    )
    if baseline.status != "success" or baseline.accuracy is None:
        raise RuntimeError(f"baseline failed: {baseline.reason}")
    baseline.quality_loss_pct = 0.0

    if request.use_ray:
        results = _run_with_ray(bundle, configs, request, baseline.accuracy)
    else:
        results = [
            evaluate_trial(
                bundle,
                config,
                output / "trials" / config.key,
                baseline_accuracy=baseline.accuracy,
                warmup_iterations=request.warmup_iterations,
                benchmark_iterations=request.benchmark_iterations,
            )
            for config in configs
        ]
    # Preserve a single canonical baseline, avoiding duplicate baseline search records.
    results = [baseline, *[result for result in results if result.config != baseline_config]]
    front = pareto_front(results)
    recommendation = select_recommendation(results, request.max_quality_loss_pct)
    with (output / "trials.jsonl").open("w") as handle:
        for result in results:
            handle.write(json.dumps(result.to_dict(), sort_keys=True) + "\n")
    _write_json(output / "pareto.json", [result.to_dict() for result in front])
    _write_json(output / "recommendation.json", recommendation.to_dict())
    return results, recommendation


def _run_with_ray(
    bundle: ModelBundle,
    configs: list[TrialConfig],
    request: OptimizationRequest,
    baseline_accuracy: float,
) -> list[TrialResult]:
    try:
        import ray
    except ImportError as exc:
        raise RuntimeError("Ray requested but not installed") from exc
    ray.init(ignore_reinit_error=True, include_dashboard=False, log_to_driver=False)

    def task(config: TrialConfig) -> TrialResult:
        return evaluate_trial(
            bundle,
            config,
            Path(request.output_dir) / "trials" / config.key,
            baseline_accuracy=baseline_accuracy,
            warmup_iterations=request.warmup_iterations,
            benchmark_iterations=request.benchmark_iterations,
        )

    references = []
    for config in configs:
        resources = {"num_cpus": config.device.cpu_threads or 1}
        if config.device.kind == "cuda":
            resources["num_gpus"] = 1
        references.append(ray.remote(**resources)(task).remote(config))
    results = ray.get(references)
    ray.shutdown()
    return results


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
