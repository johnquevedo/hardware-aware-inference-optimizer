from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .data import prepare_public_datasets
from .exporter import export_service
from .metrics import aggregate_resume_metrics
from .models import BUILTIN_MODELS, builtin_model
from .real_metrics import combine_hardware_summaries, summarize_real_runs
from .real_models import REAL_MODEL_SPECS, load_real_bundle, write_provenance
from .schema import DeviceTarget, OptimizationRequest, TrialConfig
from .search import default_search_space, run_search


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hwopt")
    subparsers = parser.add_subparsers(dest="command", required=True)

    optimize = subparsers.add_parser("optimize", help="search and export one built-in model")
    optimize.add_argument("--model", choices=BUILTIN_MODELS, required=True)
    optimize.add_argument("--output", type=Path, required=True)
    optimize.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    optimize.add_argument("--cpu-threads", type=int)
    optimize.add_argument("--max-quality-loss", type=float, default=1.0)
    optimize.add_argument("--warmup", type=int, default=5)
    optimize.add_argument("--iterations", type=int, default=20)
    optimize.add_argument("--samples", type=int, default=128)
    optimize.add_argument("--smoke", action="store_true")
    optimize.add_argument("--no-ray", action="store_true")

    benchmark = subparsers.add_parser("benchmark", help="run the resume evidence matrix")
    benchmark.add_argument("--output", type=Path, default=Path("benchmarks/local"))
    benchmark.add_argument("--models", nargs="+", choices=BUILTIN_MODELS, default=list(BUILTIN_MODELS))
    benchmark.add_argument("--thread-counts", nargs="+", type=int, default=[1, 4])
    benchmark.add_argument("--smoke", action="store_true")
    benchmark.add_argument("--no-ray", action="store_true")

    aggregate = subparsers.add_parser("aggregate", help="derive resume metrics from raw runs")
    aggregate.add_argument("runs", nargs="+", type=Path)
    aggregate.add_argument("--output", type=Path, default=Path("benchmarks/resume_metrics.json"))

    prepare = subparsers.add_parser("prepare-data", help="download checksummed public datasets")
    prepare.add_argument("--data-root", type=Path, default=Path("data/public"))

    real = subparsers.add_parser(
        "real-benchmark", help="benchmark pretrained models on public validation data"
    )
    real.add_argument("--output", type=Path, default=Path("benchmarks/real"))
    real.add_argument("--data-root", type=Path, default=Path("data/public"))
    real.add_argument("--models", nargs="+", choices=REAL_MODEL_SPECS, default=list(REAL_MODEL_SPECS))
    real.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    real.add_argument("--cpu-threads", type=int, default=4)
    real.add_argument("--samples", type=int, default=256)
    real.add_argument("--warmup", type=int, default=10)
    real.add_argument("--iterations", type=int, default=50)
    real.add_argument("--p95-limit-ms", type=float, default=100.0)
    real.add_argument("--smoke", action="store_true")

    combine = subparsers.add_parser(
        "combine-real", help="combine physical-target real-model summaries"
    )
    combine.add_argument("summaries", nargs="+", type=Path)
    combine.add_argument("--output", type=Path, default=Path("benchmarks/final-evidence.json"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "optimize":
        destination = _optimize(
            model_name=args.model,
            output=args.output,
            target=DeviceTarget(kind=args.device, cpu_threads=args.cpu_threads),
            max_quality_loss=args.max_quality_loss,
            warmup=1 if args.smoke else args.warmup,
            iterations=3 if args.smoke else args.iterations,
            samples=min(args.samples, 32) if args.smoke else args.samples,
            smoke=args.smoke,
            use_ray=not args.no_ray,
        )
        print(json.dumps({"service_bundle": str(destination)}, indent=2))
    elif args.command == "benchmark":
        run_dirs = []
        for model_name in args.models:
            for threads in args.thread_counts:
                run_dir = args.output / f"{model_name}-cpu-t{threads}"
                _optimize(
                    model_name,
                    run_dir,
                    DeviceTarget(kind="cpu", cpu_threads=threads),
                    1.0,
                    1 if args.smoke else 5,
                    3 if args.smoke else 20,
                    32 if args.smoke else 128,
                    args.smoke,
                    not args.no_ray,
                )
                run_dirs.append(run_dir)
        metrics = aggregate_resume_metrics(run_dirs, args.output / "resume_metrics.json")
        print(json.dumps(metrics, indent=2))
    elif args.command == "aggregate":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        print(json.dumps(aggregate_resume_metrics(args.runs, args.output), indent=2))
    elif args.command == "prepare-data":
        print(json.dumps(prepare_public_datasets(args.data_root), indent=2))
    elif args.command == "real-benchmark":
        run_dirs = []
        target = DeviceTarget(
            kind=args.device,
            cpu_threads=args.cpu_threads if args.device == "cpu" else None,
        )
        for model_name in args.models:
            run_dir = args.output / f"{model_name}-{args.device}"
            bundle, provenance = load_real_bundle(
                model_name,
                args.data_root,
                samples=min(args.samples, 32) if args.smoke else args.samples,
            )
            run_dir.mkdir(parents=True, exist_ok=True)
            write_provenance(run_dir / "provenance.json", provenance)
            request = OptimizationRequest(
                model_name=model_name,
                output_dir=str(run_dir),
                max_quality_loss_pct=1.0,
                warmup_iterations=2 if args.smoke else args.warmup,
                benchmark_iterations=5 if args.smoke else args.iterations,
                use_ray=False,
            )
            _, recommendation = run_search(bundle, request, _real_search_space(target, smoke=args.smoke))
            export_service(bundle, recommendation, run_dir / "service")
            run_dirs.append(run_dir)
        report = summarize_real_runs(
            run_dirs,
            args.output / f"summary-{args.device}.json",
            p95_batch_latency_limit_ms=args.p95_limit_ms,
        )
        print(json.dumps(report, indent=2))
    elif args.command == "combine-real":
        print(json.dumps(combine_hardware_summaries(args.summaries, args.output), indent=2))


def _optimize(
    model_name: str,
    output: Path,
    target: DeviceTarget,
    max_quality_loss: float,
    warmup: int,
    iterations: int,
    samples: int,
    smoke: bool,
    use_ray: bool,
) -> Path:
    if target.cpu_threads and target.cpu_threads > (os.cpu_count() or target.cpu_threads):
        raise ValueError("cpu thread target exceeds available logical CPUs")
    bundle = builtin_model(model_name, samples=samples)
    request = OptimizationRequest(
        model_name=model_name,
        output_dir=str(output),
        max_quality_loss_pct=max_quality_loss,
        warmup_iterations=warmup,
        benchmark_iterations=iterations,
        use_ray=use_ray,
    )
    _, recommendation = run_search(bundle, request, default_search_space(target, smoke=smoke))
    return export_service(bundle, recommendation, output / "service")


def _real_search_space(target: DeviceTarget, smoke: bool) -> list[TrialConfig]:
    batches = [1, 8] if not smoke else [1, 4]
    pruning = [0.0] if smoke else [0.0, 0.1]
    configs = []
    if target.kind == "cpu":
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
                                device=target,
                            )
                        )
        for batch in batches:
            configs.append(
                TrialConfig(
                    runtime="pytorch",
                    compilation="inductor",
                    batch_size=batch,
                    device=target,
                )
            )
    else:
        for amount in pruning:
            for batch in batches:
                configs.extend(
                    [
                        TrialConfig(runtime="pytorch", pruning=amount, batch_size=batch, device=target),
                        TrialConfig(
                            runtime="pytorch",
                            quantization="fp16",
                            pruning=amount,
                            batch_size=batch,
                            device=target,
                        ),
                        TrialConfig(
                            runtime="onnxruntime",
                            pruning=amount,
                            batch_size=batch,
                            device=target,
                        ),
                        TrialConfig(
                            runtime="tensorrt",
                            pruning=amount,
                            batch_size=batch,
                            device=target,
                        ),
                        TrialConfig(
                            runtime="tensorrt",
                            quantization="fp16",
                            pruning=amount,
                            batch_size=batch,
                            device=target,
                        ),
                    ]
                )
    return configs


if __name__ == "__main__":
    main()
