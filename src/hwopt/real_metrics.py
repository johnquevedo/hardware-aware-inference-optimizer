from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path
from typing import Any


def summarize_real_runs(
    run_dirs: list[str | Path],
    output_path: str | Path,
    quality_loss_limit_pct: float = 1.0,
    p95_batch_latency_limit_ms: float = 100.0,
) -> dict[str, Any]:
    comparisons = []
    digests = {}
    for raw_dir in run_dirs:
        run_dir = Path(raw_dir)
        trial_path = run_dir / "trials.jsonl"
        payload = trial_path.read_bytes()
        digests[str(trial_path)] = hashlib.sha256(payload).hexdigest()
        trials = [json.loads(line) for line in payload.splitlines()]
        successful = [item for item in trials if item["status"] == "success"]
        baseline = next(
            item
            for item in successful
            if item["config"]["runtime"] == "pytorch"
            and item["config"]["quantization"] == "none"
            and item["config"]["pruning"] == 0
            and item["config"]["compilation"] == "eager"
            and item["config"]["batch_size"] == 1
        )
        eligible = [
            item
            for item in successful
            if item["quality_loss_pct"] <= quality_loss_limit_pct
            and item.get("metadata", {}).get("deployable", True)
        ]
        batch_one = [item for item in eligible if item["config"]["batch_size"] == 1]
        best_latency = min(batch_one, key=lambda item: item["p50_latency_ms"])
        throughput_candidates = [
            item for item in eligible if item["p95_batch_latency_ms"] <= p95_batch_latency_limit_ms
        ]
        best_throughput = max(throughput_candidates, key=lambda item: item["throughput_samples_s"])
        comparisons.append(
            {
                "model": baseline["model_name"],
                "device": baseline["config"]["device"],
                "baseline": baseline,
                "best_batch_one_latency": best_latency,
                "best_constrained_throughput": best_throughput,
                "batch_one_latency_reduction_pct": 100
                * (baseline["p50_latency_ms"] - best_latency["p50_latency_ms"])
                / baseline["p50_latency_ms"],
                "artifact_size_reduction_pct": 100
                * (baseline["artifact_size_mib"] - best_latency["artifact_size_mib"])
                / baseline["artifact_size_mib"],
            }
        )
    report = {
        "status": "development_only_until_gpu_matrix_complete",
        "quality_loss_limit_pct": quality_loss_limit_pct,
        "p95_batch_latency_limit_ms": p95_batch_latency_limit_ms,
        "median_batch_one_latency_reduction_pct": statistics.median(
            item["batch_one_latency_reduction_pct"] for item in comparisons
        ),
        "median_artifact_size_reduction_pct": statistics.median(
            item["artifact_size_reduction_pct"] for item in comparisons
        ),
        "comparisons": comparisons,
        "raw_trial_sha256": digests,
    }
    Path(output_path).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def combine_hardware_summaries(
    summary_paths: list[str | Path],
    output_path: str | Path,
) -> dict[str, Any]:
    """Combine physical-target summaries without conflating memory measures."""

    source_reports = []
    comparisons = []
    raw_trial_sha256 = {}
    for raw_path in summary_paths:
        path = Path(raw_path)
        report = json.loads(path.read_text())
        source_reports.append(
            {
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
        comparisons.extend(report["comparisons"])
        raw_trial_sha256.update(report["raw_trial_sha256"])

    model_names = sorted({item["model"] for item in comparisons})
    hardware_targets = sorted(
        {
            (
                item["device"]["kind"],
                item["device"].get("index", 0),
                item["device"].get("cpu_threads"),
            )
            for item in comparisons
        }
    )
    selected = [item["best_batch_one_latency"] for item in comparisons]
    result = {
        "status": "gpu_matrix_complete",
        "model_count": len(model_names),
        "models": model_names,
        "hardware_configuration_count": len(hardware_targets),
        "hardware_configurations": [
            {"kind": kind, "index": index, "cpu_threads": threads}
            for kind, index, threads in hardware_targets
        ],
        "model_hardware_pair_count": len(comparisons),
        "quality_loss_definition": "top-1 accuracy percentage-point loss",
        "maximum_selected_quality_loss_pct": max(item["quality_loss_pct"] for item in selected),
        "median_batch_one_latency_reduction_pct": statistics.median(
            item["batch_one_latency_reduction_pct"] for item in comparisons
        ),
        "median_deployable_artifact_size_reduction_pct": statistics.median(
            item["artifact_size_reduction_pct"] for item in comparisons
        ),
        "memory_claim": {
            "status": "unsupported",
            "value": None,
            "reason": (
                "Process RSS and peak GPU memory are distinct device-specific measures; "
                "the batch-one latency selections do not establish a positive, "
                "apples-to-apples memory reduction across both targets."
            ),
        },
        "batching_reporting": "throughput only, under each source report's p95 constraint",
        "comparisons": comparisons,
        "source_reports": source_reports,
        "raw_trial_sha256": raw_trial_sha256,
    }
    Path(output_path).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result
