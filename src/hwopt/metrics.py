from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path
from typing import Any


def aggregate_resume_metrics(run_dirs: list[str | Path], output_path: str | Path) -> dict[str, Any]:
    reductions_latency = []
    reductions_memory = []
    quality_losses = []
    models = set()
    hardware = set()
    digests = {}
    for raw_dir in run_dirs:
        run_dir = Path(raw_dir)
        trial_path = run_dir / "trials.jsonl"
        payload = trial_path.read_bytes()
        digests[str(trial_path)] = hashlib.sha256(payload).hexdigest()
        trials = [json.loads(line) for line in payload.splitlines()]
        recommendation = json.loads((run_dir / "recommendation.json").read_text())
        device = recommendation["config"]["device"]
        baseline = next(
            trial
            for trial in trials
            if trial["status"] == "success"
            and trial["config"]["runtime"] == "pytorch"
            and trial["config"]["quantization"] == "none"
            and trial["config"]["pruning"] == 0
            and trial["config"]["compilation"] == "eager"
            and trial["config"]["batch_size"] == 1
            and trial["config"]["device"] == device
        )
        if baseline["p50_latency_ms"] <= 0 or baseline["peak_memory_mib"] <= 0:
            raise ValueError("baseline metrics must be positive")
        reductions_latency.append(
            100 * (baseline["p50_latency_ms"] - recommendation["p50_latency_ms"]) / baseline["p50_latency_ms"]
        )
        reductions_memory.append(
            100
            * (baseline["peak_memory_mib"] - recommendation["peak_memory_mib"])
            / baseline["peak_memory_mib"]
        )
        quality_losses.append(recommendation["quality_loss_pct"])
        models.add(recommendation["model_name"])
        hardware.add(
            (
                device["kind"],
                device["index"],
                device.get("cpu_threads"),
            )
        )
    metrics = {
        "median_latency_reduction_pct": statistics.median(reductions_latency),
        "median_memory_reduction_pct": statistics.median(reductions_memory),
        "max_quality_loss_pct": max(quality_losses),
        "models": len(models),
        "hardware_configurations": len(hardware),
        "raw_trial_sha256": digests,
    }
    Path(output_path).write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    return metrics
