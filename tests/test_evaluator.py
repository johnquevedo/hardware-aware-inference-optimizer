from pathlib import Path

import pytest

from hwopt.evaluator import evaluate_trial
from hwopt.models import builtin_model
from hwopt.schema import DeviceTarget, TrialConfig


def test_cpu_trial_records_metrics(tmp_path: Path):
    result = evaluate_trial(
        builtin_model("tiny_mlp", samples=16),
        TrialConfig(batch_size=4, device=DeviceTarget(cpu_threads=1)),
        tmp_path,
        warmup_iterations=1,
        benchmark_iterations=3,
    )
    assert result.status == "success", result.reason
    assert result.accuracy == 1.0
    assert result.p50_latency_ms > 0
    assert result.throughput_samples_s > 0
    assert result.peak_memory_mib > 0
    assert len(result.timings_ms) == 3


def test_cuda_is_explicitly_unsupported_without_device(tmp_path: Path):
    import torch

    if torch.cuda.is_available():
        pytest.skip("host has CUDA")
    result = evaluate_trial(
        builtin_model("tiny_mlp", samples=4),
        TrialConfig(device=DeviceTarget(kind="cuda")),
        tmp_path,
        warmup_iterations=0,
        benchmark_iterations=1,
    )
    assert result.status == "unsupported"
    assert "CUDA" in (result.reason or "")
