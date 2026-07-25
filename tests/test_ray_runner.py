from pathlib import Path

from hwopt.models import builtin_model
from hwopt.schema import DeviceTarget, OptimizationRequest, TrialConfig
from hwopt.search import run_search


def test_ray_executes_trial_and_writes_evidence(tmp_path: Path):
    request = OptimizationRequest(
        model_name="tiny_mlp",
        output_dir=str(tmp_path),
        warmup_iterations=0,
        benchmark_iterations=1,
        use_ray=True,
    )
    configs = [
        TrialConfig(batch_size=1, device=DeviceTarget(cpu_threads=1)),
        TrialConfig(batch_size=4, device=DeviceTarget(cpu_threads=1)),
    ]
    results, recommendation = run_search(builtin_model("tiny_mlp", 8), request, configs)
    assert all(item.status == "success" for item in results)
    assert recommendation.status == "success"
    assert (tmp_path / "trials.jsonl").is_file()
    assert (tmp_path / "pareto.json").is_file()
