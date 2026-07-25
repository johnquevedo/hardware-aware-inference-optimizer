from hwopt.pareto import dominates, pareto_front, select_recommendation
from hwopt.schema import TrialConfig, TrialResult


def result(key_batch: int, accuracy: float, latency: float, throughput: float, memory: float):
    return TrialResult(
        model_name="test",
        config=TrialConfig(batch_size=key_batch),
        status="success",
        accuracy=accuracy,
        quality_loss_pct=(1 - accuracy) * 100,
        p50_latency_ms=latency,
        throughput_samples_s=throughput,
        peak_memory_mib=memory,
    )


def test_dominance_and_front():
    best = result(1, 1.0, 1.0, 100, 10)
    dominated = result(2, 0.9, 2.0, 50, 20)
    tradeoff = result(3, 1.0, 0.8, 120, 30)
    assert dominates(best, dominated)
    assert set(item.config.batch_size for item in pareto_front([best, dominated, tradeoff])) == {1, 3}


def test_selection_respects_quality_constraint():
    accurate = result(1, 1.0, 2.0, 50, 10)
    fast_but_lossy = result(2, 0.8, 0.5, 200, 5)
    assert select_recommendation([accurate, fast_but_lossy], 1.0) is accurate
