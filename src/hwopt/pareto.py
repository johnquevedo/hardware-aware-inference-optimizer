from __future__ import annotations

from .schema import TrialResult


def dominates(left: TrialResult, right: TrialResult) -> bool:
    """Return whether left is no worse everywhere and better somewhere."""
    if left.status != "success" or right.status != "success":
        return False
    left_values = (
        left.accuracy,
        -(left.p50_latency_ms or float("inf")),
        left.throughput_samples_s,
        -(left.peak_memory_mib or float("inf")),
    )
    right_values = (
        right.accuracy,
        -(right.p50_latency_ms or float("inf")),
        right.throughput_samples_s,
        -(right.peak_memory_mib or float("inf")),
    )
    assert all(value is not None for value in left_values + right_values)
    return all(a >= b for a, b in zip(left_values, right_values, strict=True)) and any(
        a > b for a, b in zip(left_values, right_values, strict=True)
    )


def pareto_front(results: list[TrialResult]) -> list[TrialResult]:
    successful = [result for result in results if result.status == "success"]
    return [
        candidate
        for candidate in successful
        if not any(dominates(other, candidate) for other in successful if other is not candidate)
    ]


def select_recommendation(results: list[TrialResult], max_quality_loss_pct: float) -> TrialResult:
    eligible = [
        result
        for result in pareto_front(results)
        if result.quality_loss_pct is not None
        and result.quality_loss_pct <= max_quality_loss_pct
        and result.metadata.get("deployable", True)
    ]
    if not eligible:
        raise ValueError("no successful Pareto configuration satisfies the quality constraint")

    def normalize(value: float, values: list[float], maximize: bool) -> float:
        low, high = min(values), max(values)
        if high == low:
            return 1.0
        scaled = (value - low) / (high - low)
        return scaled if maximize else 1 - scaled

    latencies = [item.p50_latency_ms or float("inf") for item in eligible]
    throughputs = [item.throughput_samples_s or 0.0 for item in eligible]
    memories = [item.peak_memory_mib or float("inf") for item in eligible]

    def score(item: TrialResult) -> tuple[float, str]:
        utility = (
            0.45 * normalize(item.p50_latency_ms or float("inf"), latencies, False)
            + 0.35 * normalize(item.throughput_samples_s or 0.0, throughputs, True)
            + 0.20 * normalize(item.peak_memory_mib or float("inf"), memories, False)
        )
        return utility, item.config.key

    return max(eligible, key=score)
