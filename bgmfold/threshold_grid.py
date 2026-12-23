"""当前训练/融合评测共用的概率阈值网格；不依赖torch。"""

import math


def default_threshold_candidates():
    return sorted(
        {i / 100 for i in range(1, 100)}
        | {i / 1000 for i in range(905, 1000, 10)}
        | {0.999}
    )


def low_probability_threshold_candidates():
    """Opt-in grid for frozen-feature BCE studies; historical defaults are unchanged."""
    low = [m * 10.0**e for e in range(-8, -2) for m in (1, 2, 3, 5, 7)]
    return sorted(set([0.0, *low, *default_threshold_candidates()]))


def scan_threshold_candidates(settings=None):
    """历史脚本显式指定网格时保留覆盖；当前platform无需枚举。"""
    settings = settings or {}
    if not any(k in settings for k in ("threshold_step", "extra_thresholds")):
        return default_threshold_candidates()
    step = float(settings.get("threshold_step", 0.01))
    if not 0 < step < 1:
        raise ValueError("threshold_step must be in (0, 1)")
    values = [
        round(i * step, 8)
        for i in range(1, math.ceil(1 / step))
        if round(i * step, 8) < 1
    ]
    values += list(map(float, settings.get("extra_thresholds", [])))
    if any(not 0 < t < 1 for t in values):
        raise ValueError("Threshold probabilities must be in (0, 1)")
    return sorted(set(values))
