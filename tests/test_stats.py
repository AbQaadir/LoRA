"""Tests for Wilson and bootstrap uncertainty helpers."""

from __future__ import annotations

import pytest

from lora_demo.stats import bootstrap_ci, paired_bootstrap_diff, wilson_interval


def test_wilson_interval_known_proportions() -> None:
    lo, hi = wilson_interval(7, 50)
    assert lo == pytest.approx(0.0695, abs=2e-3)
    assert hi == pytest.approx(0.2619, abs=2e-3)

    lo, hi = wilson_interval(32, 50)
    assert lo == pytest.approx(0.5014, abs=2e-3)
    assert hi == pytest.approx(0.7586, abs=2e-3)


def test_wilson_interval_degenerate_inputs() -> None:
    assert wilson_interval(0, 0) == (0.0, 0.0)
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and 0.0 <= hi < 0.35
    lo, hi = wilson_interval(10, 10)
    assert hi == pytest.approx(1.0) and 0.65 < lo <= 1.0


def test_bootstrap_ci_is_deterministic_and_bounded() -> None:
    values = [1.0] * 7 + [0.0] * 43
    first = bootstrap_ci(values, n_boot=500, seed=7)
    second = bootstrap_ci(values, n_boot=500, seed=7)
    assert first == second
    lo, hi = first
    assert 0.0 <= lo < hi <= 1.0
    assert lo <= 0.16 and hi >= 0.10


def test_bootstrap_ci_has_width_for_small_samples() -> None:
    # Regression: a scalar-mean bug once collapsed every bootstrap CI to a point.
    lo, hi = bootstrap_ci([1.0, 0.0, 0.0, 0.0], n_boot=2000, seed=42)
    assert hi - lo > 0.3


def test_paired_bootstrap_diff_detects_clear_gap() -> None:
    a = [1.0] * 80 + [0.0] * 20
    b = [0.0] * 80 + [1.0] * 20
    result = paired_bootstrap_diff(a, b, n_boot=1000, seed=42)
    assert result["mean_diff"] == pytest.approx(0.6)
    assert result["ci_low"] > 0.0
    assert result["significant"] is True


def test_paired_bootstrap_diff_requires_matching_lengths() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap_diff([1.0, 0.0], [1.0])
