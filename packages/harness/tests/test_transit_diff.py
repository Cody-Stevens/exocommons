"""Tests for differential transit forward models and pathological regimes."""

from __future__ import annotations

import numpy as np
import pytest

from exocommons_harness.oracle import occultation_flux_quadratic
from exocommons_harness.transit_diff import (
    gauss_legendre_f64,
    mandel_agol_f32,
    mandel_agol_f64,
    run_transit_benchmarks,
)


@pytest.mark.parametrize(
    ("z", "p"),
    [
        (0.0, 0.1),
        (0.05, 0.1),
        (0.1, 0.1),
        (0.4, 0.1),
        (0.9, 0.1),
        (0.95, 0.1),
        (1.05, 0.1),
        (1.1, 0.1),
        (0.5, 0.5),
        (0.3, 0.7),
        (0.7, 0.7),
        (0.1, 1.15),
        (0.5, 1.15),
        (1.15, 1.15),
        (1.8, 1.15),
    ],
)
def test_f64_models_match_oracle_across_all_ma02_cases(z: float, p: float) -> None:
    """Both mandel_agol_f64 and gauss_legendre_f64 match the 50-digit oracle away from tiny poles."""
    ref = occultation_flux_quadratic(z, p, 0.3, 0.2, dps=50)
    f_ma64 = float(mandel_agol_f64([z], p, 0.3, 0.2)[0])
    f_gl64 = float(gauss_legendre_f64([z], p, 0.3, 0.2)[0])
    assert abs(f_ma64 - ref) * 1e6 < 1e-4
    assert abs(f_gl64 - ref) * 1e6 < 1e-3


def test_transit_benchmark_regimes_and_z_profile() -> None:
    """Verify full transit benchmark suite captures f64 accuracy and f32 pitfalls."""
    res = run_transit_benchmarks(dps=50)
    regimes = {r["id"]: r for r in res["regimes"]}
    assert len(regimes) == 8

    for reg in res["regimes"]:
        by_name = {m["name"]: m for m in reg["models"]}
        assert by_name["gauss_legendre_f64"]["pass"] is True
        assert by_name["gauss_legendre_f64"]["nan_count"] == 0
        assert by_name["gauss_legendre_f64"]["max_error_ppm"] < 0.01
        assert by_name["mandel_agol_f64"]["nan_count"] == 0

    # Confirm f32 genuinely exposes large precision loss on inner tangency and terrestrial regimes.
    tangency_f32 = next(
        m for m in regimes["inner_tangency_z_eq_p"]["models"] if m["name"] == "mandel_agol_f32"
    )
    assert tangency_f32["pass"] is False
    assert tangency_f32["max_error_ppm"] > 100.0

    terrestrial_f32 = next(
        m for m in regimes["small_terrestrial_p0001"]["models"] if m["name"] == "mandel_agol_f32"
    )
    assert terrestrial_f32["pass"] is False
    assert terrestrial_f32["max_error_ppm"] > 10.0

    # Verify dense z_profile structure and ordering.
    z_prof = res["z_profile"]
    assert len(z_prof) >= 60
    z_vals = [row["z"] for row in z_prof]
    assert z_vals == sorted(z_vals)
    assert z_vals[0] == 0.0
    assert z_vals[-1] >= 1.14
    for row in z_prof:
        assert np.isfinite(row["oracle_flux"])
        assert 0.0 <= row["oracle_flux"] <= 1.0


def test_mandel_agol_f32_returns_array_matching_shape() -> None:
    z = np.array([0.0, 0.5, 1.0, 1.2])
    out = mandel_agol_f32(z, 0.1, 0.3, 0.2)
    assert out.shape == z.shape
    assert np.isclose(out[-1], 1.0)
