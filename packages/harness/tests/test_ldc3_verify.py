"""Tests for Kipping (2016, MNRAS 455, 1680) LDC3 verification audit."""

from __future__ import annotations

import numpy as np

from exocommons_harness.ldc3_verify import (
    evaluate_kipping_criteria,
    ldc3_forward_f64,
    numerical_jacobian_det,
    run_ldc3_audit,
)


def test_ldc3_jacobian_is_constant_in_interior() -> None:
    """Confirm Kipping (2016) alpha_h^(1/3) and sqrt(alpha_r) yield constant Jacobian."""
    points = [
        (0.15, 0.25, 0.10),
        (0.50, 0.50, 0.45),
        (0.85, 0.75, 0.80),
        (0.30, 0.90, 0.65),
    ]
    dets = [numerical_jacobian_det(*pt) for pt in points]
    rel_spread = (max(dets) - min(dets)) / np.mean(dets)
    assert rel_spread < 1e-6


def test_ldc3_five_part_audit_results() -> None:
    """Verify round-trip precision, validity, coverage, KS stats, and 8 corner checks."""
    res = run_ldc3_audit(sample_count=5000, rejection_draws=1_000_000, seed=20261130)

    assert "Sing (2009)" in res["law_citation"]
    assert "Kipping (2016" in res["law_citation"]
    assert res["roundtrip_f64_max_err"] < 1e-11
    assert res["roundtrip_f32_max_err"] < 1e-3
    assert res["roundtrip_f32_max_err"] > res["roundtrip_f64_max_err"]

    # Kipping (2016) circular-cone approximation yields ~98.2% mu-grid validity and ~94% coverage.
    assert 0.96 <= res["physical_validity_pass_rate"] <= 0.995
    assert 0.91 <= res["coverage_in_unit_cube_rate"] <= 0.96

    ks = res["uniformity_ks_stats"]
    for key in ("c2", "c3", "c4"):
        assert 0.0 < ks[key] < 0.1

    corners = {c["corner"]: c for c in res["boundary_checks"]}
    assert len(corners) == 8
    for apex in ("(0,0,0)", "(0,0,1)", "(0,1,0)", "(0,1,1)"):
        assert corners[apex]["valid"] is True
        assert corners[apex]["c2"] == 0.0
        assert corners[apex]["c3"] == 0.0
        assert corners[apex]["c4"] == 0.0

    for cap in ("(1,0,0)", "(1,0,1)", "(1,1,0)", "(1,1,1)"):
        assert corners[cap]["valid"] is False
        assert corners[cap]["c2"] + corners[cap]["c3"] + corners[cap]["c4"] > 1.0


def test_kipping_7_criteria_pass_rate_matches_literature() -> None:
    """Cross-check Kipping (2016) 7-criteria validity rate (~97.3%)."""
    rng = np.random.default_rng(42)
    ah, ar, at = rng.uniform(0.0, 1.0, (3, 20000))
    c2, c3, c4 = ldc3_forward_f64(ah, ar, at)
    rate = float(np.mean(evaluate_kipping_criteria(c2, c3, c4, use_modified=False)))
    assert 0.965 <= rate <= 0.980
