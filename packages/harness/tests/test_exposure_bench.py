"""Tests for Kipping (2010) finite-exposure binning benchmark."""

from __future__ import annotations

from exocommons_harness.exposure_bench import (
    CADENCES_SEC,
    SUPERSAMPLE_FACTORS,
    OrbitConfig,
    exposure_flux_mpmath,
    exposure_flux_reference_scalar,
    run_exposure_benchmark,
)


def test_contact_split_reference_matches_mpmath_oracle() -> None:
    """Verify fast contact-split GL reference against direct mpmath time quadrature."""
    cfg = OrbitConfig()
    for t_c in (-cfg.t14_sec, -cfg.t23_sec, 0.0):
        f_fast = exposure_flux_reference_scalar(t_c, 1800.0, cfg)
        f_mp = exposure_flux_mpmath(t_c, 1800.0, cfg, dps=25)
        assert abs(f_fast - f_mp) * 1e6 < 1e-4


def test_exposure_error_monotonic_in_supersample_n_and_cadence() -> None:
    """Binning error must decrease strictly with N and grow with exposure duration."""
    res = run_exposure_benchmark()
    assert res["cadences_sec"] == list(CADENCES_SEC)
    assert len(res["rows"]) == len(CADENCES_SEC) * len(SUPERSAMPLE_FACTORS)

    n1_by_cadence: dict[int, float] = {}
    for cadence in CADENCES_SEC:
        rows = sorted(
            (r for r in res["rows"] if r["cadence_sec"] == cadence),
            key=lambda r: r["supersample_n"],
        )
        errs = [r["max_error_ppm"] for r in rows]
        for prev, nxt in zip(errs[:-1], errs[1:]):
            assert nxt < prev, f"Non-monotonic error for cadence {cadence}s: {errs}"
        n1_by_cadence[cadence] = errs[0]

    # N=1 distortion grows strictly from 20s to 1800s.
    ordered_n1 = [n1_by_cadence[c] for c in CADENCES_SEC]
    for prev, nxt in zip(ordered_n1[:-1], ordered_n1[1:]):
        assert nxt > prev

    # 1800s cadence with N=1 exceeds 500 ppm; N=21 reduces it below 5 ppm.
    row_1800_n1 = next(
        r for r in res["rows"] if r["cadence_sec"] == 1800 and r["supersample_n"] == 1
    )
    row_1800_n21 = next(
        r for r in res["rows"] if r["cadence_sec"] == 1800 and r["supersample_n"] == 21
    )
    assert row_1800_n1["max_error_ppm"] > 500.0
    assert row_1800_n21["max_error_ppm"] < 5.0
