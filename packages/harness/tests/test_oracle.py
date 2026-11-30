"""Tests for the 50-digit mpmath transit occultation oracle."""

from __future__ import annotations

import mpmath as mp
import pytest

from exocommons_harness.oracle import (
    occultation_flux_quadratic_mp,
    occultation_flux_sing3_mp,
    quadratic_disk_flux,
    quadratic_intensity,
    sing3_disk_flux,
    sing3_intensity,
    uniform_disk_exact_mp,
)


def test_analytical_disk_flux_matches_quadrature() -> None:
    """Verify closed-form stellar disk flux formulas against 50-digit radial quadrature."""
    with mp.workdps(60):
        u1, u2 = mp.mpf("0.35"), mp.mpf("0.22")
        f_quad_num = mp.quad(
            lambda r: 2 * mp.pi * r * quadratic_intensity(mp.sqrt(1 - r * r), u1, u2),
            [0, 1],
        )
        assert abs(quadratic_disk_flux(u1, u2, dps=50) - f_quad_num) < mp.mpf("1e-45")

        c2, c3, c4 = mp.mpf("0.9"), mp.mpf("-0.5"), mp.mpf("0.3")
        f_s3_num = mp.quad(
            lambda r: 2 * mp.pi * r * sing3_intensity(mp.sqrt(1 - r * r), c2, c3, c4),
            [0, 1],
        )
        assert abs(sing3_disk_flux(c2, c3, c4, dps=50) - f_s3_num) < mp.mpf("1e-45")


def test_boundary_limits_and_central_transit() -> None:
    """Check out-of-transit, total eclipse, zero-radius, and exact z=0 limits."""
    assert occultation_flux_quadratic_mp(1.2, 0.1, 0.3, 0.2) == mp.mpf(1)
    assert occultation_flux_quadratic_mp(1.1, 0.1, 0.3, 0.2) == mp.mpf(1)
    assert occultation_flux_quadratic_mp(0.3, 0.0, 0.3, 0.2) == mp.mpf(1)
    assert occultation_flux_quadratic_mp(0.1, 1.15, 0.3, 0.2) == mp.mpf(0)
    assert occultation_flux_quadratic_mp(0.15, 1.15, 0.3, 0.2) == mp.mpf(0)

    assert occultation_flux_sing3_mp(1.2, 0.1, 0.7, -0.4, 0.2) == mp.mpf(1)
    assert occultation_flux_sing3_mp(0.1, 1.15, 0.7, -0.4, 0.2) == mp.mpf(0)

    # Exact central transit z = 0 for linear LD (u1 = 1, u2 = 0): F = (1 - p^2)^(3/2)
    with mp.workdps(55):
        p = mp.mpf("0.2")
        expected = (mp.mpf(1) - p * p) ** mp.mpf("1.5")
        actual = occultation_flux_quadratic_mp(0, p, 1, 0, dps=50)
        assert abs(actual - expected) < mp.mpf("1e-48")


@pytest.mark.parametrize(
    ("z", "p"),
    [
        (0.0, 0.1),
        (0.05, 0.1),
        (0.1, 0.1),
        (0.1 + 1e-10, 0.1),
        (0.1 - 1e-10, 0.1),
        (0.9, 0.1),
        (1.0, 0.1),
        (1.09999, 0.1),
        (0.5, 0.5),
        (1.15, 1.15),
        (0.5, 1.15),
    ],
)
def test_uniform_disk_and_quadratic_sing3_equivalence(z: float, p: float) -> None:
    """Verify uniform disk exact geometry and exact quadratic-to-Sing3 algebraic identity."""
    exact_u = uniform_disk_exact_mp(z, p, dps=50)
    q_u = occultation_flux_quadratic_mp(z, p, 0.0, 0.0, dps=50)
    s_u = occultation_flux_sing3_mp(z, p, 0.0, 0.0, 0.0, dps=50)
    assert abs(q_u - exact_u) < mp.mpf("1e-45")
    assert abs(s_u - exact_u) < mp.mpf("1e-45")

    # Quadratic (u1, u2) == Sing3 (c2 = u1 + 2*u2, c3 = 0, c4 = -u2) identically.
    u1, u2 = 0.3, 0.2
    f_q = occultation_flux_quadratic_mp(z, p, u1, u2, dps=50)
    f_s = occultation_flux_sing3_mp(z, p, u1 + 2.0 * u2, 0.0, -u2, dps=50)
    assert abs(f_q - f_s) < mp.mpf("1e-45")


def test_precision_convergence_50_vs_75_dps() -> None:
    """Check 50-digit oracle matches 75-digit oracle near inner tangency."""
    f50 = occultation_flux_quadratic_mp(0.1 + 1e-10, 0.1, 0.3, 0.2, dps=50)
    f75 = occultation_flux_quadratic_mp(0.1 + 1e-10, 0.1, 0.3, 0.2, dps=75)
    assert abs(f50 - f75) < mp.mpf("1e-48")


def test_negative_inputs_rejected() -> None:
    with pytest.raises(ValueError):
        occultation_flux_quadratic_mp(-0.1, 0.1, 0.3, 0.2)
    with pytest.raises(ValueError):
        occultation_flux_sing3_mp(0.1, -0.05, 0.5, -0.2, 0.1)
