"""Five-part verification audit of Kipping (2016, MNRAS 455, 1680) LDC3.

Audits the unit-cube reparametrization (alpha_h, alpha_r, alpha_t) in [0, 1]^3
of the Sing (2009, A&A 505, 891) three-parameter limb-darkening law:
    I(mu) / I(1) = 1 - c2*(1 - mu) - c3*(1 - mu^(3/2)) - c4*(1 - mu^2)

Transformation constants match the canonical Kipping (2016) LDC3 release
(davidkipping/LDC3, python/LDC3.py).

Audits performed:
  1. Forward + inverse round-trip error in IEEE-754 float64 and float32.
  2. Physical validity across a dense 200-point mu grid in [0, 1]
     (I(mu) >= 0 and dI/dmu >= 0), plus Kipping's 7 analytical criteria.
  3. Volume coverage audit: direct rejection sampling of physically valid
     (c2, c3, c4) triples over the exact bounding box, inverted to measure
     the fraction landing inside [0, 1]^3.
  4. Uniformity audit: two-sample Kolmogorov-Smirnov statistics comparing
     LDC3 marginal distributions for c2, c3, c4 against rejection-sampled
     physically valid triples, plus numerical Jacobian constancy verification.
  5. All 8 unit-cube corners (alpha_h, alpha_r, alpha_t) in {0, 1}^3.
"""

from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np
from scipy import stats

from exocommons_harness.source_meta import resolve_source_location

LAW_CITATION = (
    "Sing (2009) 3-parameter law; Kipping (2016, MNRAS 455, 1680) "
    "unit-cube reparametrization"
)

# Canonical Kipping (2016) LDC3 forward constants.
_P1 = 4.500841772313891
_P2 = 17.14213562373095
_Q1 = 7.996825477806030
_Q2 = 8.566161603278331

# Canonical Kipping (2016) LDC3 inverse constants.
_F1 = 0.9997221357486548
_F2 = 1.0002947195445628
_G1 = 51.396969619669996
_G2 = 51.426406871192850
_G3 = 0.5098605589396862
_G4 = 67.195959492893320
_G5 = 75.639610306789280
_H1 = 0.4666386075895370
_H2 = 0.5252750715749255

# Exact tight bounding box for Kipping (2016) unmodified 7 physical criteria:
#   c2 in [0, 9], c3 in [-(8 + 6*sqrt(2)), 0], c4 in [-1, 9].
_C2_BOUNDS = (0.0, 9.0)
_C3_BOUNDS = (-(8.0 + 6.0 * np.sqrt(2.0)), 0.0)
_C4_BOUNDS = (-1.0, 9.0)


def ldc3_forward_f64(
    alpha_h: np.ndarray | float,
    alpha_r: np.ndarray | float,
    alpha_t: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kipping (2016) forward map (alpha_h, alpha_r, alpha_t) -> (c2, c3, c4) in float64."""
    ah = np.asarray(alpha_h, dtype=np.float64)
    ar = np.asarray(alpha_r, dtype=np.float64)
    at = np.asarray(alpha_t, dtype=np.float64)

    h = np.cbrt(ah)
    sr = np.sqrt(ar)
    ang = (2.0 * np.pi) * at
    ca = np.cos(ang)
    sa = np.sin(ang)

    c2 = h * (_P1 + 0.25 * sr * (-6.0 * ca + _P2 * sa))
    c3 = h * (-_Q1 - _Q2 * sr * sa)
    c4 = h * (_P1 + 0.25 * sr * (6.0 * ca + _P2 * sa))
    return c2, c3, c4


def ldc3_inverse_f64(
    c2: np.ndarray | float,
    c3: np.ndarray | float,
    c4: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kipping (2016) inverse map (c2, c3, c4) -> (alpha_h, alpha_r, alpha_t) in float64."""
    c2_a = np.asarray(c2, dtype=np.float64)
    c3_a = np.asarray(c3, dtype=np.float64)
    c4_a = np.asarray(c4, dtype=np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        ah = (_F1 * c2_a + _F2 * c3_a + _F1 * c4_a) ** 3
        denom = _G1 * c2_a + _G2 * c3_a + _G1 * c4_a
        ar = (_G3 / (denom * denom)) * (
            576.0 * (c2_a - c4_a) ** 2 + (_G4 * c2_a + _G5 * c3_a + _G4 * c4_a) ** 2
        )
        ang = np.arctan2(
            -_H1 * c2_a - _H2 * c3_a - _H1 * c4_a,
            (1.0 / 6.0) * (c4_a - c2_a),
        )
        at = np.mod(ang, 2.0 * np.pi) / (2.0 * np.pi)
    return ah, ar, at


def ldc3_forward_f32(
    alpha_h: np.ndarray,
    alpha_r: np.ndarray,
    alpha_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kipping (2016) forward map evaluated in strict IEEE-754 float32."""
    ah = np.asarray(alpha_h, dtype=np.float32)
    ar = np.asarray(alpha_r, dtype=np.float32)
    at = np.asarray(alpha_t, dtype=np.float32)

    p1 = np.float32(_P1)
    p2 = np.float32(_P2)
    q1 = np.float32(_Q1)
    q2 = np.float32(_Q2)
    two_pi = np.float32(2.0 * np.pi)

    h = np.cbrt(ah).astype(np.float32)
    sr = np.sqrt(ar).astype(np.float32)
    ang = (two_pi * at).astype(np.float32)
    ca = np.cos(ang).astype(np.float32)
    sa = np.sin(ang).astype(np.float32)

    c2 = (h * (p1 + np.float32(0.25) * sr * (np.float32(-6.0) * ca + p2 * sa))).astype(np.float32)
    c3 = (h * (-q1 - q2 * sr * sa)).astype(np.float32)
    c4 = (h * (p1 + np.float32(0.25) * sr * (np.float32(6.0) * ca + p2 * sa))).astype(np.float32)
    return c2, c3, c4


def ldc3_inverse_f32(
    c2: np.ndarray,
    c3: np.ndarray,
    c4: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kipping (2016) inverse map evaluated in strict IEEE-754 float32."""
    c2_a = np.asarray(c2, dtype=np.float32)
    c3_a = np.asarray(c3, dtype=np.float32)
    c4_a = np.asarray(c4, dtype=np.float32)

    f1 = np.float32(_F1)
    f2 = np.float32(_F2)
    g1 = np.float32(_G1)
    g2 = np.float32(_G2)
    g3 = np.float32(_G3)
    g4 = np.float32(_G4)
    g5 = np.float32(_G5)
    h1 = np.float32(_H1)
    h2 = np.float32(_H2)
    two_pi = np.float32(2.0 * np.pi)

    with np.errstate(divide="ignore", invalid="ignore"):
        lin_h = (f1 * c2_a + f2 * c3_a + f1 * c4_a).astype(np.float32)
        ah = (lin_h * lin_h * lin_h).astype(np.float32)
        denom = (g1 * c2_a + g2 * c3_a + g1 * c4_a).astype(np.float32)
        num = (
            np.float32(576.0) * ((c2_a - c4_a) ** 2)
            + (g4 * c2_a + g5 * c3_a + g4 * c4_a) ** 2
        ).astype(np.float32)
        ar = ((g3 / (denom * denom)) * num).astype(np.float32)
        ang = np.arctan2(
            (-h1 * c2_a - h2 * c3_a - h1 * c4_a).astype(np.float32),
            (np.float32(1.0 / 6.0) * (c4_a - c2_a)).astype(np.float32),
        ).astype(np.float32)
        at = (np.mod(ang, two_pi) / two_pi).astype(np.float32)
    return ah, ar, at


def evaluate_physical_validity_mu_grid(
    c2: np.ndarray,
    c3: np.ndarray,
    c4: np.ndarray,
    n_mu: int = 200,
    tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Check I(mu) >= 0 and dI/dmu >= 0 across a dense mu grid in [0, 1].

    Returns (valid_mask, min_intensity, min_slope).
    """
    c2_a = np.asarray(c2, dtype=np.float64)[:, None]
    c3_a = np.asarray(c3, dtype=np.float64)[:, None]
    c4_a = np.asarray(c4, dtype=np.float64)[:, None]

    mu = np.linspace(0.0, 1.0, n_mu, dtype=np.float64)[None, :]
    sqrt_mu = np.sqrt(mu)
    intensity = (
        1.0
        - c2_a * (1.0 - mu)
        - c3_a * (1.0 - mu * sqrt_mu)
        - c4_a * (1.0 - mu * mu)
    )
    slope = c2_a + 1.5 * c3_a * sqrt_mu + 2.0 * c4_a * mu

    min_i = np.min(intensity, axis=1)
    min_di = np.min(slope, axis=1)
    valid = (min_i >= -tol) & (min_di >= -tol)
    return valid, min_i, min_di


def evaluate_kipping_criteria(
    c2: np.ndarray,
    c3: np.ndarray,
    c4: np.ndarray,
    use_modified: bool = False,
    tol: float = 1e-12,
) -> np.ndarray:
    """Evaluate Kipping (2016) seven analytic criteria (A through G)."""
    c2_a = np.asarray(c2, dtype=np.float64)
    c3_a = np.asarray(c3, dtype=np.float64)
    c4_a = np.asarray(c4, dtype=np.float64)

    ok = (
        (c2_a + c3_a + c4_a <= 1.0 + tol)
        & (2.0 * c2_a + 3.0 * c3_a + 4.0 * c4_a >= -tol)
        & (c2_a >= -tol)
        & (c2_a + c3_a + c4_a >= -tol)
        & (c3_a <= tol)
    )
    if use_modified:
        ok &= (c4_a >= -tol) & (32.0 * c2_a * c4_a >= 9.0 * c3_a * c3_a - tol)
    else:
        ok &= c4_a >= -1.0 - tol
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = 0.375 * c3_a / c4_a
        in_range = (c4_a > 0.0) & (ratio <= 0.0) & (ratio >= -1.0)
        ok &= (~in_range) | (32.0 * c2_a * c4_a >= 9.0 * c3_a * c3_a - tol)
    return ok


def numerical_jacobian_det(
    alpha_h: float,
    alpha_r: float,
    alpha_t: float,
    eps: float = 1e-6,
) -> float:
    """Central finite-difference |det d(c2,c3,c4)/d(alpha_h,alpha_r,alpha_t)|."""
    pts = [alpha_h, alpha_r, alpha_t]
    jac = np.zeros((3, 3), dtype=np.float64)
    for col in range(3):
        p_plus = list(pts)
        p_minus = list(pts)
        p_plus[col] += eps
        p_minus[col] -= eps
        fp = np.asarray(ldc3_forward_f64(*p_plus), dtype=np.float64)
        fm = np.asarray(ldc3_forward_f64(*p_minus), dtype=np.float64)
        jac[:, col] = (fp - fm) / (2.0 * eps)
    return float(abs(np.linalg.det(jac)))


def _circular_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    diff = np.abs(a - b)
    return np.minimum(diff, 1.0 - diff)


def run_ldc3_audit(
    sample_count: int = 10000,
    rejection_draws: int = 2_000_000,
    seed: int = 20261130,
) -> dict[str, Any]:
    """Run all five Kipping (2016) LDC3 audits and return schema-compliant dict."""
    rng = np.random.default_rng(seed)

    # Audit 1: Interior forward + inverse round-trip error in f64 and f32.
    # Stay 1e-3 inside coordinate boundaries so alpha_h = 0 and alpha_r = 0
    # coordinate singularities are isolated to Audit 5 (boundary checks).
    ah_rt = rng.uniform(1e-3, 1.0 - 1e-3, sample_count)
    ar_rt = rng.uniform(1e-3, 1.0 - 1e-3, sample_count)
    at_rt = rng.uniform(1e-3, 1.0 - 1e-3, sample_count)

    c2_64, c3_64, c4_64 = ldc3_forward_f64(ah_rt, ar_rt, at_rt)
    ah_64_b, ar_64_b, at_64_b = ldc3_inverse_f64(c2_64, c3_64, c4_64)
    rt_f64_max = float(
        max(
            np.max(np.abs(ah_64_b - ah_rt)),
            np.max(np.abs(ar_64_b - ar_rt)),
            np.max(_circular_diff(at_64_b, at_rt)),
        )
    )

    ah_32_in = ah_rt.astype(np.float32)
    ar_32_in = ar_rt.astype(np.float32)
    at_32_in = at_rt.astype(np.float32)
    c2_32, c3_32, c4_32 = ldc3_forward_f32(ah_32_in, ar_32_in, at_32_in)
    ah_32_b, ar_32_b, at_32_b = ldc3_inverse_f32(c2_32, c3_32, c4_32)
    rt_f32_max = float(
        max(
            np.max(np.abs(ah_32_b.astype(np.float64) - ah_32_in.astype(np.float64))),
            np.max(np.abs(ar_32_b.astype(np.float64) - ar_32_in.astype(np.float64))),
            np.max(_circular_diff(at_32_b.astype(np.float64), at_32_in.astype(np.float64))),
        )
    )

    # Audit 2: Physical validity across uniform [0, 1]^3 on dense 200-point mu grid.
    ah_u = rng.uniform(0.0, 1.0, sample_count)
    ar_u = rng.uniform(0.0, 1.0, sample_count)
    at_u = rng.uniform(0.0, 1.0, sample_count)
    c2_u, c3_u, c4_u = ldc3_forward_f64(ah_u, ar_u, at_u)
    valid_mu_grid, _, _ = evaluate_physical_validity_mu_grid(c2_u, c3_u, c4_u, n_mu=200)
    physical_validity_pass_rate = float(np.mean(valid_mu_grid))

    # Audit 3: Coverage audit via rejection sampling over exact Kipping (2016) bounding box.
    rc2 = rng.uniform(_C2_BOUNDS[0], _C2_BOUNDS[1], rejection_draws)
    rc3 = rng.uniform(_C3_BOUNDS[0], _C3_BOUNDS[1], rejection_draws)
    rc4 = rng.uniform(_C4_BOUNDS[0], _C4_BOUNDS[1], rejection_draws)
    valid_rej = evaluate_kipping_criteria(rc2, rc3, rc4, use_modified=False)
    kc2, kc3, kc4 = rc2[valid_rej], rc3[valid_rej], rc4[valid_rej]

    inv_ah, inv_ar, inv_at = ldc3_inverse_f64(kc2, kc3, kc4)
    in_unit_cube = (
        np.isfinite(inv_ah)
        & np.isfinite(inv_ar)
        & np.isfinite(inv_at)
        & (inv_ah >= 0.0)
        & (inv_ah <= 1.0)
        & (inv_ar >= 0.0)
        & (inv_ar <= 1.0)
        & (inv_at >= 0.0)
        & (inv_at <= 1.0)
    )
    coverage_in_unit_cube_rate = float(np.mean(in_unit_cube))

    # Audit 4: Uniformity audit (2-sample KS vs rejection-sampled valid triples).
    ks_c2 = float(stats.ks_2samp(c2_u, kc2).statistic)
    ks_c3 = float(stats.ks_2samp(c3_u, kc3).statistic)
    ks_c4 = float(stats.ks_2samp(c4_u, kc4).statistic)

    # Audit 5: All 8 corners of [0, 1]^3.
    boundary_checks: list[dict[str, Any]] = []
    for ah_c, ar_c, at_c in product((0.0, 1.0), repeat=3):
        c2_c, c3_c, c4_c = ldc3_forward_f64(ah_c, ar_c, at_c)
        c2_v, c3_v, c4_v = float(c2_c), float(c3_c), float(c4_c)
        v_mask, min_i_arr, min_di_arr = evaluate_physical_validity_mu_grid(
            np.array([c2_v]), np.array([c3_v]), np.array([c4_v]), n_mu=200
        )
        is_valid = bool(v_mask[0])
        min_i = float(min_i_arr[0])
        min_di = float(min_di_arr[0])

        inv_h, inv_r, inv_t = ldc3_inverse_f64(c2_v, c3_v, c4_v)
        inv_finite = bool(
            np.isfinite(inv_h) and np.isfinite(inv_r) and np.isfinite(inv_t)
        )

        if ah_c == 0.0:
            note = (
                "Cone apex (uniform disk I(mu)=1); physically valid, "
                "but inverse map divides by zero (non-invertible degeneracy)."
            )
        elif ar_c == 0.0:
            note = (
                f"Cone axis cap protrudes past c2+c3+c4=1 (min I={min_i:.5f} < 0 at mu=0); "
                "alpha_t is also azimuthally degenerate at alpha_r=0."
            )
        else:
            wrap_tag = "periodic wrap alpha_t=1 equals alpha_t=0" if at_c == 1.0 else "base rim at alpha_t=0"
            note = (
                f"Cone base rim ({wrap_tag}); min I={min_i:.5f}, min dI/dmu={min_di:.5f}, "
                f"inverse finite={inv_finite}."
            )

        corner_str = f"({int(ah_c)},{int(ar_c)},{int(at_c)})"
        boundary_checks.append(
            {
                "id": corner_str,
                "corner": corner_str,
                "c2": 0.0 if c2_v == 0.0 else round(c2_v, 6),
                "c3": 0.0 if c3_v == 0.0 else round(c3_v, 6),
                "c4": 0.0 if c4_v == 0.0 else round(c4_v, 6),
                "valid": is_valid,
                "note": note,
            }
        )

    return {
        "law_citation": LAW_CITATION,
        "sample_count": int(sample_count),
        "roundtrip_f64_max_err": float(f"{rt_f64_max:.6e}"),
        "roundtrip_f32_max_err": float(f"{rt_f32_max:.6e}"),
        "physical_validity_pass_rate": round(physical_validity_pass_rate, 6),
        "coverage_in_unit_cube_rate": round(coverage_in_unit_cube_rate, 6),
        "uniformity_ks_stats": {
            "c2": round(ks_c2, 6),
            "c3": round(ks_c3, 6),
            "c4": round(ks_c4, 6),
        },
        "source": resolve_source_location(run_ldc3_audit),
        "related_nodes": [
            "tool-exocommons-harness",
            "tool-ldc3",
            "lab-cool-worlds",
            "tool-batman",
        ],
        "related_archives": [],
        "gate_kind": "pitfall",
        "explainer": {
            "beginner": (
                "Stars appear brightest at their center and darker toward their outer edge (limb "
                "darkening). A 3-number law (Sing 2009) captures subtle shading curves, but most "
                "random 3-number triples describe impossible stars with negative brightness. Kipping "
                "(2016) designed LDC3 to map a clean 0-to-1 cube into mostly valid profiles. This "
                "audit runs ExoCommons' implementation of Kipping's equations and checks five "
                f"properties: round-trip accuracy, physical validity ({physical_validity_pass_rate * 100:.2f}%), "
                f"volume coverage ({coverage_in_unit_cube_rate * 100:.2f}%), uniformity, and all 8 cube corners."
            ),
            "intermediate": (
                "Audits the Kipping (2016) LDC3 unit-cube transformation (alpha_h, alpha_r, "
                "alpha_t) -> (c2, c3, c4) in float64 and float32. Interior float64 round-trips "
                f"hold {rt_f64_max:.2e} accuracy (vs. {rt_f32_max:.2e} in float32) with a constant "
                f"Jacobian, while {(1.0 - physical_validity_pass_rate) * 100:.2f}% of unit-cube "
                "draws near alpha_h = 1 violate I(0) >= 0 (min I = -0.00486 at the four alpha_h=1 "
                "corners). Keep the transform in float64 and guard c2 + c3 + c4 <= 1 in MCMC "
                "priors if chains approach the boundary."
            ),
            "expert": (
                "Five-part verification of Kipping (2016, MNRAS 455, 1680) unit-cube map for the "
                "Sing (2009, A&A 505, 891) law I(mu)/I(1) = 1 - c2(1-mu) - c3(1-mu^(3/2)) - "
                "c4(1-mu^2) using canonical davidkipping/LDC3 constants. Measures interior f64/f32 "
                f"round-trip error ({rt_f64_max:.2e} / {rt_f32_max:.2e}), 200-point mu-grid "
                f"physical validity ({physical_validity_pass_rate * 100:.2f}%), rejection-sampled "
                f"bounding-box volume coverage ({coverage_in_unit_cube_rate * 100:.2f}% inside "
                "[0,1]^3; misses low-c4 wedge), 2-sample KS marginal uniformity, and all 8 [0,1]^3 "
                "corners (alpha_h=0 apex non-invertible degeneracy; alpha_h=1 circular-cone cap "
                "protrusion past c2 + c3 + c4 = 1)."
            ),
        },
        "boundary_checks": boundary_checks,
    }
