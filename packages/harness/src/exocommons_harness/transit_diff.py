"""Differential verification benchmarks for exoplanet transit occultation models.

Compares multiple quadratic limb-darkening forward models against the 50-digit
mpmath oracle across pathological geometric regimes and a dense separation profile:
  - mandel_agol_f64: Analytical Mandel & Agol (2002) in IEEE-754 float64 using
    SciPy complete elliptic integrals and Carlson symmetric forms.
  - mandel_agol_f32: Naive IEEE-754 float32 Mandel & Agol (2002) using strict
    float32 Bulirsch cel elliptic integrals (reproducing the default JAX float32
    numerical precision pitfall).
  - gauss_legendre_f64: Fast vectorized 64-node cosine-substituted Gauss-Legendre
    quadrature in float64.
  - Optional adapters for batman and jaxoplanet when installed in the environment.
"""

from __future__ import annotations

import importlib.util
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy import special

from exocommons_harness.oracle import DEFAULT_DPS, occultation_flux_quadratic_mp

# Precomputed 64-node Gauss-Legendre rule on [-1, 1] mapped to t in [0, pi].
_GL_NODES_X, _GL_WEIGHTS_X = np.polynomial.legendre.leggauss(64)
_GL_T = 0.5 * np.pi * (_GL_NODES_X + 1.0)
_GL_COS_T = np.cos(_GL_T)
_GL_SIN_T = np.sin(_GL_T)
_GL_W_SIN_T = (0.5 * np.pi) * _GL_WEIGHTS_X * _GL_SIN_T

# Scientific accuracy gate threshold (parts per million relative flux).
ACCURACY_GATE_PPM = 1.0


def _pi_gr_f64(n_gr: float, m: float) -> float:
    """Complete elliptic integral of the 3rd kind (Gradshteyn & Ryzhik convention).

    Computes integral_0^(pi/2) dtheta / ((1 + n_gr * sin^2(theta)) * sqrt(1 - m * sin^2(theta)))
    via Carlson symmetric elliptic integrals R_F and R_J.
    """
    one_m_m = 1.0 - m
    rf = float(special.elliprf(0.0, one_m_m, 1.0))
    rj = float(special.elliprj(0.0, one_m_m, 1.0, 1.0 + n_gr))
    return rf - (n_gr / 3.0) * rj


def mandel_agol_f64_scalar(z: float, p: float, u1: float, u2: float) -> float:
    """Analytical Mandel & Agol (2002) quadratic occultation flux in float64."""
    z = float(z)
    p = float(p)
    u1 = float(u1)
    u2 = float(u2)

    if p <= 0.0 or z >= 1.0 + p:
        return 1.0
    if p >= 1.0 and z <= p - 1.0:
        return 0.0

    c2 = u1 + 2.0 * u2
    c4 = -u2
    omega4 = 1.0 - u1 / 3.0 - u2 / 6.0

    a = (z - p) ** 2
    b = (z + p) ** 2
    q = p * p - z * z

    # Uniform-disk deficit (lambda^e) and quadratic r^2 moment (eta^d).
    if z <= 1.0 - p:
        le = p * p
        eta = 0.5 * p * p * (p * p + 2.0 * z * z)
    else:
        k0_arg = np.clip((p * p + z * z - 1.0) / (2.0 * p * z), -1.0, 1.0)
        k1_arg = np.clip((1.0 - p * p + z * z) / (2.0 * z), -1.0, 1.0)
        k0 = float(np.arccos(k0_arg))
        k1 = float(np.arccos(k1_arg))
        arg_e = max(0.0, 4.0 * z * z - (1.0 + z * z - p * p) ** 2)
        le = (p * p * k0 + k1 - 0.5 * np.sqrt(arg_e)) / np.pi
        eta2 = 0.5 * p * p * (p * p + 2.0 * z * z)
        arg_eta = max(0.0, (1.0 - a) * (b - 1.0))
        eta = (
            k1
            + 2.0 * eta2 * k0
            - 0.25 * (1.0 + 5.0 * p * p + z * z) * np.sqrt(arg_eta)
        ) / (2.0 * np.pi)

    # Linear mu-weighted term I_lin = lambda^d + (2/3)*Theta(p - z).
    if z == 0.0:
        ilin = (2.0 / 3.0) * (1.0 - (1.0 - p * p) ** 1.5)
    elif z == p:
        if p == 0.5:
            ilin = 1.0 / 3.0 - 4.0 / (9.0 * np.pi)
        elif p < 0.5:
            m = 4.0 * p * p
            ilin = 1.0 / 3.0 + (2.0 / (9.0 * np.pi)) * (
                4.0 * (2.0 * p * p - 1.0) * float(special.ellipe(m))
                + (1.0 - 4.0 * p * p) * float(special.ellipk(m))
            )
        else:
            m = 1.0 / (4.0 * p * p)
            ilin = (
                1.0 / 3.0
                + (16.0 * p / (9.0 * np.pi))
                * (2.0 * p * p - 1.0)
                * float(special.ellipe(m))
                - ((1.0 - 4.0 * p * p) * (3.0 - 8.0 * p * p) / (9.0 * np.pi * p))
                * float(special.ellipk(m))
            )
    elif z == 1.0 - p:
        ilin = (2.0 / (3.0 * np.pi)) * float(np.arccos(1.0 - 2.0 * p)) - (
            4.0 / (9.0 * np.pi)
        ) * (3.0 + 2.0 * p - 8.0 * p * p) * np.sqrt(p * (1.0 - p))
    elif z > abs(1.0 - p):
        # Case 2: limb crossing (a < 1 < b).
        m = (1.0 - a) / (4.0 * z * p)
        n_gr = (1.0 - a) / a
        ell_k = float(special.ellipk(m))
        ell_e = float(special.ellipe(m))
        ell_pi = _pi_gr_f64(n_gr, m)
        ld = (1.0 / (9.0 * np.pi * np.sqrt(p * z))) * (
            ((1.0 - b) * (2.0 * b + a - 3.0) - 3.0 * q * (b - 2.0)) * ell_k
            + 4.0 * p * z * (z * z + 7.0 * p * p - 4.0) * ell_e
            - 3.0 * (q / a) * ell_pi
        )
        ilin = ld + (2.0 / 3.0 if p > z else 0.0)
    else:
        # Case 3 / Case 9: planet strictly inside stellar disk (z < 1 - p).
        m = (4.0 * z * p) / (1.0 - a)
        n_gr = (b - a) / a
        ell_k = float(special.ellipk(m))
        ell_e = float(special.ellipe(m))
        ell_pi = _pi_gr_f64(n_gr, m)
        ld = (2.0 / (9.0 * np.pi * np.sqrt(1.0 - a))) * (
            (1.0 - 5.0 * z * z + p * p + q * q) * ell_k
            + (1.0 - a) * (z * z + 7.0 * p * p - 4.0) * ell_e
            - 3.0 * (q / a) * ell_pi
        )
        ilin = ld + (2.0 / 3.0 if p > z else 0.0)

    return float(1.0 - ((1.0 - c2) * le + c2 * ilin - c4 * eta) / omega4)


def mandel_agol_f64(
    z: np.ndarray | list[float],
    p: float,
    u1: float,
    u2: float,
) -> np.ndarray:
    """Evaluate analytical Mandel & Agol (2002) quadratic model in float64."""
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_arr, dtype=np.float64)
    for idx, zi in enumerate(z_arr):
        out[idx] = mandel_agol_f64_scalar(float(zi), p, u1, u2)
    return out


def _cel_f32(kc: np.float32, p: np.float32, a: np.float32, b: np.float32) -> np.float32:
    """Bulirsch (1969) complete elliptic integral cel(kc, p, a, b) in strict float32."""
    zero = np.float32(0.0)
    one = np.float32(1.0)
    two = np.float32(2.0)
    half_pi = np.float32(0.5 * np.pi)
    tol = np.float32(1e-6)

    kc = np.float32(np.abs(kc))
    if kc == zero or not np.isfinite(kc) or not np.isfinite(p) or p <= zero:
        return np.float32(np.nan)

    e = kc
    m = one
    p = np.float32(np.sqrt(p))
    b = np.float32(b / p)
    for _ in range(24):
        f = a
        a = np.float32(a + b / p)
        g = np.float32(e / p)
        b = np.float32(two * (b + f * g))
        p = np.float32(g + p)
        g = m
        m = np.float32(kc + m)
        if np.abs(np.float32(g - kc)) <= np.float32(tol * g):
            break
        kc = np.float32(two * np.sqrt(e))
        e = np.float32(kc * m)
    return np.float32(half_pi * np.float32(a * m + b) / np.float32(m * np.float32(m + p)))


def mandel_agol_f32_scalar(z: float, p: float, u1: float, u2: float) -> float:
    """Naive IEEE-754 float32 Mandel & Agol (2002) quadratic occultation flux.

    Evaluates all intermediate quantities, elliptic parameters, and subtractions
    in strict single precision (float32), reproducing the numerical cancellation
    and contact-point singularity failures encountered in default float32 JAX code.
    """
    z32 = np.float32(z)
    p32 = np.float32(p)
    u1_32 = np.float32(u1)
    u2_32 = np.float32(u2)
    zero = np.float32(0.0)
    one = np.float32(1.0)
    two = np.float32(2.0)
    three = np.float32(3.0)
    four = np.float32(4.0)
    nine = np.float32(9.0)
    pi32 = np.float32(np.pi)

    if p32 <= zero or z32 >= np.float32(one + p32):
        return float(one)
    if p32 >= one and z32 <= np.float32(p32 - one):
        return float(zero)

    c2 = np.float32(u1_32 + np.float32(two * u2_32))
    c4 = np.float32(-u2_32)
    omega4 = np.float32(one - np.float32(u1_32 / three) - np.float32(u2_32 / np.float32(6.0)))

    zm = np.float32(z32 - p32)
    zp = np.float32(z32 + p32)
    a = np.float32(zm * zm)
    b = np.float32(zp * zp)
    p2 = np.float32(p32 * p32)
    z2 = np.float32(z32 * z32)
    q = np.float32(p2 - z2)

    with np.errstate(all="ignore"):
        if z32 <= np.float32(one - p32):
            le = p2
            eta = np.float32(np.float32(0.5) * p2 * np.float32(p2 + np.float32(two * z2)))
        else:
            k0_arg = np.float32(np.float32(p2 + z2 - one) / np.float32(two * p32 * z32))
            k1_arg = np.float32(np.float32(one - p2 + z2) / np.float32(two * z32))
            k0 = np.float32(np.arccos(np.clip(k0_arg, np.float32(-1.0), one)))
            k1 = np.float32(np.arccos(np.clip(k1_arg, np.float32(-1.0), one)))
            t_e = np.float32(one + z2 - p2)
            arg_e = np.float32(np.float32(four * z2) - np.float32(t_e * t_e))
            le = np.float32(
                np.float32(p2 * k0 + k1 - np.float32(0.5) * np.sqrt(np.maximum(zero, arg_e)))
                / pi32
            )
            eta2 = np.float32(np.float32(0.5) * p2 * np.float32(p2 + np.float32(two * z2)))
            arg_eta = np.float32(np.float32(one - a) * np.float32(b - one))
            eta = np.float32(
                np.float32(
                    k1
                    + np.float32(two * eta2 * k0)
                    - np.float32(
                        np.float32(0.25)
                        * np.float32(one + np.float32(5.0) * p2 + z2)
                        * np.sqrt(np.maximum(zero, arg_eta))
                    )
                )
                / np.float32(two * pi32)
            )

        if z32 == zero:
            ilin = np.float32((two / three) * np.float32(one - np.power(np.float32(one - p2), np.float32(1.5))))
        elif z32 == p32:
            if p32 == np.float32(0.5):
                ilin = np.float32(one / three - four / np.float32(nine * pi32))
            elif p32 < np.float32(0.5):
                m = np.float32(four * p2)
                kc = np.float32(np.sqrt(np.float32(one - m)))
                ell_k = _cel_f32(kc, one, one, one)
                ell_e = _cel_f32(kc, one, one, np.float32(one - m))
                ilin = np.float32(
                    one / three
                    + np.float32(two / np.float32(nine * pi32))
                    * np.float32(
                        np.float32(four * np.float32(two * p2 - one) * ell_e)
                        + np.float32(np.float32(one - m) * ell_k)
                    )
                )
            else:
                m = np.float32(one / np.float32(four * p2))
                kc = np.float32(np.sqrt(np.float32(one - m)))
                ell_k = _cel_f32(kc, one, one, one)
                ell_e = _cel_f32(kc, one, one, np.float32(one - m))
                ilin = np.float32(
                    one / three
                    + np.float32(
                        np.float32(np.float32(16.0) * p32 / np.float32(nine * pi32))
                        * np.float32(two * p2 - one)
                        * ell_e
                    )
                    - np.float32(
                        np.float32(
                            np.float32(one - four * p2)
                            * np.float32(three - np.float32(8.0) * p2)
                            / np.float32(nine * pi32 * p32)
                        )
                        * ell_k
                    )
                )
        elif z32 == np.float32(one - p32):
            ilin = np.float32(
                np.float32(two / np.float32(three * pi32))
                * np.float32(np.arccos(np.float32(one - two * p32)))
                - np.float32(four / np.float32(nine * pi32))
                * np.float32(three + two * p32 - np.float32(8.0) * p2)
                * np.float32(np.sqrt(np.float32(p32 * np.float32(one - p32))))
            )
        elif z32 > np.float32(np.abs(np.float32(one - p32))):
            # Naive Case 2 evaluation in float32 (prone to cancellation / NaN near z=p and z=1-p).
            m = np.float32(np.float32(one - a) / np.float32(four * z32 * p32))
            kc = np.float32(np.sqrt(np.float32(one - m)))
            n_gr = np.float32(np.float32(one - a) / a)
            ell_k = _cel_f32(kc, one, one, one)
            ell_e = _cel_f32(kc, one, one, np.float32(one - m))
            ell_pi = _cel_f32(kc, np.float32(one + n_gr), one, one)
            term1 = np.float32(
                np.float32(
                    np.float32(one - b) * np.float32(two * b + a - three)
                    - np.float32(three * q * np.float32(b - two))
                )
                * ell_k
            )
            term2 = np.float32(
                np.float32(four * p32 * z32 * np.float32(z2 + np.float32(7.0) * p2 - four))
                * ell_e
            )
            term3 = np.float32(np.float32(three * np.float32(q / a)) * ell_pi)
            ld = np.float32(
                np.float32(term1 + term2 - term3)
                / np.float32(nine * pi32 * np.sqrt(np.float32(p32 * z32)))
            )
            ilin = np.float32(ld + (np.float32(two / three) if p32 > z32 else zero))
        else:
            # Naive Case 3 / 9 evaluation in float32.
            m = np.float32(np.float32(four * z32 * p32) / np.float32(one - a))
            kc = np.float32(np.sqrt(np.float32(one - m)))
            n_gr = np.float32(np.float32(b - a) / a)
            ell_k = _cel_f32(kc, one, one, one)
            ell_e = _cel_f32(kc, one, one, np.float32(one - m))
            ell_pi = _cel_f32(kc, np.float32(one + n_gr), one, one)
            term1 = np.float32(
                np.float32(one - np.float32(5.0) * z2 + p2 + np.float32(q * q)) * ell_k
            )
            term2 = np.float32(
                np.float32(np.float32(one - a) * np.float32(z2 + np.float32(7.0) * p2 - four))
                * ell_e
            )
            term3 = np.float32(np.float32(three * np.float32(q / a)) * ell_pi)
            ld = np.float32(
                np.float32(two * np.float32(term1 + term2 - term3))
                / np.float32(nine * pi32 * np.sqrt(np.float32(one - a)))
            )
            ilin = np.float32(ld + (np.float32(two / three) if p32 > z32 else zero))

        flux32 = np.float32(
            one
            - np.float32(
                np.float32(np.float32(one - c2) * le)
                + np.float32(c2 * ilin)
                - np.float32(c4 * eta)
            )
            / omega4
        )
    return float(flux32)


def mandel_agol_f32(
    z: np.ndarray | list[float],
    p: float,
    u1: float,
    u2: float,
) -> np.ndarray:
    """Evaluate naive float32 Mandel & Agol (2002) quadratic model."""
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_arr, dtype=np.float64)
    for idx, zi in enumerate(z_arr):
        out[idx] = mandel_agol_f32_scalar(float(zi), p, u1, u2)
    return out


def _quadratic_annulus_f64(r_full: np.ndarray, u1: float, u2: float) -> np.ndarray:
    """Cancellation-free vectorized analytical full-annulus flux in float64."""
    r2 = r_full * r_full
    mu0 = np.sqrt(np.maximum(0.0, (1.0 - r_full) * (1.0 + r_full)))
    one_m_mu0 = r2 / (1.0 + mu0)
    one_m_mu0_3 = one_m_mu0 * (1.0 + mu0 + mu0 * mu0)
    one_m_mu0_4 = r2 * (1.0 + mu0 * mu0)

    term_1 = r2
    term_u1 = r2 - (2.0 / 3.0) * one_m_mu0_3
    term_u2 = r2 - (4.0 / 3.0) * one_m_mu0_3 + 0.5 * one_m_mu0_4
    return np.pi * (term_1 - u1 * term_u1 - u2 * term_u2)


def gauss_legendre_f64(
    z: np.ndarray | list[float],
    p: float,
    u1: float,
    u2: float,
) -> np.ndarray:
    """Fast vectorized 64-node cosine-substituted Gauss-Legendre occultation model (f64)."""
    z_arr = np.asarray(z, dtype=np.float64)
    p = float(p)
    u1 = float(u1)
    u2 = float(u2)

    out = np.ones_like(z_arr, dtype=np.float64)
    if p <= 0.0:
        return out

    f_star = np.pi * (1.0 - u1 / 3.0 - u2 / 6.0)

    # Fully eclipsed star when p >= 1 and z <= p - 1.
    full_eclipse = (p >= 1.0) & (z_arr <= p - 1.0)
    out[full_eclipse] = 0.0

    active = (~full_eclipse) & (z_arr < 1.0 + p)
    if not np.any(active):
        return out

    za = z_arr[active]
    f_occ = np.zeros_like(za)

    # Full inner annulus [0, min(1, p - z)] for z < p.
    has_inner = za < p
    if np.any(has_inner):
        rf = np.minimum(1.0, p - za[has_inner])
        f_occ[has_inner] += _quadratic_annulus_f64(rf, u1, u2)

    # Partial overlap annulus [|z - p|, min(1, z + p)] for z > 0.
    r_a = np.abs(za - p)
    r_b = np.minimum(1.0, za + p)
    has_partial = (za > 0.0) & (r_a < r_b)
    if np.any(has_partial):
        zp_sub = za[has_partial][:, None]
        ra_sub = r_a[has_partial][:, None]
        rb_sub = r_b[has_partial][:, None]
        half_len = 0.5 * (rb_sub - ra_sub)
        mid = 0.5 * (ra_sub + rb_sub)

        # Cosine substitution eliminates endpoint sqrt singularities at r_a, r_b, and r = 1.
        r = mid - half_len * _GL_COS_T[None, :]
        mu = np.sqrt(np.maximum(0.0, (1.0 - r) * (1.0 + r)))
        one_m_mu = 1.0 - mu
        intensity = 1.0 - u1 * one_m_mu - u2 * one_m_mu * one_m_mu

        # Half-angle atan2 overlap angle.
        num_sq = np.maximum(0.0, (p + zp_sub - r) * (p + r - zp_sub))
        den_sq = np.maximum(0.0, (r + zp_sub - p) * (r + zp_sub + p))
        theta = 2.0 * np.arctan2(np.sqrt(num_sq), np.sqrt(den_sq))

        integrand = 2.0 * r * intensity * theta
        # dr = half_len * sin(t) * dt, with _GL_W_SIN_T = (pi/2) * w_x * sin(t).
        f_occ[has_partial] += np.sum(integrand * (half_len * _GL_W_SIN_T[None, :]), axis=1)

    out[active] = 1.0 - f_occ / f_star
    return out


def detect_optional_adapters() -> list[str]:
    """Return installed optional transit modeling libraries without failing if absent."""
    found: list[str] = []
    for pkg in ("batman", "jaxoplanet"):
        if importlib.util.find_spec(pkg) is not None:
            found.append(pkg)
    return found


def _build_optional_model_callables() -> list[tuple[str, str, Callable[[np.ndarray, float, float, float], np.ndarray]]]:
    """Construct callables for optional installed transit packages (batman, jaxoplanet)."""
    adapters: list[tuple[str, str, Callable[[np.ndarray, float, float, float], np.ndarray]]] = []

    if importlib.util.find_spec("batman") is not None:
        try:
            import batman  # type: ignore[import-not-found]

            def _run_batman(z: np.ndarray, p: float, u1: float, u2: float) -> np.ndarray:
                z_arr = np.asarray(z, dtype=np.float64)
                # Construct an equivalent face-on circular orbit mapping t -> z(t).
                params = batman.TransitParams()
                params.t0 = 0.0
                params.per = 2.0 * np.pi
                params.rp = float(p)
                params.a = 100.0
                params.inc = 90.0
                params.ecc = 0.0
                params.w = 90.0
                params.limb_dark = "quadratic"
                params.u = [float(u1), float(u2)]
                # For small sin(t) = z / a: t = arcsin(z / a)
                t = np.arcsin(np.clip(z_arr / params.a, -1.0, 1.0))
                model = batman.TransitModel(params, t)
                return np.asarray(model.light_curve(params), dtype=np.float64)

            adapters.append(("batman", "f64", _run_batman))
        except Exception:
            pass

    if importlib.util.find_spec("jaxoplanet") is not None:
        try:
            import jax  # type: ignore[import-not-found]
            from jaxoplanet.core.limb_dark import light_curve  # type: ignore[import-not-found]

            def _run_jaxoplanet(z: np.ndarray, p: float, u1: float, u2: float) -> np.ndarray:
                z_arr = np.asarray(z, dtype=np.float64)
                res = 1.0 + np.asarray(light_curve([float(u1), float(u2)], z_arr, float(p)), dtype=np.float64)
                return res

            dtype_tag = "f64" if jax.config.jax_enable_x64 else "f32"
            adapters.append(("jaxoplanet", dtype_tag, _run_jaxoplanet))
        except Exception:
            pass

    return adapters


@dataclass(frozen=True)
class PathologicalRegime:
    id: str
    label: str
    p: float
    z_description: str
    u1: float
    u2: float
    z_points: tuple[float, ...]


def build_pathological_regimes() -> list[PathologicalRegime]:
    """Define the 8 pathological transit verification regimes."""
    return [
        PathologicalRegime(
            id="center_z0",
            label="Exact center (z = 0)",
            p=0.1,
            z_description="z = 0 and micro-offset neighborhood [0, 1e-12, 1e-8]",
            u1=0.3,
            u2=0.2,
            z_points=(0.0, 1e-12, 1e-8, 1e-5),
        ),
        PathologicalRegime(
            id="inner_tangency_z_eq_p",
            label="Inner tangency singularity (z = p)",
            p=0.1,
            z_description="z = p +/- {0, 1e-12, 1e-10, 1e-8, 1e-7, 1e-5} around elliptic Pi pole",
            u1=0.3,
            u2=0.2,
            z_points=(
                0.1 - 1e-5,
                0.1 - 1e-7,
                0.1 - 1e-8,
                0.1 - 1e-10,
                0.1 - 1e-12,
                0.1,
                0.1 + 1e-12,
                0.1 + 1e-10,
                0.1 + 1e-8,
                0.1 + 1e-7,
                0.1 + 1e-5,
            ),
        ),
        PathologicalRegime(
            id="second_third_contact",
            label="2nd/3rd contact (z = 1 - p)",
            p=0.1,
            z_description="z = (1 - p) +/- {0, 1e-10, 1e-7, 1e-6, 1e-4} around k -> 1 singularity",
            u1=0.3,
            u2=0.2,
            z_points=(
                0.9 - 1e-4,
                0.9 - 1e-6,
                0.9 - 1e-7,
                0.9 - 1e-10,
                0.9,
                0.9 + 1e-10,
                0.9 + 1e-7,
                0.9 + 1e-6,
                0.9 + 1e-4,
            ),
        ),
        PathologicalRegime(
            id="first_fourth_contact",
            label="1st/4th contact (z = 1 + p)",
            p=0.1,
            z_description="z = (1 + p) +/- {0, 1e-9, 1e-6, 1e-3} limb entry/exit",
            u1=0.3,
            u2=0.2,
            z_points=(
                1.1 - 1e-3,
                1.1 - 1e-6,
                1.1 - 1e-9,
                1.1,
                1.1 + 1e-9,
                1.1 + 1e-6,
            ),
        ),
        PathologicalRegime(
            id="large_companion_p05",
            label="Triple confluence (p = 0.5, z = p = 1 - p)",
            p=0.5,
            z_description="p = 0.5 spanning z = 0, z = 0.5 +/- {0, 1e-10, 1e-7, 1e-5, 1e-4}, and limb",
            u1=0.3,
            u2=0.2,
            z_points=(
                0.0,
                0.25,
                0.5 - 1e-4,
                0.5 - 1e-5,
                0.5 - 1e-7,
                0.5 - 1e-10,
                0.5,
                0.5 + 1e-10,
                0.5 + 1e-7,
                0.5 + 1e-5,
                0.5 + 1e-4,
                1.0,
                1.499,
            ),
        ),
        PathologicalRegime(
            id="small_terrestrial_p0001",
            label="Small terrestrial planet (p = 0.001)",
            p=0.001,
            z_description="p = 0.001 (~1.15 ppm depth) across center, z = p, disk, and limb",
            u1=0.3,
            u2=0.2,
            z_points=(
                0.0,
                0.001 - 1e-7,
                0.001,
                0.001 + 1e-7,
                0.5,
                0.999,
                1.0,
                1.0005,
            ),
        ),
        PathologicalRegime(
            id="companion_gt_star_p115",
            label="Companion larger than star (p = 1.15)",
            p=1.15,
            z_description="p = 1.15 eclipsing binary across total eclipse, z = p - 1, z = p, and limb",
            u1=0.3,
            u2=0.2,
            z_points=(
                0.0,
                0.15,
                0.15 + 1e-7,
                0.5,
                1.15 - 1e-7,
                1.15,
                1.15 + 1e-7,
                1.8,
                2.149,
            ),
        ),
        PathologicalRegime(
            id="grazing_b095",
            label="Grazing geometry (b = 0.95)",
            p=0.1,
            z_description="Grazing transit chord z = sqrt(0.95^2 + x^2) from z = 0.95 to 1.099",
            u1=0.3,
            u2=0.2,
            z_points=tuple(
                float(np.sqrt(0.95**2 + x**2))
                for x in (0.0, 0.05, 0.15, 0.25, 0.35, 0.45, 0.52, 0.55)
            ),
        ),
    ]


def build_z_profile_grid(p: float = 0.1) -> np.ndarray:
    """Build a dense 80-point separation grid concentrated near z = p and z = 1 +/- p."""
    base = np.linspace(0.0, 1.0 + p + 0.05, 42)
    near_p = p + np.array(
        [-5e-3, -1e-3, -1e-5, -1e-7, -1e-8, -1e-10, -1e-12, 0.0, 1e-12, 1e-10, 1e-8, 1e-7, 1e-5, 1e-3, 5e-3]
    )
    near_c23 = (1.0 - p) + np.array(
        [-5e-3, -1e-3, -1e-5, -1e-7, -1e-10, 0.0, 1e-10, 1e-7, 1e-5, 1e-3, 5e-3]
    )
    near_c14 = (1.0 + p) + np.array(
        [-5e-3, -1e-3, -1e-5, -1e-7, -1e-9, 0.0, 1e-9, 1e-5, 1e-3, 5e-3]
    )
    extra = np.array([1e-6, 0.05, 0.5, 0.95, 1.0, 1.05])
    merged = np.concatenate([base, near_p, near_c23, near_c14, extra])
    merged = merged[(merged >= 0.0) & (merged <= 1.0 + p + 0.05)]
    # Keep distinct points down to 1e-12 so near-contact offsets stay separate.
    merged.sort()
    dedup = [float(merged[0])]
    for val in merged[1:]:
        if abs(float(val) - dedup[-1]) > 1e-13:
            dedup.append(float(val))
    return np.asarray(dedup, dtype=np.float64)


def _time_model(
    fn: Callable[[np.ndarray, float, float, float], np.ndarray],
    z_arr: np.ndarray,
    p: float,
    u1: float,
    u2: float,
    min_repeats: int = 5,
) -> tuple[np.ndarray, float]:
    """Run model once for values and time repeated evaluations in microseconds per point."""
    values = fn(z_arr, p, u1, u2)
    # Benchmark loop for stable timing.
    n_pts = max(1, len(z_arr))
    repeats = min_repeats
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn(z_arr, p, u1, u2)
    elapsed = time.perf_counter() - t0
    if elapsed < 0.005:
        scale = max(2, int(0.01 / max(elapsed, 1e-6)))
        scale = min(scale, 200)
        t0 = time.perf_counter()
        for _ in range(scale):
            fn(z_arr, p, u1, u2)
        elapsed = time.perf_counter() - t0
        repeats = scale
    eval_us = (elapsed / (repeats * n_pts)) * 1e6
    return values, float(eval_us)


def _safe_error_ppm(val: float, ref: float) -> float | None:
    if not np.isfinite(val):
        return None
    return float(abs(val - ref) * 1e6)


def run_transit_benchmarks(dps: int = DEFAULT_DPS) -> dict[str, Any]:
    """Execute the full differential transit accuracy benchmark suite."""
    models: list[tuple[str, str, Callable[[np.ndarray, float, float, float], np.ndarray]]] = [
        ("mandel_agol_f64", "f64", mandel_agol_f64),
        ("mandel_agol_f32", "f32", mandel_agol_f32),
        ("gauss_legendre_f64", "f64", gauss_legendre_f64),
    ]
    models.extend(_build_optional_model_callables())

    regimes_out: list[dict[str, Any]] = []
    for regime in build_pathological_regimes():
        z_arr = np.asarray(regime.z_points, dtype=np.float64)
        oracle_mp = [
            occultation_flux_quadratic_mp(float(zi), regime.p, regime.u1, regime.u2, dps=dps)
            for zi in z_arr
        ]
        oracle_f64 = np.asarray([float(v) for v in oracle_mp], dtype=np.float64)

        model_rows: list[dict[str, Any]] = []
        for name, dtype_tag, fn in models:
            pred, eval_us = _time_model(fn, z_arr, regime.p, regime.u1, regime.u2)
            finite_mask = np.isfinite(pred)
            nan_count = int(np.sum(~finite_mask))
            if np.any(finite_mask):
                errs_ppm = np.abs(pred[finite_mask] - oracle_f64[finite_mask]) * 1e6
                max_err = float(np.max(errs_ppm))
                med_err = float(np.median(errs_ppm))
            else:
                max_err = None
                med_err = None

            passed = (
                nan_count == 0
                and max_err is not None
                and max_err <= ACCURACY_GATE_PPM
            )
            model_rows.append(
                {
                    "name": name,
                    "dtype": dtype_tag,
                    "max_error_ppm": round(max_err, 6) if max_err is not None else None,
                    "median_error_ppm": round(med_err, 6) if med_err is not None else None,
                    "nan_count": nan_count,
                    "eval_us": round(eval_us, 3),
                    "pass": bool(passed),
                }
            )

        regimes_out.append(
            {
                "id": regime.id,
                "label": regime.label,
                "p": regime.p,
                "z_description": regime.z_description,
                "u1": regime.u1,
                "u2": regime.u2,
                "models": model_rows,
            }
        )

    # Dense z_profile for p = 0.1, u1 = 0.3, u2 = 0.2.
    p_prof, u1_prof, u2_prof = 0.1, 0.3, 0.2
    z_grid = build_z_profile_grid(p=p_prof)
    oracle_prof = np.asarray(
        [
            float(occultation_flux_quadratic_mp(float(zi), p_prof, u1_prof, u2_prof, dps=dps))
            for zi in z_grid
        ],
        dtype=np.float64,
    )
    ma64_prof = mandel_agol_f64(z_grid, p_prof, u1_prof, u2_prof)
    ma32_prof = mandel_agol_f32(z_grid, p_prof, u1_prof, u2_prof)
    gl64_prof = gauss_legendre_f64(z_grid, p_prof, u1_prof, u2_prof)

    z_profile_out: list[dict[str, Any]] = []
    for zi, ref, v64, v32, vgl in zip(z_grid, oracle_prof, ma64_prof, ma32_prof, gl64_prof):
        e64 = _safe_error_ppm(float(v64), float(ref))
        e32 = _safe_error_ppm(float(v32), float(ref))
        egl = _safe_error_ppm(float(vgl), float(ref))
        z_profile_out.append(
            {
                "z": float(zi),
                "oracle_flux": round(float(ref), 12),
                "ma_f64_err_ppm": round(e64, 6) if e64 is not None else None,
                "ma_f32_err_ppm": round(e32, 6) if e32 is not None else None,
                "gl_f64_err_ppm": round(egl, 6) if egl is not None else None,
            }
        )

    return {
        "regimes": regimes_out,
        "z_profile": z_profile_out,
    }
