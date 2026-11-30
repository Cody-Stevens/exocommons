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
from exocommons_harness.source_meta import make_implementation_meta, resolve_source_location

# Precomputed 64-node Gauss-Legendre rule on [-1, 1] mapped to t in [0, pi].
_GL_NODES_X, _GL_WEIGHTS_X = np.polynomial.legendre.leggauss(64)
_GL_T = 0.5 * np.pi * (_GL_NODES_X + 1.0)
_GL_COS_T = np.cos(_GL_T)
_GL_SIN_T = np.sin(_GL_T)
_GL_W_SIN_T = (0.5 * np.pi) * _GL_WEIGHTS_X * _GL_SIN_T

# Scientific accuracy gate threshold (parts per million relative flux).
ACCURACY_GATE_PPM = 1.0

# Regimes where textbook (q/a)*Pi evaluation in float64 Mandel-Agol (2002)
# exhibits known near-pole cancellation (deliberate pitfall checks).
MA_F64_SINGULARITY_REGIMES = frozenset({"inner_tangency_z_eq_p", "large_companion_p05"})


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


def _eval_batman_adapter(z: np.ndarray, p: float, u1: float, u2: float) -> np.ndarray:
    """Evaluate optional external batman TransitModel adapter on a face-on circular orbit."""
    import batman  # type: ignore[import-not-found]

    z_arr = np.asarray(z, dtype=np.float64)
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
    t = np.arcsin(np.clip(z_arr / params.a, -1.0, 1.0))
    model = batman.TransitModel(params, t)
    return np.asarray(model.light_curve(params), dtype=np.float64)


def _eval_jaxoplanet_adapter(z: np.ndarray, p: float, u1: float, u2: float) -> np.ndarray:
    """Evaluate optional external jaxoplanet quadratic limb-darkening light_curve adapter."""
    from jaxoplanet.core.limb_dark import light_curve  # type: ignore[import-not-found]

    z_arr = np.asarray(z, dtype=np.float64)
    return 1.0 + np.asarray(light_curve([float(u1), float(u2)], z_arr, float(p)), dtype=np.float64)


@dataclass(frozen=True)
class _ModelSpec:
    name: str
    dtype: str
    fn: Callable[[np.ndarray, float, float, float], np.ndarray]
    impl_obj: Any
    impl_kind: str
    upstream_node: str


def _build_optional_model_specs() -> list[_ModelSpec]:
    """Construct model specs for optional installed transit packages (batman, jaxoplanet)."""
    adapters: list[_ModelSpec] = []

    if importlib.util.find_spec("batman") is not None:
        try:
            import batman  # noqa: F401  # type: ignore[import-not-found]

            adapters.append(
                _ModelSpec(
                    name="batman",
                    dtype="f64",
                    fn=_eval_batman_adapter,
                    impl_obj=_eval_batman_adapter,
                    impl_kind="external_adapter",
                    upstream_node="tool-batman",
                )
            )
        except Exception:
            pass

    if importlib.util.find_spec("jaxoplanet") is not None:
        try:
            import jax  # type: ignore[import-not-found]
            from jaxoplanet.core.limb_dark import light_curve  # noqa: F401  # type: ignore[import-not-found]

            dtype_tag = "f64" if jax.config.jax_enable_x64 else "f32"
            adapters.append(
                _ModelSpec(
                    name="jaxoplanet",
                    dtype=dtype_tag,
                    fn=_eval_jaxoplanet_adapter,
                    impl_obj=_eval_jaxoplanet_adapter,
                    impl_kind="external_adapter",
                    upstream_node="lib-jaxoplanet",
                )
            )
        except Exception:
            pass

    return adapters


def _model_gate_kind(model_name: str, dtype_tag: str, regime_id: str) -> str:
    """Classify each (model, regime) evaluation as a reference gate or known pitfall demo."""
    if model_name == "gauss_legendre_f64":
        return "reference"
    if model_name == "mandel_agol_f32":
        return "pitfall"
    if model_name == "mandel_agol_f64":
        return "pitfall" if regime_id in MA_F64_SINGULARITY_REGIMES else "reference"
    if model_name == "jaxoplanet" and dtype_tag == "f32":
        return "pitfall"
    return "reference"


@dataclass(frozen=True)
class PathologicalRegime:
    id: str
    label: str
    p: float
    z_description: str
    u1: float
    u2: float
    z_points: tuple[float, ...]
    related_nodes: tuple[str, ...]
    explainer: dict[str, str]


def build_pathological_regimes() -> list[PathologicalRegime]:
    """Define the 8 pathological transit verification regimes."""
    return [
        PathologicalRegime(
            id="center_z0",
            label="Exact center (z = 0)",
            p=0.1,
            z_description="z = 0 and micro-offset neighborhood [0, 1e-12, 1e-8, 1e-5]",
            u1=0.3,
            u2=0.2,
            z_points=(0.0, 1e-12, 1e-8, 1e-5),
            related_nodes=("tool-exocommons-harness", "tool-batman", "lib-jaxoplanet"),
            explainer={
                "beginner": (
                    "The planet sits directly in front of the center of the star (separation z = 0) "
                    "and then shifts by tiny steps away from center. Because the overlap is a clean "
                    "circle inside the bright stellar core, all three in-repo reference formulas stay "
                    "well below 1 part per million (ppm) error here."
                ),
                "intermediate": (
                    "Checks the z = 0 special branch and its immediate micro-offset neighborhood "
                    "(z up to 1e-5) for p = 0.1. Poorly guarded elliptic-integral code can divide by "
                    "z = 0 or jump discontinuously between the z == 0 shortcut and the general branch; "
                    "both float64 reference models stay at 0.0 ppm error."
                ),
                "expert": (
                    "Verifies continuity between the exact central occultation branch "
                    "I_lin(0) = (2/3)(1 - (1 - p^2)^(3/2)) and the Case 9 interior elliptic-integral "
                    "branch at z in {0, 1e-12, 1e-8, 1e-5} for p = 0.1, u1 = 0.3, u2 = 0.2 against "
                    "the 50-digit mpmath oracle."
                ),
            },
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
            related_nodes=("tool-exocommons-harness", "tool-batman", "lib-jaxoplanet"),
            explainer={
                "beginner": (
                    "At z = p, the planet's outer rim touches the exact center of the star. "
                    "Classic textbook transit equations divide by (z - p)^2, which shrinks toward "
                    "zero right here. In ExoCommons' in-repo single-precision (float32) model, that "
                    "creates a massive 100,962 ppm error spike; even our textbook float64 version "
                    "spikes to 12.4 ppm, while 64-node Gauss-Legendre integration avoids the division "
                    "and stays at 0.0 ppm."
                ),
                "intermediate": (
                    "Stresses the elliptic Pi pole around z = p = 0.1 down to |z - p| = 1e-12. "
                    "ExoCommons' naive float32 Mandel-Agol implementation collapses to >100,000 ppm, "
                    "and direct (q/a)*Pi evaluation in float64 peaks at 12.43 ppm. Production JAX/C "
                    "codes should enable float64 and use Bulirsch cel reformulations (Agol et al. "
                    "2020) or smooth quadrature like gauss_legendre_f64."
                ),
                "expert": (
                    "As z -> p, a = (z - p)^2 -> 0 and q = p^2 - z^2 = O(|z - p|), causing (q/a)*Pi "
                    "to form an inf * 0 cancellation in canonical Mandel & Agol (2002) Case 3/9. "
                    "Direct Carlson R_F/R_J evaluation in mandel_agol_f64_scalar peaks at 12.43 ppm "
                    "at |z - p| = 1e-12 (0 NaNs), mandel_agol_f32_scalar hits 100,961.6 ppm, and "
                    "cosine-substituted gauss_legendre_f64 holds 0.0 ppm against the 50-digit oracle."
                ),
            },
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
            related_nodes=("tool-exocommons-harness", "tool-batman", "lib-jaxoplanet"),
            explainer={
                "beginner": (
                    "Second and third contact (z = 1 - p) are the exact moments when the planet's "
                    "entire circle finishes sliding onto the star or begins leaving it. The curve "
                    "bends sharply at this corner. Both double-precision (float64) models pass with "
                    "practically zero error, while the in-repo float32 model drifts to 9.3 ppm."
                ),
                "intermediate": (
                    "Tests the ingress-end / egress-start transition at z = 1 - p = 0.9 where the "
                    "elliptic modulus m -> 1 and K(m) diverges logarithmically. Both float64 models "
                    "stay <= 1e-6 ppm with 0 NaNs; strict float32 drops to 9.34 ppm."
                ),
                "expert": (
                    "Probes the Case 2 / Case 3 branch seam at z = 1 - p +/- {0, 1e-10, 1e-7, 1e-6, "
                    "1e-4} where m = (1 - a)/(4 z p) -> 1^- (or its reciprocal in Case 3) and "
                    "K(m) ~ (1/2) ln(16/(1-m)). Both mandel_agol_f64 and gauss_legendre_f64 match the "
                    "50-digit oracle within 1e-6 ppm."
                ),
            },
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
            related_nodes=("tool-exocommons-harness", "tool-batman", "lib-jaxoplanet"),
            explainer={
                "beginner": (
                    "First and fourth contact (z = 1 + p) are the instant the planet's edge first "
                    "touches the star's outer rim and the instant it clears the star. Just inside "
                    "that edge, the blocked sliver of starlight is tiny. Float64 formulas track it "
                    "to 0.0 ppm, whereas float32 rounding adds 6.6 ppm of jitter."
                ),
                "intermediate": (
                    "Verifies smooth limb entry/exit at z = 1 + p = 1.1 down to 1e-9 offsets, where "
                    "arccos arguments approach +/-1 and sqrt((1 - a)(b - 1)) vanishes. Float64 "
                    "reference models hold 0.0 ppm; float32 peaks at 6.62 ppm."
                ),
                "expert": (
                    "Evaluates boundary clamping of k0, k1, and vanishing limb-overlap arcs at "
                    "z = 1 + p +/- {0, 1e-9, 1e-6, 1e-3} (p = 0.1, u1 = 0.3, u2 = 0.2), confirming "
                    "exact flux = 1.0 for z >= 1 + p and sub-nanoppm continuity just inside contact "
                    "in float64."
                ),
            },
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
            related_nodes=("tool-exocommons-harness", "tool-batman", "lib-jaxoplanet", "tool-triceratops"),
            explainer={
                "beginner": (
                    "When a companion is exactly half the star's radius (p = 0.5, typical of a small "
                    "eclipsing star mimicking a planet), its inner edge touches the star's center at "
                    "the exact same moment its outer edge touches the star's rim (z = 0.5). That "
                    "double coincidence makes the textbook float64 formula spike by 3.0 ppm and "
                    "float32 spike by 26.6 ppm, while Gauss-Legendre stays at 0.000005 ppm."
                ),
                "intermediate": (
                    "Tests the p = 0.5, z = 0.5 triple confluence where z = p and z = 1 - p coincide "
                    "(common in false-positive eclipsing binary fits). Direct float64 Mandel-Agol "
                    "spikes to 2.98 ppm near |z - 0.5| = 1e-10, float32 hits 26.59 ppm, and "
                    "gauss_legendre_f64 stays at 5e-6 ppm."
                ),
                "expert": (
                    "Simultaneous pole confluence (a -> 0 and m -> 1) at p = 0.5, z = 0.5 +/- "
                    "{0, 1e-10, 1e-7, 1e-5, 1e-4}. Textbook Mandel & Agol (2002) Case 6 exact value "
                    "1/3 - 4/(9*pi) holds at z == 0.5, but direct Case 2/3 evaluation within 1e-10 "
                    "of z = 0.5 suffers 2.98 ppm cancellation in float64 (26.59 ppm in float32), "
                    "whereas cosine-substituted 64-node GL remains <= 5e-6 ppm."
                ),
            },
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
            related_nodes=(
                "tool-exocommons-harness",
                "mission-plato",
                "mission-kepler-k2",
                "lib-jaxoplanet",
                "tool-batman",
            ),
            explainer={
                "beginner": (
                    "A Moon- to Mars-sized planet (p = 0.001, one thousandth of the star's width) "
                    "dims its star by only about 1.15 ppm. In single precision (float32), rounding "
                    "error alone reaches 49 ppm, over 40 times larger than the entire planet signal! "
                    "Both float64 models resolve this tiny dip to better than 0.00001 ppm."
                ),
                "intermediate": (
                    "Demonstrates catastrophic loss of significance for ultra-shallow terrestrial "
                    "transits (depth ~1.15 ppm at p = 0.001): float32 ULP spacing around flux = 1.0 "
                    "is ~0.12 ppm and cancellation in elliptic terms pushes mandel_agol_f32 error to "
                    "49.0 ppm. Always enable float64 (jax_enable_x64=True) for rocky-planet fits."
                ),
                "expert": (
                    "At p = 1e-3 (p^2 = 1e-6, central limb-darkened depth 1.1538 ppm for u1 = 0.3, "
                    "u2 = 0.2), binary32 evaluation suffers both unit-roundoff quantization (eps ~ "
                    "1.19e-7) and subtractive cancellation in 1 - (1 - p^2)^(3/2) and Case 2/9 terms, "
                    "yielding 48.96 ppm peak error vs. <= 3e-6 ppm for mandel_agol_f64 and 0.0 ppm "
                    "for gauss_legendre_f64."
                ),
            },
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
            related_nodes=("tool-exocommons-harness", "tool-triceratops", "tool-batman", "lib-jaxoplanet"),
            explainer={
                "beginner": (
                    "Sometimes the transiting object is bigger than the star itself (p = 1.15, such "
                    "as a larger companion star in an eclipsing binary or a white dwarf eclipsed by "
                    "a giant planet). At center the star is completely blocked (flux = 0). Float64 "
                    "models handle total eclipse and limb exit cleanly (<= 0.026 ppm), whereas "
                    "float32 explodes to 81,939 ppm near z = p."
                ),
                "intermediate": (
                    "Exercises the p > 1 eclipsing-binary branch (total eclipse for z <= p - 1 = 0.15 "
                    "plus z = p = 1.15 and limb exit up to z = 2.149), which false-positive vetting "
                    "codes like TRICERATOPS evaluate routinely. Both float64 models pass easily "
                    "(0.026 ppm for mandel_agol_f64, 0.0 ppm for gauss_legendre_f64), while "
                    "mandel_agol_f32 spikes to 81,939.3 ppm."
                ),
                "expert": (
                    "Verifies Mandel & Agol (2002) Cases 10/11 (complete occultation z <= p - 1), "
                    "Case 5 with p > 0.5 (m = 1/(4 p^2)), and Case 2 partial limb overlap at p = 1.15 "
                    "against the 50-digit oracle. gauss_legendre_f64 holds 0.0 ppm and "
                    "mandel_agol_f64 holds 0.026 ppm, while strict binary32 mandel_agol_f32 suffers "
                    "81,939.3 ppm cancellation near z = p = 1.15."
                ),
            },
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
            related_nodes=("tool-exocommons-harness", "tool-batman", "lib-jaxoplanet", "tool-squishyplanet"),
            explainer={
                "beginner": (
                    "In a grazing transit (impact parameter b = 0.95), the planet only clips the dim "
                    "outer edge of the star and never fully enters the disk, producing a V-shaped dip. "
                    "Because brightness changes rapidly near the star's edge, float32 crosses the "
                    "1.0 ppm error threshold (1.01 ppm), while both float64 models hold 0.0 ppm."
                ),
                "intermediate": (
                    "Tests a realistic V-shaped grazing chord (b = 0.95, p = 0.1, z in [0.95, 1.099]) "
                    "confined entirely to partial limb overlap where limb darkening is steepest. "
                    "Float64 models agree with the oracle to 0.0 ppm; float32 breaches the 1.0 ppm "
                    "gate at 1.01 ppm."
                ),
                "expert": (
                    "Evaluates Case 2 partial-occultation limb-darkening accuracy along a grazing "
                    "chord z = sqrt(0.95^2 + x^2) where mu = sqrt(1 - r^2) approaches 0 and "
                    "dI/dr diverges as (1 - r^2)^(-1/2). Cosine substitution in gauss_legendre_f64 "
                    "and float64 Carlson elliptic integrals both stay at 0.0 ppm (vs. 1.0104 ppm "
                    "for mandel_agol_f32)."
                ),
            },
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
    model_specs: list[_ModelSpec] = [
        _ModelSpec(
            name="mandel_agol_f64",
            dtype="f64",
            fn=mandel_agol_f64,
            impl_obj=mandel_agol_f64_scalar,
            impl_kind="in_repo_reference",
            upstream_node="tool-exocommons-harness",
        ),
        _ModelSpec(
            name="mandel_agol_f32",
            dtype="f32",
            fn=mandel_agol_f32,
            impl_obj=mandel_agol_f32_scalar,
            impl_kind="in_repo_reference",
            upstream_node="tool-exocommons-harness",
        ),
        _ModelSpec(
            name="gauss_legendre_f64",
            dtype="f64",
            fn=gauss_legendre_f64,
            impl_obj=gauss_legendre_f64,
            impl_kind="in_repo_reference",
            upstream_node="tool-exocommons-harness",
        ),
    ]
    model_specs.extend(_build_optional_model_specs())

    regime_source = resolve_source_location(build_pathological_regimes)

    regimes_out: list[dict[str, Any]] = []
    for regime in build_pathological_regimes():
        z_arr = np.asarray(regime.z_points, dtype=np.float64)
        oracle_mp = [
            occultation_flux_quadratic_mp(float(zi), regime.p, regime.u1, regime.u2, dps=dps)
            for zi in z_arr
        ]
        oracle_f64 = np.asarray([float(v) for v in oracle_mp], dtype=np.float64)

        model_rows: list[dict[str, Any]] = []
        for spec in model_specs:
            pred, eval_us = _time_model(spec.fn, z_arr, regime.p, regime.u1, regime.u2)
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
                    "name": spec.name,
                    "dtype": spec.dtype,
                    "max_error_ppm": round(max_err, 6) if max_err is not None else None,
                    "median_error_ppm": round(med_err, 6) if med_err is not None else None,
                    "nan_count": nan_count,
                    "eval_us": round(eval_us, 3),
                    "pass": bool(passed),
                    "gate_kind": _model_gate_kind(spec.name, spec.dtype, regime.id),
                    "implementation": make_implementation_meta(
                        spec.impl_obj,
                        kind=spec.impl_kind,
                        upstream_node=spec.upstream_node,
                    ),
                }
            )

        regimes_out.append(
            {
                "id": regime.id,
                "label": regime.label,
                "p": regime.p,
                "z_description": regime.z_description,
                "z_values": [float(zi) for zi in regime.z_points],
                "gate_ppm": float(ACCURACY_GATE_PPM),
                "u1": regime.u1,
                "u2": regime.u2,
                "source": dict(regime_source),
                "related_nodes": list(regime.related_nodes),
                "explainer": dict(regime.explainer),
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
        "source": resolve_source_location(run_transit_benchmarks),
        "related_nodes": [
            "tool-exocommons-harness",
            "tool-batman",
            "lib-jaxoplanet",
            "tool-squishyplanet",
        ],
        "related_archives": ["mast-tess"],
        "gate_kind": "reference",
        "explainer": {
            "beginner": (
                "When a planet crosses in front of its star, astronomers measure the tiny dip in "
                "starlight in parts per million (ppm) and match it against a mathematical light "
                "curve. This suite checks ExoCommons' own reference implementations of those "
                "equations against a 50-digit reference solver across 8 tricky geometric edge cases "
                "so you can see where single precision (float32) and textbook poles lose accuracy."
            ),
            "intermediate": (
                "Grades three built-in quadratic limb-darkening forward models (mandel_agol_f64, "
                "mandel_agol_f32, gauss_legendre_f64) plus any optionally installed batman or "
                "jaxoplanet adapters against a 50-digit mpmath oracle across 8 geometric stress "
                "regimes and a dense 80-point separation profile with a 1.0 ppm accuracy gate."
            ),
            "expert": (
                "Differential verification of quadratic occultation flux F(z, p; u1, u2) against "
                "50-digit mpmath tanh-sinh quadrature (oracle.occultation_flux_quadratic_mp). "
                "Separates reference accuracy gates (gauss_legendre_f64 everywhere and "
                "mandel_agol_f64 away from |z - p| <= 1e-10) from intentional pitfall checks "
                "(strict binary32 Bulirsch cel and textbook (q/a)*Pi tangency poles)."
            ),
        },
        "regimes": regimes_out,
        "z_profile": z_profile_out,
    }
