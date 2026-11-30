"""Arbitrary-precision (mpmath) exoplanet transit occultation flux oracle.

Computes reference relative stellar flux F(z, p) at arbitrary decimal precision
(default 50 digits) via exact analytical full-annulus integration plus high-precision
1D radial quadrature over the partial circle-circle overlap arc for both:
  1. Quadratic limb darkening:
       I(mu) = 1 - u1*(1 - mu) - u2*(1 - mu)^2
  2. Sing (2009) 3-parameter limb darkening:
       I(mu) = 1 - c2*(1 - mu) - c3*(1 - mu^(3/2)) - c4*(1 - mu^2)
"""

from __future__ import annotations

from typing import Callable, Iterable

import mpmath as mp

DEFAULT_DPS = 50
_GUARD_DPS = 15


def _to_mpf(value: float | int | str | mp.mpf) -> mp.mpf:
    if isinstance(value, mp.mpf):
        return value
    if isinstance(value, float):
        # Preserve exact IEEE-754 decimal representation of float inputs.
        return mp.mpf(repr(value))
    return mp.mpf(value)


def quadratic_intensity(mu: mp.mpf, u1: mp.mpf, u2: mp.mpf) -> mp.mpf:
    """Quadratic limb-darkening intensity profile I(mu)."""
    one_minus_mu = mp.mpf(1) - mu
    return mp.mpf(1) - u1 * one_minus_mu - u2 * (one_minus_mu * one_minus_mu)


def sing3_intensity(mu: mp.mpf, c2: mp.mpf, c3: mp.mpf, c4: mp.mpf) -> mp.mpf:
    """Sing (2009) 3-parameter limb-darkening intensity profile I(mu)."""
    one = mp.mpf(1)
    one_minus_mu = one - mu
    mu_32 = mu * mp.sqrt(mu) if mu > 0 else mp.mpf(0)
    return (
        one
        - c2 * one_minus_mu
        - c3 * (one - mu_32)
        - c4 * (one - mu * mu)
    )


def quadratic_disk_flux(u1: float | mp.mpf, u2: float | mp.mpf, dps: int = DEFAULT_DPS) -> mp.mpf:
    """Exact analytical disk-integrated flux for quadratic limb darkening.

    F_star = 2*pi * integral_0^1 r * I(sqrt(1 - r^2)) dr
           = pi * (1 - u1/3 - u2/6)
    """
    with mp.workdps(dps + _GUARD_DPS):
        u1_m = _to_mpf(u1)
        u2_m = _to_mpf(u2)
        res = mp.pi * (mp.mpf(1) - u1_m / 3 - u2_m / 6)
    with mp.workdps(dps):
        return +res


def sing3_disk_flux(
    c2: float | mp.mpf,
    c3: float | mp.mpf,
    c4: float | mp.mpf,
    dps: int = DEFAULT_DPS,
) -> mp.mpf:
    """Exact analytical disk-integrated flux for Sing (2009) 3-parameter law.

    F_star = 2*pi * integral_0^1 r * I(sqrt(1 - r^2)) dr
           = pi * (1 - c2/3 - 3*c3/7 - c4/2)
    """
    with mp.workdps(dps + _GUARD_DPS):
        c2_m = _to_mpf(c2)
        c3_m = _to_mpf(c3)
        c4_m = _to_mpf(c4)
        res = mp.pi * (mp.mpf(1) - c2_m / 3 - (mp.mpf(3) * c3_m) / 7 - c4_m / 2)
    with mp.workdps(dps):
        return +res


def _quadratic_annulus_flux(r_full: mp.mpf, u1: mp.mpf, u2: mp.mpf) -> mp.mpf:
    """Exact analytical integral of 2*pi*r*I_quad(sqrt(1-r^2)) dr on [0, r_full]."""
    if r_full <= 0:
        return mp.mpf(0)
    one = mp.mpf(1)
    if r_full >= one:
        return mp.pi * (one - u1 / 3 - u2 / 6)
    r2 = r_full * r_full
    mu0 = mp.sqrt((one - r_full) * (one + r_full))
    # Cancellation-free 1 - mu0^k identities
    one_m_mu0 = r2 / (one + mu0)
    one_m_mu0_3 = one_m_mu0 * (one + mu0 + mu0 * mu0)
    one_m_mu0_4 = r2 * (one + mu0 * mu0)

    term_1 = r2
    term_u1 = r2 - (mp.mpf(2) / 3) * one_m_mu0_3
    term_u2 = r2 - (mp.mpf(4) / 3) * one_m_mu0_3 + mp.mpf("0.5") * one_m_mu0_4
    return mp.pi * (term_1 - u1 * term_u1 - u2 * term_u2)


def _sing3_annulus_flux(r_full: mp.mpf, c2: mp.mpf, c3: mp.mpf, c4: mp.mpf) -> mp.mpf:
    """Exact analytical integral of 2*pi*r*I_sing3(sqrt(1-r^2)) dr on [0, r_full]."""
    if r_full <= 0:
        return mp.mpf(0)
    one = mp.mpf(1)
    if r_full >= one:
        return mp.pi * (one - c2 / 3 - (mp.mpf(3) * c3) / 7 - c4 / 2)
    r2 = r_full * r_full
    mu0 = mp.sqrt((one - r_full) * (one + r_full))
    one_m_mu0 = r2 / (one + mu0)
    one_m_mu0_3 = one_m_mu0 * (one + mu0 + mu0 * mu0)

    # Cancellation-free 1 - mu0^(7/2) = (1 - s)*(1 + s + s^2 + ... + s^6), s = sqrt(mu0)
    s = mp.sqrt(mu0)
    one_m_s = one_m_mu0 / (one + s)
    s_pow = one
    geom_sum = one
    for _ in range(6):
        s_pow *= s
        geom_sum += s_pow
    one_m_mu0_72 = one_m_s * geom_sum

    term_1 = r2
    term_c2 = r2 - (mp.mpf(2) / 3) * one_m_mu0_3
    term_c3 = r2 - (mp.mpf(4) / 7) * one_m_mu0_72
    term_c4 = mp.mpf("0.5") * r2 * r2
    return mp.pi * (term_1 - c2 * term_c2 - c3 * term_c3 - c4 * term_c4)


def _overlap_half_angle(r: mp.mpf, z: mp.mpf, p: mp.mpf) -> mp.mpf:
    """Stable circle-circle overlap half-angle theta(r, z, p) in [0, pi].

    Uses the half-angle atan2 identity to avoid division by 2*r*z and avoid
    catastrophic cancellation near theta = 0 or theta = pi.
    """
    zero = mp.mpf(0)
    if z == p:
        # Exact cancellation of r in numerator and denominator when z == p.
        num = mp.mpf(2) * p - r
        den = mp.mpf(2) * p + r
        if num <= zero:
            return zero
        return mp.mpf(2) * mp.atan2(mp.sqrt(num), mp.sqrt(den))

    f1 = p + z - r
    f2 = p + r - z
    f3 = r + z - p
    f4 = r + z + p
    num_sq = f1 * f2
    den_sq = f3 * f4
    num = mp.sqrt(num_sq) if num_sq > zero else zero
    den = mp.sqrt(den_sq) if den_sq > zero else zero
    return mp.mpf(2) * mp.atan2(num, den)


def _quad_breakpoints(r_a: mp.mpf, r_b: mp.mpf) -> list[mp.mpf]:
    """Build quadrature subinterval breakpoints to resolve sharp near-tangency layers."""
    points = [r_a]
    if r_a > 0 and r_a < r_b * mp.mpf("1e-2"):
        step = r_a * mp.mpf("100")
        limit = r_b * mp.mpf("0.1")
        while step < limit:
            points.append(step)
            step *= mp.mpf("100")
    points.append(r_b)
    return points


def _occulted_flux_generic(
    z: mp.mpf,
    p: mp.mpf,
    intensity_fn: Callable[[mp.mpf], mp.mpf],
    annulus_fn: Callable[[mp.mpf], mp.mpf],
    total_flux: mp.mpf,
) -> mp.mpf:
    """Compute exact relative stellar flux 1 - F_occ / F_star in active workdps."""
    zero = mp.mpf(0)
    one = mp.mpf(1)

    if p <= zero or z >= one + p:
        return one
    if p >= one and z <= p - one:
        return zero

    # Part 1: fully occulted inner disk r in [0, min(1, p - z)] when p > z.
    f_occ = zero
    if p > z:
        r_full = min(one, p - z)
        f_occ += annulus_fn(r_full)

    # Part 2: partially occulted annulus r in [|z - p|, min(1, z + p)] when z > 0.
    r_a = abs(z - p)
    r_b = min(one, z + p)
    if z > zero and r_a < r_b:
        pts = _quad_breakpoints(r_a, r_b)

        def integrand(r: mp.mpf) -> mp.mpf:
            one_m_r = one - r
            mu = mp.sqrt(one_m_r * (one + r)) if one_m_r > zero else zero
            theta = _overlap_half_angle(r, z, p)
            return mp.mpf(2) * r * intensity_fn(mu) * theta

        f_occ += mp.quad(integrand, pts, method="tanh-sinh")

    rel_flux = one - f_occ / total_flux
    return rel_flux


def occultation_flux_quadratic_mp(
    z: float | int | str | mp.mpf,
    p: float | int | str | mp.mpf,
    u1: float | int | str | mp.mpf,
    u2: float | int | str | mp.mpf,
    dps: int = DEFAULT_DPS,
) -> mp.mpf:
    """Compute 50-digit (configurable) relative occultation flux for quadratic LD."""
    if float(p) < 0.0 or float(z) < 0.0:
        raise ValueError("Radius ratio p and separation z must be non-negative.")
    with mp.workdps(dps + _GUARD_DPS):
        z_m = _to_mpf(z)
        p_m = _to_mpf(p)
        u1_m = _to_mpf(u1)
        u2_m = _to_mpf(u2)
        f_star = mp.pi * (mp.mpf(1) - u1_m / 3 - u2_m / 6)
        res = _occulted_flux_generic(
            z=z_m,
            p=p_m,
            intensity_fn=lambda mu: quadratic_intensity(mu, u1_m, u2_m),
            annulus_fn=lambda rf: _quadratic_annulus_flux(rf, u1_m, u2_m),
            total_flux=f_star,
        )
    with mp.workdps(dps):
        return +res


def occultation_flux_quadratic(
    z: float,
    p: float,
    u1: float,
    u2: float,
    dps: int = DEFAULT_DPS,
) -> float:
    """Float64 convenience wrapper around the arbitrary-precision quadratic oracle."""
    return float(occultation_flux_quadratic_mp(z, p, u1, u2, dps=dps))


def occultation_flux_quadratic_batch(
    z_values: Iterable[float],
    p: float,
    u1: float,
    u2: float,
    dps: int = DEFAULT_DPS,
) -> list[mp.mpf]:
    """Evaluate the arbitrary-precision quadratic oracle across a sequence of z values."""
    return [occultation_flux_quadratic_mp(z, p, u1, u2, dps=dps) for z in z_values]


def occultation_flux_sing3_mp(
    z: float | int | str | mp.mpf,
    p: float | int | str | mp.mpf,
    c2: float | int | str | mp.mpf,
    c3: float | int | str | mp.mpf,
    c4: float | int | str | mp.mpf,
    dps: int = DEFAULT_DPS,
) -> mp.mpf:
    """Compute 50-digit (configurable) relative occultation flux for Sing (2009) 3-param LD."""
    if float(p) < 0.0 or float(z) < 0.0:
        raise ValueError("Radius ratio p and separation z must be non-negative.")
    with mp.workdps(dps + _GUARD_DPS):
        z_m = _to_mpf(z)
        p_m = _to_mpf(p)
        c2_m = _to_mpf(c2)
        c3_m = _to_mpf(c3)
        c4_m = _to_mpf(c4)
        f_star = mp.pi * (mp.mpf(1) - c2_m / 3 - (mp.mpf(3) * c3_m) / 7 - c4_m / 2)
        res = _occulted_flux_generic(
            z=z_m,
            p=p_m,
            intensity_fn=lambda mu: sing3_intensity(mu, c2_m, c3_m, c4_m),
            annulus_fn=lambda rf: _sing3_annulus_flux(rf, c2_m, c3_m, c4_m),
            total_flux=f_star,
        )
    with mp.workdps(dps):
        return +res


def occultation_flux_sing3(
    z: float,
    p: float,
    c2: float,
    c3: float,
    c4: float,
    dps: int = DEFAULT_DPS,
) -> float:
    """Float64 convenience wrapper around the arbitrary-precision Sing 3-param oracle."""
    return float(occultation_flux_sing3_mp(z, p, c2, c3, c4, dps=dps))


def uniform_disk_exact_mp(
    z: float | int | str | mp.mpf,
    p: float | int | str | mp.mpf,
    dps: int = DEFAULT_DPS,
) -> mp.mpf:
    """Closed-form analytical uniform-disk occultation flux (Mandel & Agol 2002 Eq. 1).

    Used to cross-verify the numerical quadrature oracle against exact geometry.
    """
    with mp.workdps(dps + _GUARD_DPS):
        z_m = _to_mpf(z)
        p_m = _to_mpf(p)
        zero = mp.mpf(0)
        one = mp.mpf(1)
        if p_m <= zero or z_m >= one + p_m:
            res = one
        elif z_m <= p_m - one:
            res = zero
        elif z_m <= one - p_m:
            res = one - p_m * p_m
        else:
            p2 = p_m * p_m
            z2 = z_m * z_m
            k0 = mp.acos((p2 + z2 - one) / (mp.mpf(2) * p_m * z_m))
            k1 = mp.acos((one - p2 + z2) / (mp.mpf(2) * z_m))
            arg = mp.mpf(4) * z2 - (one + z2 - p2) ** 2
            l_e = (p2 * k0 + k1 - mp.mpf("0.5") * mp.sqrt(max(zero, arg))) / mp.pi
            res = one - l_e
    with mp.workdps(dps):
        return +res
