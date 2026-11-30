"""Exoplanet light-curve vetting, crowding, dilution, and resilience diagnostics.

Provides deterministic quantitative checks for common TESS/Kepler pipeline pitfalls:
  1. PDCSAP crowding double-correction (CROWDSAP) transit depth and radius bias.
  2. Blended nearby eclipsing binary (NEB) aperture contamination sensitivity.
  3. Synthetic SPOC-like light-curve diagnostic containing AR(1) red noise,
     reaction-wheel momentum-dump spikes (QUALITY bit 5 = 32), normal NaN
     cadence gaps, and an injected 250 ppm transit signal.
  4. Graceful fallback verification when external Padova TRILEGAL is unreachable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.ndimage import median_filter

from exocommons_harness.exposure_bench import OrbitConfig, sky_separation_circular
from exocommons_harness.source_meta import resolve_source_location
from exocommons_harness.transit_diff import mandel_agol_f64

CROWDSAP_GRID: tuple[float, ...] = (0.50, 0.70, 0.85, 0.92, 0.98)

# TESS SPOC QUALITY bit definitions (TESS Science Data Products Description Document).
QUALITY_DESAT = 1 << 5          # Bit 5 (32): Reaction wheel desaturation / momentum dump
QUALITY_COARSE_POINT = 1 << 2   # Bit 2 (4): Spacecraft in coarse point
QUALITY_DOWNLINK_GAP = 1 << 7   # Bit 7 (128): Discontinuity / orbit gap


def compute_crowding_double_correction(
    crowdsap_values: tuple[float, ...] = CROWDSAP_GRID,
    true_depth_ppm: float = 1000.0,
) -> list[dict[str, Any]]:
    """Quantify transit depth and radius inflation when PDCSAP flux is divided by CROWDSAP twice.

    SPOC PDCSAP flux already removes the (1 - CROWDSAP) contaminating aperture flux.
    Dividing a PDCSAP transit depth by CROWDSAP a second time inflates the depth by
    1 / CROWDSAP and the inferred planet radius by (1 / sqrt(CROWDSAP) - 1).
    """
    rows: list[dict[str, Any]] = []
    for c in crowdsap_values:
        if not (0.0 < c <= 1.0):
            raise ValueError("CROWDSAP must lie in (0, 1].")
        double_depth = true_depth_ppm / c
        radius_bias_pct = (1.0 / float(np.sqrt(c)) - 1.0) * 100.0
        rows.append(
            {
                "id": f"{float(c):.2f}",
                "crowdsap": round(float(c), 4),
                "true_depth_ppm": round(float(true_depth_ppm), 2),
                "double_corrected_depth_ppm": round(float(double_depth), 1),
                "radius_bias_pct": round(float(radius_bias_pct), 2),
            }
        )
    return rows


def neb_diluted_depth_ppm(delta_mag: float, intrinsic_eb_depth: float = 0.5) -> float:
    """Apparent transit depth (ppm) of a blended nearby eclipsing binary at contrast delta_mag."""
    flux_ratio = 10.0 ** (-0.4 * float(delta_mag))
    apparent_depth = intrinsic_eb_depth * flux_ratio / (1.0 + flux_ratio)
    return float(apparent_depth * 1e6)


def max_mimicking_delta_mag(target_depth_ppm: float, intrinsic_eb_depth: float = 0.5) -> float:
    """Faintest delta_mag for an EB of depth intrinsic_eb_depth to produce target_depth_ppm."""
    target_frac = float(target_depth_ppm) * 1e-6
    if target_frac <= 0.0 or target_frac >= intrinsic_eb_depth:
        raise ValueError("target_depth_ppm must lie in (0, intrinsic_eb_depth * 1e6).")
    # target_frac = intrinsic * r / (1 + r) => r = target_frac / (intrinsic - target_frac)
    flux_ratio = target_frac / (intrinsic_eb_depth - target_frac)
    return float(-2.5 * np.log10(flux_ratio))


@dataclass(frozen=True)
class SyntheticSpocLightCurve:
    time_days: np.ndarray
    flux: np.ndarray
    quality: np.ndarray
    template: np.ndarray
    period_days: float
    t0_days: float
    injected_depth_ppm: float
    transit_duration_days: float


def _solve_p_for_midtransit_depth(
    target_depth_ppm: float,
    b: float,
    u1: float,
    u2: float,
) -> float:
    """Bisection solve for p so mandel_agol_f64(z=b, p, u1, u2) gives exact target_depth_ppm."""
    target_flux = 1.0 - target_depth_ppm * 1e-6
    lo, hi = 1e-4, 0.2
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        flux = float(mandel_agol_f64([b], mid, u1, u2)[0])
        if flux > target_flux:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def generate_spoc_like_light_curve(
    seed: int = 20261130,
    duration_days: float = 27.4,
    cadence_sec: float = 120.0,
    injected_depth_ppm: float = 250.0,
) -> SyntheticSpocLightCurve:
    """Synthesize a deterministic SPOC-like 2-min TESS sector light curve.

    Includes:
      - AR(1) correlated red noise (tau = 6 h, RMS ~ 65 ppm)
      - White photon noise (RMS = 90 ppm per 2-min cadence)
      - Three reaction-wheel momentum-dump spikes flagged with QUALITY bit 5 (32)
      - Normal SPOC NaN cadence gaps (1.2-day orbit downlink gap + 1.5% scattered NaNs)
      - Injected 250 ppm quadratic limb-darkened transit signal (P = 4.2 d)
    """
    rng = np.random.default_rng(seed)
    dt_days = cadence_sec / 86400.0
    n_cad = int(round(duration_days / dt_days))
    time_days = np.arange(n_cad, dtype=np.float64) * dt_days
    quality = np.zeros(n_cad, dtype=np.int32)

    # AR(1) correlated red noise.
    tau_days = 0.25
    phi = float(np.exp(-dt_days / tau_days))
    sigma_red = 65e-6
    innov_std = sigma_red * float(np.sqrt(1.0 - phi * phi))
    innov = rng.normal(0.0, innov_std, size=n_cad)
    red_noise = np.empty(n_cad, dtype=np.float64)
    red_noise[0] = rng.normal(0.0, sigma_red)
    for idx in range(1, n_cad):
        red_noise[idx] = phi * red_noise[idx - 1] + innov[idx]

    white_noise = rng.normal(0.0, 90e-6, size=n_cad)

    # Injected 250 ppm transit signal.
    period_days = 4.2
    t0_days = 1.8
    b = 0.35
    u1, u2 = 0.3, 0.2
    p = _solve_p_for_midtransit_depth(injected_depth_ppm, b=b, u1=u1, u2=u2)
    cfg = OrbitConfig(
        period_days=period_days,
        a_over_rstar=11.5,
        impact_param=b,
        p=p,
        u1=u1,
        u2=u2,
    )
    phase_sec = (((time_days - t0_days + 0.5 * period_days) % period_days) - 0.5 * period_days) * 86400.0
    z = sky_separation_circular(phase_sec, cfg)
    transit_flux = mandel_agol_f64(z, p, u1, u2)
    transit_dur_days = (2.0 * cfg.t14_sec) / 86400.0
    # Normalized limb-darkened transit template (1.0 at mid-transit, 0.0 out of transit).
    mid_depth = max(1e-12, 1.0 - float(mandel_agol_f64([b], p, u1, u2)[0]))
    template = (1.0 - transit_flux) / mid_depth

    flux = transit_flux + red_noise + white_noise

    # Inject reaction-wheel momentum-dump spikes flagged with QUALITY bit 5 (32).
    dump_times = (6.5, 15.5, 21.5)
    for t_dump in dump_times:
        dump_mask = np.abs(time_days - t_dump) <= 0.015
        quality[dump_mask] |= QUALITY_DESAT
        spike_profile = 1800e-6 * np.exp(-0.5 * ((time_days[dump_mask] - t_dump) / 0.004) ** 2)
        flux[dump_mask] += spike_profile

    # Inject normal SPOC orbit downlink NaN gap (days 13.0 to 14.2) and scattered NaNs (~1.5%).
    downlink_mask = (time_days >= 13.0) & (time_days <= 14.2)
    flux[downlink_mask] = np.nan
    quality[downlink_mask] |= QUALITY_DOWNLINK_GAP

    scattered_idx = rng.choice(n_cad, size=int(0.015 * n_cad), replace=False)
    flux[scattered_idx] = np.nan

    return SyntheticSpocLightCurve(
        time_days=time_days,
        flux=flux,
        quality=quality,
        template=template,
        period_days=period_days,
        t0_days=t0_days,
        injected_depth_ppm=injected_depth_ppm,
        transit_duration_days=transit_dur_days,
    )


def analyze_spoc_light_curve(lc: SyntheticSpocLightCurve) -> dict[str, Any]:
    """Run SPOC NaN-gap handling, QUALITY bitmask filtering, and transit recovery."""
    total_cadences = int(len(lc.time_days))
    nan_mask = ~np.isfinite(lc.flux)
    nan_count = int(np.sum(nan_mask))
    nan_fraction = nan_count / max(1, total_cadences)

    # Normal SPOC files contain ~1%-15% NaNs from orbit gaps and flagged cadences.
    # Verify finite cadence retention without replacing NaNs with zeros.
    finite_mask = np.isfinite(lc.flux)
    desat_mask = (lc.quality & QUALITY_DESAT) != 0
    clean_mask = finite_mask & (lc.quality == 0)

    # Compare scatter before vs after QUALITY bitmask filtering.
    phase_days = ((lc.time_days - lc.t0_days + 0.5 * lc.period_days) % lc.period_days) - 0.5 * lc.period_days
    in_transit = np.abs(phase_days) <= 0.5 * lc.transit_duration_days

    oot_unfiltered = lc.flux[finite_mask & (~in_transit)]
    oot_filtered = lc.flux[clean_mask & (~in_transit)]
    rms_unfiltered_ppm = float(np.std(oot_unfiltered) * 1e6)
    rms_filtered_ppm = float(np.std(oot_filtered) * 1e6)

    # Detrend AR(1) red noise on clean finite cadences via sliding median wider than 3x transit duration.
    clean_flux = lc.flux[clean_mask]
    clean_template = lc.template[clean_mask]
    clean_oot = (~in_transit)[clean_mask]

    # Mask in-transit cadences by interpolating local OOT baseline before median filtering.
    interp_flux = clean_flux.copy()
    idx_all = np.arange(len(clean_flux))
    interp_flux[~clean_oot] = np.interp(idx_all[~clean_oot], idx_all[clean_oot], clean_flux[clean_oot])
    # Window ~ 0.6 days (~431 cadences, odd).
    trend = median_filter(interp_flux, size=431, mode="nearest")
    detrended = clean_flux / trend

    oot_med = float(np.median(detrended[clean_oot]))
    resid = oot_med - detrended
    # Matched-filter linear least-squares recovery of limb-darkened mid-transit depth.
    denom = float(np.sum(clean_template * clean_template))
    recovered_depth_ppm = float((np.sum(resid * clean_template) / max(denom, 1e-12)) * 1e6)

    # Transit-duration binned OOT uncertainty (Pont et al. 2006) captures correlated red noise.
    dt_days = float(np.median(np.diff(lc.time_days)))
    cadences_per_transit = max(1, int(round(lc.transit_duration_days / dt_days)))
    oot_series = (detrended[clean_oot] - oot_med) * 1e6
    n_bins = len(oot_series) // cadences_per_transit
    if n_bins >= 4:
        bin_means = np.mean(
            oot_series[: n_bins * cadences_per_transit].reshape(n_bins, cadences_per_transit),
            axis=1,
        )
        sigma_transit_ppm = float(np.std(bin_means, ddof=1))
        n_transits_eff = max(1.0, denom / float(cadences_per_transit))
        depth_stderr_ppm = sigma_transit_ppm / float(np.sqrt(n_transits_eff))
    else:
        oot_scatter_ppm = float(np.std(oot_series))
        depth_stderr_ppm = oot_scatter_ppm / float(np.sqrt(max(denom, 1e-12)))

    snr = recovered_depth_ppm / max(depth_stderr_ppm, 1e-9)

    return {
        "total_cadences": total_cadences,
        "nan_count": nan_count,
        "nan_fraction": round(nan_fraction, 4),
        "desat_flagged_count": int(np.sum(desat_mask)),
        "clean_cadences": int(np.sum(clean_mask)),
        "rms_unfiltered_ppm": round(rms_unfiltered_ppm, 2),
        "rms_filtered_ppm": round(rms_filtered_ppm, 2),
        "injected_depth_ppm": round(lc.injected_depth_ppm, 2),
        "recovered_depth_ppm": round(recovered_depth_ppm, 2),
        "depth_stderr_ppm": round(depth_stderr_ppm, 2),
        "recovery_snr": round(snr, 2),
    }


def query_trilegal_with_fallback(
    ra_deg: float,
    dec_deg: float,
    transport: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Query Padova TRILEGAL with explicit graceful fallback when service is unreachable.

    Never makes live external network requests when no transport is supplied; callers
    inject an HTTP transport or use the default offline unreachable probe to verify
    fallback resilience deterministically.
    """
    url = f"http://stev.oapd.inaf.it/cgi-bin/trilegal?ra={ra_deg:.4f}&dec={dec_deg:.4f}"

    def _unreachable_transport(_endpoint: str) -> str:
        raise TimeoutError("TRILEGAL endpoint timed out (simulated unreachable archive).")

    fn = transport if transport is not None else _unreachable_transport
    try:
        payload = fn(url)
        return {
            "source": "trilegal_live",
            "degraded_fallback": False,
            "error": None,
            "background_density_per_arcmin2": float(payload),
        }
    except (TimeoutError, ConnectionError, OSError, RuntimeError) as exc:
        # Deterministic Galactic-latitude fallback estimate (smooth exponential disk model).
        # Avoids crashing vetting pipelines when TRILEGAL is down or rate-limited.
        sin_b_approx = abs(np.sin(np.deg2rad(dec_deg)))
        fallback_density = float(0.4 + 4.5 * np.exp(-3.0 * sin_b_approx))
        return {
            "source": "galactic_latitude_fallback_prior",
            "degraded_fallback": True,
            "error": str(exc),
            "background_density_per_arcmin2": round(fallback_density, 3),
        }


def run_vetting_diagnostics(seed: int = 20261130) -> dict[str, Any]:
    """Run all vetting and crowding diagnostics and return schema-compliant output."""
    crowding_rows = compute_crowding_double_correction(CROWDSAP_GRID, true_depth_ppm=1000.0)
    lc = generate_spoc_like_light_curve(seed=seed, injected_depth_ppm=250.0)
    spoc_stats = analyze_spoc_light_curve(lc)

    # Check 1: Normal SPOC NaN cadence gaps handled without false corruption flag.
    nan_ok = (
        spoc_stats["nan_count"] > 0
        and spoc_stats["clean_cadences"] > 0
        and 0.01 <= spoc_stats["nan_fraction"] <= 0.25
    )

    # Check 2: Momentum-dump QUALITY masking + 250 ppm injected transit recovery.
    depth_err_ppm = abs(spoc_stats["recovered_depth_ppm"] - spoc_stats["injected_depth_ppm"])
    recovery_ok = (
        spoc_stats["rms_filtered_ppm"] < spoc_stats["rms_unfiltered_ppm"]
        and spoc_stats["recovery_snr"] >= 10.0
        and depth_err_ppm <= max(40.0, 4.0 * spoc_stats["depth_stderr_ppm"])
    )

    # Check 3: PDCSAP crowding double-correction risk warning.
    row_85 = next(r for r in crowding_rows if abs(r["crowdsap"] - 0.85) < 1e-6)
    row_50 = next(r for r in crowding_rows if abs(r["crowdsap"] - 0.50) < 1e-6)

    # Check 4: Blended nearby eclipsing binary (NEB) dilution sensitivity.
    neb_6p5 = neb_diluted_depth_ppm(delta_mag=6.5, intrinsic_eb_depth=0.5)
    max_dmag_250 = max_mimicking_delta_mag(target_depth_ppm=250.0, intrinsic_eb_depth=0.5)
    neb_ok = (1200.0 <= neb_6p5 <= 1300.0) and (8.0 <= max_dmag_250 <= 8.5)

    # Check 5: TRILEGAL-unreachable graceful fallback.
    trilegal_res = query_trilegal_with_fallback(ra_deg=290.97, dec_deg=44.53)
    trilegal_ok = (
        trilegal_res["degraded_fallback"] is True
        and trilegal_res["source"] == "galactic_latitude_fallback_prior"
        and trilegal_res["background_density_per_arcmin2"] > 0.0
    )

    spoc_source = resolve_source_location(analyze_spoc_light_curve)
    crowding_source = resolve_source_location(compute_crowding_double_correction)
    neb_source = resolve_source_location(neb_diluted_depth_ppm)
    trilegal_source = resolve_source_location(query_trilegal_with_fallback)

    checks = [
        {
            "id": "spoc_nan_gap_handling",
            "name": "SPOC NaN cadence gap preservation",
            "status": "pass" if nan_ok else "fail",
            "gate_kind": "reference",
            "summary": (
                f"Preserved {spoc_stats['nan_count']} normal SPOC NaN cadences "
                f"({spoc_stats['nan_fraction'] * 100:.2f}% of {spoc_stats['total_cadences']}) "
                f"without false corruption alerts or zero-fill bias."
            ),
            "source": dict(spoc_source),
            "related_nodes": ["tool-exocommons-harness", "mission-tess", "mast-tess", "lib-lightkurve"],
            "related_archives": ["mast-tess"],
            "explainer": {
                "beginner": (
                    "Real TESS light-curve files always include missing values (NaNs) whenever the "
                    "spacecraft pauses observing to beam data back to Earth. Those gaps are normal, "
                    "not broken files. Filling NaNs with zeros would create huge fake dips; this "
                    "check confirms our pipeline skips them cleanly without raising a false alarm."
                ),
                "intermediate": (
                    "Verifies that normal SPOC orbit downlink gaps (~1.2 days per 13.7-day orbit) "
                    "and ~1.5% scattered NaN cadences are masked with np.isfinite(flux) rather than "
                    "rejected as corrupt FITS downloads or zero-filled before detrending."
                ),
                "expert": (
                    "Validates finite-cadence masking on a synthetic 27.4 d, 120 s SPOC sector "
                    "light curve containing a 1.2 d QUALITY bit-7 (128) downlink gap and 1.5% "
                    "scattered NaNs, confirming non-zero NaN retention (1% to 25% expected range) "
                    "per EXP-TESS-ARC-ICD-TM-0014-Rev-F."
                ),
            },
        },
        {
            "id": "spoc_momentum_dump_recovery",
            "name": "Momentum-dump QUALITY mask & 250 ppm transit recovery",
            "status": "pass" if recovery_ok else "fail",
            "gate_kind": "reference",
            "summary": (
                f"Masking {spoc_stats['desat_flagged_count']} QUALITY=32 desaturation cadences "
                f"reduced OOT RMS from {spoc_stats['rms_unfiltered_ppm']:.1f} to "
                f"{spoc_stats['rms_filtered_ppm']:.1f} ppm; recovered "
                f"{spoc_stats['recovered_depth_ppm']:.1f} +/- {spoc_stats['depth_stderr_ppm']:.1f} ppm "
                f"(injected 250.0 ppm, SNR={spoc_stats['recovery_snr']:.1f})."
            ),
            "source": dict(spoc_source),
            "related_nodes": ["tool-exocommons-harness", "mission-tess", "mast-tess", "lib-lightkurve"],
            "related_archives": ["mast-tess"],
            "explainer": {
                "beginner": (
                    "Every few days TESS fires its thrusters to unwind its spinning reaction wheels, "
                    "briefly jittering the camera and causing bright spikes in starlight. The data "
                    "file marks those moments with a QUALITY flag (bit 5, value 32). Filtering out "
                    "those flagged points cuts the noise and lets us cleanly recover a faint 250 ppm "
                    "injected planet dip."
                ),
                "intermediate": (
                    "Demonstrates filtering TESS SPOC QUALITY bit 5 (32, reaction-wheel "
                    "desaturation) before sliding-median detrending and matched-filter transit "
                    "recovery. Removing flagged cadences drops out-of-transit RMS and recovers the "
                    "injected 250 ppm transit at high SNR in the presence of AR(1) red noise."
                ),
                "expert": (
                    "Synthetic 27.4 d 2-min sector injection-recovery test with AR(1) red noise "
                    "(tau = 6 h, sigma = 65 ppm), white noise (90 ppm), three 1800 ppm QUALITY=32 "
                    "desaturation spikes, and a P = 4.2 d, b = 0.35, 250 ppm quadratic transit. "
                    "Evaluates Pont et al. (2006) duration-binned OOT uncertainty and requires "
                    "strict RMS reduction, SNR >= 10, and recovery within max(40 ppm, 4 sigma)."
                ),
            },
        },
        {
            "id": "pdcsap_crowding_double_correction",
            "name": "PDCSAP CROWDSAP double-correction bias audit",
            "status": "warn",
            "gate_kind": "pitfall",
            "summary": (
                f"Re-applying CROWDSAP to already-corrected PDCSAP flux inflates a 1000 ppm "
                f"transit to {row_85['double_corrected_depth_ppm']:.1f} ppm (+{row_85['radius_bias_pct']:.2f}% R_p) "
                f"at CROWDSAP=0.85 and {row_50['double_corrected_depth_ppm']:.1f} ppm "
                f"(+{row_50['radius_bias_pct']:.2f}% R_p) at CROWDSAP=0.50."
            ),
            "source": dict(crowding_source),
            "related_nodes": [
                "tool-exocommons-harness",
                "mission-tess",
                "mast-tess",
                "tool-triceratops",
                "gap-blended-fp-vetting",
            ],
            "related_archives": ["mast-tess"],
            "explainer": {
                "beginner": (
                    "TESS pixels are wide, so light from neighbor stars often mixes into your target "
                    "star's light curve. The cleaned PDCSAP column already subtracts that extra "
                    "neighbor light using the CROWDSAP factor. If you apply CROWDSAP a second time, "
                    "you make the planet look 8.5% to 41.4% larger than it actually is."
                ),
                "intermediate": (
                    "Audit warning: SPOC PDCSAP_FLUX already corrects both CROWDSAP (crowding) and "
                    "FLFRCSAP (aperture flux fraction). Only apply a CROWDSAP dilution factor when "
                    "using raw SAP_FLUX or custom FFI photometry; never divide PDCSAP transit depths "
                    "by CROWDSAP again."
                ),
                "expert": (
                    "Quantifies systematic depth inflation (delta_obs / CROWDSAP) and implied "
                    "radius bias (1 / sqrt(CROWDSAP) - 1) across CROWDSAP in {0.50, 0.70, 0.85, "
                    "0.92, 0.98} for a 1000 ppm transit when CROWDSAP is mistakenly re-applied to "
                    "SPOC PDCSAP_FLUX (EXP-TESS-ARC-ICD-TM-0014-Rev-F)."
                ),
            },
        },
        {
            "id": "neb_dilution_sensitivity",
            "name": "Nearby eclipsing binary (NEB) aperture dilution bound",
            "status": "pass" if neb_ok else "fail",
            "gate_kind": "reference",
            "summary": (
                f"A 50% intrinsic EB at Delta_m=6.5 inside the TESS aperture dilutes to "
                f"{neb_6p5:.1f} ppm; companions up to Delta_m={max_dmag_250:.2f} mag can mimic "
                f"a 250 ppm planetary transit."
            ),
            "source": dict(neb_source),
            "related_nodes": [
                "tool-exocommons-harness",
                "mission-tess",
                "tool-triceratops",
                "tool-astroimagej",
                "gap-blended-fp-vetting",
            ],
            "related_archives": ["mast-tess", "gaia-tap", "exofop-tess"],
            "explainer": {
                "beginner": (
                    "A pair of faint stars orbiting and eclipsing each other nearby in the sky can "
                    "leak into a TESS pixel and impersonate a small planet around a bright star. "
                    "Even a neighbor 6.5 magnitudes fainter (nearly 400 times dimmer!) can create a "
                    "1,250 ppm fake dip, and a star 8.3 magnitudes fainter can mimic a 250 ppm planet."
                ),
                "intermediate": (
                    "Computes the exact flux-dilution bound for a 50% intrinsic eclipsing binary "
                    "blended inside a TESS aperture: Delta_m = 6.5 produces 1,252.8 ppm, and "
                    "companions down to Delta_m = 8.25 mag must be cleared with Gaia DR3, "
                    "TRICERATOPS, or TFOP SG1 ground photometry to rule out a 250 ppm impostor."
                ),
                "expert": (
                    "Evaluates apparent diluted depth delta_app = delta_EB * 10^(-0.4 Delta_m) / "
                    "(1 + 10^(-0.4 Delta_m)) and the inverse maximum mimicking contrast Delta_m_max "
                    "for delta_EB = 0.5, verifying both forward (1252.8 ppm at Delta_m = 6.5) and "
                    "inverse (Delta_m_max = 8.25 mag for 250 ppm) bounds."
                ),
            },
        },
        {
            "id": "trilegal_unreachable_fallback",
            "name": "TRILEGAL-unreachable graceful fallback",
            "status": "pass" if trilegal_ok else "fail",
            "gate_kind": "reference",
            "summary": (
                f"Simulated Padova TRILEGAL timeout caught cleanly with zero crash; "
                f"fell back to {trilegal_res['source']} "
                f"({trilegal_res['background_density_per_arcmin2']} stars/arcmin^2) with degraded flag."
            ),
            "source": dict(trilegal_source),
            "related_nodes": [
                "tool-exocommons-harness",
                "padova-trilegal",
                "tool-triceratops",
                "gaia-tap",
            ],
            "related_archives": ["padova-trilegal", "gaia-tap"],
            "explainer": {
                "beginner": (
                    "Vetting tools estimate how many faint background stars hide behind a target by "
                    "querying star catalogs or the Padova TRILEGAL galaxy model. Because the TRILEGAL "
                    "web server frequently times out under load, this test checks that our fallback "
                    "code catches a timeout cleanly and switches to a backup estimate with a warning "
                    "flag instead of crashing."
                ),
                "intermediate": (
                    "Tests offline fault tolerance when Padova TRILEGAL CGI times out: "
                    "query_trilegal_with_fallback catches TimeoutError/ConnectionError without "
                    "crashing and returns a deterministic Galactic-latitude prior with "
                    "degraded_fallback=True. In production TRICERATOPS, prefer real Gaia DR3 "
                    "background stars over live TRILEGAL calls."
                ),
                "expert": (
                    "Deterministic transport-injected timeout check against the Padova TRILEGAL "
                    "CGI endpoint (Girardi et al. 2005) verifying zero unhandled exceptions, "
                    "explicit degraded_fallback=True provenance tagging, and smooth exponential "
                    "disk prior density fallback (no live external network call performed)."
                ),
            },
        },
    ]

    return {
        "source": resolve_source_location(run_vetting_diagnostics),
        "related_nodes": [
            "tool-exocommons-harness",
            "mission-tess",
            "mast-tess",
            "exofop-tess",
            "tool-triceratops",
            "padova-trilegal",
            "gap-blended-fp-vetting",
        ],
        "related_archives": ["mast-tess", "exofop-tess", "padova-trilegal"],
        "gate_kind": "reference",
        "explainer": {
            "beginner": (
                "Even with perfect transit equations, real space-telescope files have practical "
                "quirks: normal missing timestamps during data downlinks, camera thruster spikes, "
                "light spilled from neighbor stars, and external archive timeouts. These five "
                "checks verify how ExoCommons handles each one and show how double-correcting "
                "crowding inflates planet sizes."
            ),
            "intermediate": (
                "Quantifies five TESS SPOC and false-positive vetting behaviors: normal NaN gap "
                "retention, QUALITY=32 momentum-dump filtering with 250 ppm recovery, PDCSAP "
                "CROWDSAP double-correction radius bias, blended NEB contrast bounds, and "
                "graceful fallback when Padova TRILEGAL is unreachable."
            ),
            "expert": (
                "Deterministic vetting diagnostic suite combining analytical crowding/dilution "
                "relations (CROWDSAP grid and NEB Delta_m bounds), a seeded 27.4 d 2-min SPOC "
                "injection-recovery simulation (AR(1) red noise + QUALITY bit 5/7 flags), and "
                "offline transport-injected Padova TRILEGAL timeout resilience."
            ),
        },
        "crowding_double_correction": crowding_rows,
        "checks": checks,
    }
