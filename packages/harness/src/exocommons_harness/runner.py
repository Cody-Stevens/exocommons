"""CLI runner (`exocommons-bench`) and CI gate evaluator for ExoCommons harness."""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from exocommons_harness.exposure_bench import (
    exposure_flux_supersampled,
    run_exposure_benchmark,
)
from exocommons_harness.ldc3_verify import run_ldc3_audit
from exocommons_harness.oracle import DEFAULT_DPS
from exocommons_harness.report import render_markdown_report
from exocommons_harness.source_meta import resolve_repo_metadata, resolve_source_location
from exocommons_harness.transit_diff import (
    detect_optional_adapters,
    mandel_agol_f32_scalar,
    mandel_agol_f64_scalar,
    run_transit_benchmarks,
)
from exocommons_harness.vetting_checks import (
    compute_crowding_double_correction,
    run_vetting_diagnostics,
)

SCHEMA_VERSION = "1.1.0"
VALID_SUITES = ("transit", "exposure", "ldc3", "vetting")
FULL_REPRODUCE_CMD = (
    "cd packages/harness && uv run exocommons-bench run "
    "--out-json ../../shared-data/benchmarks.json "
    "--out-md ../../shared-data/benchmark-report.md"
)


def sanitize_json_value(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for strict RFC 8259 JSON."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json_value(v) for v in obj]
    if isinstance(obj, tuple):
        return [sanitize_json_value(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _find_model(regime: dict[str, Any], name: str) -> dict[str, Any]:
    for model in regime["models"]:
        if model["name"] == name:
            return model
    raise KeyError(f"Model {name!r} missing from regime {regime['id']!r}.")


def evaluate_gates_and_findings(
    transit: dict[str, Any] | None = None,
    exposure: dict[str, Any] | None = None,
    ldc3: dict[str, Any] | None = None,
    vetting: dict[str, Any] | None = None,
    optional_adapters: list[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate deterministic CI regression gates and derive headline findings."""
    gates: list[dict[str, Any]] = []
    headline_findings: list[dict[str, Any]] = []
    adapters_label = (
        ", ".join(optional_adapters)
        if optional_adapters
        else "none installed in this run"
    )

    if transit is not None:
        regimes = transit["regimes"]

        gl_all_pass = all(_find_model(r, "gauss_legendre_f64")["pass"] for r in regimes)
        gl_worst_ppm = max(
            (_find_model(r, "gauss_legendre_f64")["max_error_ppm"] or 0.0) for r in regimes
        )

        ma64_models = [_find_model(r, "mandel_agol_f64") for r in regimes]
        ma64_zero_nans = all(m["nan_count"] == 0 for m in ma64_models)
        non_tangency_ids = {
            "center_z0",
            "second_third_contact",
            "first_fourth_contact",
            "small_terrestrial_p0001",
            "companion_gt_star_p115",
            "grazing_b095",
        }
        ma64_non_tangency_pass = all(
            _find_model(r, "mandel_agol_f64")["pass"]
            for r in regimes
            if r["id"] in non_tangency_ids
        )
        ma64_all_pass = all(m["pass"] for m in ma64_models)
        ma64_worst = max(
            ((r["id"], _find_model(r, "mandel_agol_f64")["max_error_ppm"] or 0.0) for r in regimes),
            key=lambda item: item[1],
        )

        ma32_models = [_find_model(r, "mandel_agol_f32") for r in regimes]
        ma32_all_pass = all(m["pass"] for m in ma32_models)
        ma32_fail_count = sum(0 if m["pass"] else 1 for m in ma32_models)
        ma32_worst = max(
            ((r["id"], _find_model(r, "mandel_agol_f32")["max_error_ppm"] or 0.0) for r in regimes),
            key=lambda item: item[1],
        )
        ma32_small_p = next(
            _find_model(r, "mandel_agol_f32")["max_error_ppm"]
            for r in regimes
            if r["id"] == "small_terrestrial_p0001"
        )

        gates.extend(
            [
                {"id": "gl_f64_all_regimes_sub_ppm", "passed": gl_all_pass, "must_pass": True},
                {"id": "ma_f64_zero_nans", "passed": ma64_zero_nans, "must_pass": True},
                {"id": "ma_f64_non_tangency_sub_ppm", "passed": ma64_non_tangency_pass, "must_pass": True},
                {"id": "ma_f64_all_regimes_sub_ppm", "passed": ma64_all_pass, "must_pass": False},
                {"id": "ma_f32_all_regimes_sub_ppm", "passed": ma32_all_pass, "must_pass": False},
            ]
        )

        ma32_src = resolve_source_location(mandel_agol_f32_scalar)
        ma64_src = resolve_source_location(mandel_agol_f64_scalar)

        headline_findings.extend(
            [
                {
                    "id": "f32_precision_collapse",
                    "chapter": "transit",
                    "title": "Naive float32 Mandel-Agol fails near contact and terrestrial scales",
                    "metric": f"{ma32_worst[1]:,.1f} ppm peak error ({ma32_fail_count}/{len(regimes)} regimes failed)",
                    "detail": (
                        f"ExoCommons' in-repo single-precision Mandel-Agol reference peaks at "
                        f"{ma32_worst[1]:,.1f} ppm in {ma32_worst[0]} and produces {ma32_small_p:.1f} ppm "
                        f"error on a 1.15 ppm terrestrial transit (p=0.001), reproducing the default "
                        f"float32 JAX numerical precision pitfall."
                    ),
                    "severity": "critical",
                    "gate_kind": "pitfall",
                    "evidence": [
                        {"section": "transit_regime", "id": "inner_tangency_z_eq_p"},
                        {"section": "transit_regime", "id": "small_terrestrial_p0001"},
                        {"section": "transit_regime", "id": "second_third_contact"},
                    ],
                    "related_nodes": [
                        "tool-exocommons-harness",
                        "lib-jaxoplanet",
                        "tool-batman",
                        "tool-squishyplanet",
                    ],
                    "related_archives": ["mast-tess"],
                    "reproduce_cmd": "uv run exocommons-bench run --only transit",
                    "source": ma32_src,
                    "explainer": {
                        "beginner": (
                            "A small rocky planet blocks only a few parts per million (ppm, or "
                            "millionths) of its star's light. Standard 32-bit decimal math (float32, "
                            "roughly 7 digits of precision) loses those tiny differences when "
                            "subtracting nearly equal numbers near a star's center or edge, creating "
                            f"errors up to {ma32_worst[1]:,.0f} ppm. Note: this test runs ExoCommons' "
                            "own reference float32 function (not batman or jaxoplanet directly) to "
                            "show why transit code needs 64-bit precision (float64)."
                        ),
                        "intermediate": (
                            "JAX defaults to float32 unless you explicitly enable 64-bit mode. "
                            f"Running ExoCommons' strict float32 Mandel-Agol function ({ma32_src['symbol']}) "
                            f"fails {ma32_fail_count}/{len(regimes)} geometric regimes, peaking at "
                            f"{ma32_worst[1]:,.1f} ppm near z = p and {ma32_small_p:.1f} ppm on a "
                            "1.15 ppm p = 0.001 transit. Always call "
                            "jax.config.update('jax_enable_x64', True) before importing or "
                            "JIT-compiling transit models in jaxoplanet or squishyplanet."
                        ),
                        "expert": (
                            f"In-repo reference evaluation of Mandel & Agol (2002, ApJ 580, L171) in "
                            f"strict IEEE-754 binary32 using Bulirsch (1969) cel ({ma32_src['path']}:"
                            f"L{ma32_src['line']}, {ma32_src['symbol']}), graded against the 50-digit "
                            f"mpmath oracle. Catastrophic cancellation in (q/a)*Pi and 1 - (1 - p^2)^(3/2) "
                            f"yields {ma32_worst[1]:,.1f} ppm peak error in {ma32_worst[0]} (p=0.1, "
                            f"u1=0.3, u2=0.2) and {ma32_small_p:.1f} ppm at p=0.001. Optional external "
                            f"adapters run: {adapters_label}."
                        ),
                    },
                },
                {
                    "id": "ma_f64_inner_tangency_pole",
                    "chapter": "transit",
                    "title": "Canonical float64 Mandel-Agol spikes within 1e-12 of z = p",
                    "metric": f"{ma64_worst[1]:.2f} ppm at {ma64_worst[0]} vs. {gl_worst_ppm:.2e} ppm for GL-64",
                    "detail": (
                        "Direct evaluation of (q/a)*Pi in ExoCommons' canonical Mandel-Agol (2002) "
                        f"float64 reference suffers cancellation near abs(z - p) <= 1e-10, whereas "
                        f"cosine-substituted 64-node Gauss-Legendre stays below "
                        f"{max(gl_worst_ppm, 1e-5):.5f} ppm across all 8 pathological regimes with 0 NaNs."
                    ),
                    "severity": "warn",
                    "gate_kind": "pitfall",
                    "evidence": [
                        {"section": "transit_regime", "id": "inner_tangency_z_eq_p"},
                        {"section": "transit_regime", "id": "large_companion_p05"},
                    ],
                    "related_nodes": [
                        "tool-exocommons-harness",
                        "tool-batman",
                        "lib-jaxoplanet",
                    ],
                    "related_archives": ["mast-tess"],
                    "reproduce_cmd": "uv run exocommons-bench run --only transit",
                    "source": ma64_src,
                    "explainer": {
                        "beginner": (
                            "Even with 64-bit precision (float64), the classic textbook transit "
                            "formula divides by (z - p)^2, which nearly equals zero at the moment "
                            "the planet's rim touches the center of the star. That near-zero division "
                            f"causes a brief {ma64_worst[1]:.2f} ppm spike in ExoCommons' textbook "
                            "reference function, while our smooth 64-point Gauss-Legendre solver "
                            "avoids the division and stays below 0.00001 ppm. This checks ExoCommons' "
                            "in-repo textbook code, not batman or jaxoplanet directly."
                        ),
                        "intermediate": (
                            f"Direct float64 evaluation of (q/a)*Pi in {ma64_src['symbol']} passes "
                            "all 6 non-tangency regimes at <= 3e-6 ppm with 0 NaNs, but spikes to "
                            f"{ma64_worst[1]:.2f} ppm at |z - p| = 1e-12 (and 2.98 ppm at p = 0.5, "
                            "z = 0.5). Use cancellation-free Bulirsch cel formulations (Agol et al. "
                            "2020, as in jaxoplanet) or smooth quadrature (gauss_legendre_f64) when "
                            "gradients or strict sub-ppm precision are required near z = p."
                        ),
                        "expert": (
                            f"In-repo canonical Mandel & Agol (2002) float64 reference "
                            f"({ma64_src['path']}:L{ma64_src['line']}, {ma64_src['symbol']}) evaluates "
                            "Pi(n_gr, m) via SciPy Carlson elliprf/elliprj; as |z - p| -> 1e-12, "
                            "q/a = O(|z - p|^-1) times Pi = O(|z - p|) loses ~10 digits, producing "
                            f"{ma64_worst[1]:.2f} ppm at {ma64_worst[0]} (p=0.1, u1=0.3, u2=0.2) and "
                            "2.98 ppm at large_companion_p05, vs. <= 5e-6 ppm for cosine-substituted "
                            f"gauss_legendre_f64. Optional external adapters run: {adapters_label}."
                        ),
                    },
                },
            ]
        )

    if exposure is not None:
        monotonic_ok = True
        for cadence in exposure["cadences_sec"]:
            c_rows = sorted(
                (r for r in exposure["rows"] if r["cadence_sec"] == cadence),
                key=lambda r: r["supersample_n"],
            )
            errs = [r["max_error_ppm"] for r in c_rows]
            if any(errs[i] < errs[i + 1] for i in range(len(errs) - 1)):
                monotonic_ok = False

        row_600_n1 = next(
            r for r in exposure["rows"] if r["cadence_sec"] == 600 and r["supersample_n"] == 1
        )
        row_1800_n1 = next(
            r for r in exposure["rows"] if r["cadence_sec"] == 1800 and r["supersample_n"] == 1
        )
        row_1800_n21 = next(
            r for r in exposure["rows"] if r["cadence_sec"] == 1800 and r["supersample_n"] == 21
        )
        exposure_1800_n1_safe = row_1800_n1["max_error_ppm"] < 10.0

        gates.extend(
            [
                {"id": "exposure_monotonic_convergence", "passed": monotonic_ok, "must_pass": True},
                {"id": "exposure_1800s_n1_under_10ppm", "passed": exposure_1800_n1_safe, "must_pass": False},
            ]
        )

        exp_src = resolve_source_location(exposure_flux_supersampled)
        headline_findings.append(
            {
                "id": "exposure_binning_1800s",
                "chapter": "exposure",
                "title": "Un-supersampled 1800s cadence distorts high-impact transits by >1000 ppm",
                "metric": f"{row_1800_n1['max_error_ppm']:.1f} ppm (N=1) -> {row_1800_n21['max_error_ppm']:.2f} ppm (N=21)",
                "detail": (
                    "For a P=2.5 d, a/R*=7.5, b=0.85 transit, Kipping (2010) midpoint resampling "
                    "reduces 30-minute exposure distortion monotonically by nearly three orders of magnitude."
                ),
                "severity": "warn",
                "gate_kind": "pitfall",
                "evidence": [
                    {"section": "exposure_row", "id": "1800-1"},
                    {"section": "exposure_row", "id": "1800-21"},
                    {"section": "exposure_row", "id": "600-1"},
                ],
                "related_nodes": [
                    "tool-exocommons-harness",
                    "mission-tess",
                    "mission-kepler-k2",
                    "mast-tess",
                    "tool-batman",
                    "lib-jaxoplanet",
                    "lab-cool-worlds",
                ],
                "related_archives": ["mast-tess"],
                "reproduce_cmd": "uv run exocommons-bench run --only exposure",
                "source": exp_src,
                "explainer": {
                    "beginner": (
                        "A 30-minute (1800-second) telescope exposure blurs starlight like a long "
                        "camera shutter. If you only compute the planet's position at the middle of "
                        "each 30-minute bin (N = 1), your model disagrees with the true blurred "
                        f"brightness by {row_1800_n1['max_error_ppm']:.1f} ppm as the planet enters "
                        "and leaves the star. Averaging 21 evenly spaced moments inside each exposure "
                        f"(supersampling, N = 21) cuts that error down to {row_1800_n21['max_error_ppm']:.2f} ppm."
                    ),
                    "intermediate": (
                        "Fitting 1800 s Kepler long-cadence or early TESS FFI light curves without "
                        f"supersampling (N = 1) adds {row_1800_n1['max_error_ppm']:.1f} ppm error on "
                        f"a short-period high-impact transit (and {row_600_n1['max_error_ppm']:.1f} ppm "
                        "even at 600 s TESS FFI cadence). Enable supersample_factor >= 7 (11 to 21 "
                        "for strict < 5 ppm fits) and pass exact exposure time in batman, jaxoplanet, "
                        "or exposure_flux_supersampled."
                    ),
                    "expert": (
                        f"Kipping (2010, MNRAS 408, 1758) Eq. (36) midpoint resampling implemented in "
                        f"{exp_src['path']}:L{exp_src['line']} ({exp_src['symbol']}) for P = 2.5 d, "
                        f"a/R* = 7.5, b = 0.85, p = 0.1, u1 = 0.3, u2 = 0.2 across cadences [20, 120, "
                        f"200, 600, 1800] s, verified against contact-split 64-node GL time quadrature "
                        f"(cross-checked < 1e-4 ppm vs. 25-digit mpmath.quad). At 1800 s, max residual "
                        f"drops monotonically from {row_1800_n1['max_error_ppm']:.1f} ppm (N=1) to "
                        f"{row_1800_n21['max_error_ppm']:.2f} ppm (N=21)."
                    ),
                },
            }
        )

    if ldc3 is not None:
        ldc3_rt_f64_ok = ldc3["roundtrip_f64_max_err"] < 1e-11
        ldc3_full_valid = ldc3["physical_validity_pass_rate"] >= 1.0 - 1e-9

        gates.extend(
            [
                {"id": "ldc3_f64_roundtrip_under_1e11", "passed": ldc3_rt_f64_ok, "must_pass": True},
                {"id": "ldc3_100pct_unit_cube_validity", "passed": ldc3_full_valid, "must_pass": False},
            ]
        )

        ldc3_src = resolve_source_location(run_ldc3_audit)
        headline_findings.append(
            {
                "id": "ldc3_cone_approximation",
                "chapter": "ldc3",
                "title": "Kipping (2016) LDC3 achieves ~98.2% validity and ~94.0% coverage",
                "metric": (
                    f"{ldc3['physical_validity_pass_rate'] * 100:.2f}% valid, "
                    f"{ldc3['coverage_in_unit_cube_rate'] * 100:.2f}% coverage"
                ),
                "detail": (
                    f"Interior f64 round-trip error stays at {ldc3['roundtrip_f64_max_err']:.2e}, "
                    "but the analytic circular cone cap protrudes past c2+c3+c4=1 at all four alpha_h=1 "
                    "corners (I(0) = -0.00486 < 0) and misses the low-c4 wedge."
                ),
                "severity": "info",
                "gate_kind": "pitfall",
                "evidence": [
                    {"section": "ldc3_corner", "id": "(1,0,0)"},
                    {"section": "ldc3_corner", "id": "(1,1,0)"},
                    {"section": "ldc3_corner", "id": "(0,0,0)"},
                ],
                "related_nodes": [
                    "tool-exocommons-harness",
                    "tool-ldc3",
                    "lab-cool-worlds",
                    "tool-batman",
                ],
                "related_archives": [],
                "reproduce_cmd": "uv run exocommons-bench run --only ldc3",
                "source": ldc3_src,
                "explainer": {
                    "beginner": (
                        "Stars fade in brightness toward their outer rim (limb darkening). To sample "
                        "realistic 3-parameter brightness curves cleanly, Kipping (2016) mapped a "
                        "0-to-1 coordinate cube (LDC3) onto an analytic cone. Testing ExoCommons' "
                        "implementation of those published constants confirms ~98.2% of random draws "
                        "yield valid stars and ~94.0% of all valid stars fit inside the cube, while "
                        "a tiny ~1.8% sliver at the top edge (alpha_h = 1) dips slightly negative."
                    ),
                    "intermediate": (
                        f"Kipping (2016) LDC3 round-trips cleanly in float64 "
                        f"({ldc3['roundtrip_f64_max_err']:.2e} max error vs. "
                        f"{ldc3['roundtrip_f32_max_err']:.2e} in float32) with a constant interior "
                        "Jacobian. When using LDC3 as a uniform MCMC/nested-sampling prior, keep the "
                        "mapping in float64 and reject or guard proposals where c2 + c3 + c4 > 1 "
                        "(which occurs near alpha_h = 1)."
                    ),
                    "expert": (
                        f"Five-part Monte Carlo audit ({ldc3_src['path']}:L{ldc3_src['line']}, "
                        f"{ldc3_src['symbol']}, N={ldc3['sample_count']}) of Kipping (2016, MNRAS "
                        "455, 1680) for the Sing (2009, A&A 505, 891) 3-parameter law using canonical "
                        f"davidkipping/LDC3 constants. Interior f64 round-trip error is "
                        f"{ldc3['roundtrip_f64_max_err']:.2e}; 200-point mu-grid physical validity is "
                        f"{ldc3['physical_validity_pass_rate'] * 100:.2f}%; bounding-box rejection "
                        f"coverage inside [0,1]^3 is {ldc3['coverage_in_unit_cube_rate'] * 100:.2f}%; "
                        "all four alpha_h=1 corners exceed c2 + c3 + c4 = 1 (I(0) = -0.00486)."
                    ),
                },
            }
        )

    if vetting is not None:
        checks_by_id = {c["id"]: c for c in vetting["checks"]}
        nan_ok = checks_by_id["spoc_nan_gap_handling"]["status"] == "pass"
        recovery_ok = checks_by_id["spoc_momentum_dump_recovery"]["status"] == "pass"
        neb_and_trilegal_ok = (
            checks_by_id["neb_dilution_sensitivity"]["status"] == "pass"
            and checks_by_id["trilegal_unreachable_fallback"]["status"] == "pass"
        )

        gates.extend(
            [
                {"id": "vetting_spoc_nan_handling", "passed": nan_ok, "must_pass": True},
                {"id": "vetting_spoc_momentum_recovery", "passed": recovery_ok, "must_pass": True},
                {"id": "vetting_neb_and_trilegal_fallback", "passed": neb_and_trilegal_ok, "must_pass": True},
            ]
        )

        crowding_85 = next(
            r for r in vetting["crowding_double_correction"] if abs(r["crowdsap"] - 0.85) < 1e-6
        )
        crowding_50 = next(
            r for r in vetting["crowding_double_correction"] if abs(r["crowdsap"] - 0.50) < 1e-6
        )

        crowd_src = resolve_source_location(compute_crowding_double_correction)
        headline_findings.append(
            {
                "id": "pdcsap_double_crowding",
                "chapter": "vetting",
                "title": "Double-applying CROWDSAP to PDCSAP inflates planet radii by 8% to 41%",
                "metric": (
                    f"+{crowding_85['radius_bias_pct']:.2f}% R_p at CROWDSAP=0.85 "
                    f"(+{crowding_50['radius_bias_pct']:.2f}% at 0.50)"
                ),
                "detail": (
                    "SPOC PDCSAP flux already removes aperture crowding; dividing depths by CROWDSAP "
                    f"again biases a 1000 ppm transit to {crowding_85['double_corrected_depth_ppm']:.1f} ppm "
                    "at CROWDSAP=0.85."
                ),
                "severity": "warn",
                "gate_kind": "pitfall",
                "evidence": [
                    {"section": "crowding_row", "id": "0.85"},
                    {"section": "crowding_row", "id": "0.50"},
                    {"section": "vetting_check", "id": "pdcsap_crowding_double_correction"},
                ],
                "related_nodes": [
                    "tool-exocommons-harness",
                    "mission-tess",
                    "mast-tess",
                    "exofop-tess",
                    "tool-triceratops",
                    "gap-blended-fp-vetting",
                ],
                "related_archives": ["mast-tess", "exofop-tess"],
                "reproduce_cmd": "uv run exocommons-bench run --only vetting",
                "source": crowd_src,
                "explainer": {
                    "beginner": (
                        "TESS pixels are wide enough that light from nearby background stars spills "
                        "into the same measurement box as the target star, making a planet's shadow "
                        "look shallower. The FITS header value CROWDSAP records what fraction of "
                        "light came from the target star, and NASA's cleaned PDCSAP light curve "
                        "already applies that fix. Applying CROWDSAP a second time inflates the "
                        f"measured planet radius by {crowding_85['radius_bias_pct']:.2f}% at "
                        f"CROWDSAP = 0.85 and {crowding_50['radius_bias_pct']:.2f}% at CROWDSAP = 0.50."
                    ),
                    "intermediate": (
                        "SPOC PDCSAP_FLUX already subtracts the (1 - CROWDSAP) contaminating light "
                        "and scales by FLFRCSAP. Never divide PDCSAP transit depths by CROWDSAP "
                        "again; apply crowding corrections yourself only on raw SAP_FLUX or custom "
                        "FFI aperture light curves, and verify dilution assumptions when passing "
                        "light curves to TRICERATOPS."
                    ),
                    "expert": (
                        f"Analytical crowding double-correction audit ({crowd_src['path']}:"
                        f"L{crowd_src['line']}, {crowd_src['symbol']}) per TESS SPOC ICD "
                        "(EXP-TESS-ARC-ICD-TM-0014-Rev-F). Re-dividing a 1000 ppm PDCSAP transit "
                        "depth by CROWDSAP scales depth by 1 / CROWDSAP and inferred R_p by "
                        f"1 / sqrt(CROWDSAP) - 1, yielding {crowding_85['double_corrected_depth_ppm']:.1f} ppm "
                        f"(+{crowding_85['radius_bias_pct']:.2f}% R_p) at CROWDSAP = 0.85 and "
                        f"{crowding_50['double_corrected_depth_ppm']:.1f} ppm "
                        f"(+{crowding_50['radius_bias_pct']:.2f}% R_p) at CROWDSAP = 0.50."
                    ),
                },
            }
        )

    passed_gates = sum(1 for g in gates if g["passed"])
    failed_gates = len(gates) - passed_gates
    reference_passed = sum(1 for g in gates if g["must_pass"] and g["passed"])
    reference_failed = sum(1 for g in gates if g["must_pass"] and not g["passed"])
    pitfalls_confirmed = sum(1 for g in gates if (not g["must_pass"]) and (not g["passed"]))

    summary = {
        "total_checks": len(gates),
        "passed_gates": passed_gates,
        "failed_gates": failed_gates,
        "reference_passed": reference_passed,
        "reference_failed": reference_failed,
        "pitfalls_confirmed": pitfalls_confirmed,
        "headline_findings": headline_findings,
    }
    return summary, gates


def run_all_benchmarks(
    dps: int = DEFAULT_DPS,
    ldc3_samples: int = 10000,
    seed: int = 20261130,
    only: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute verification benchmark suites and assemble the canonical JSON payload."""
    if only is not None and only not in VALID_SUITES:
        raise ValueError(f"Unknown --only suite {only!r}. Expected one of: {', '.join(VALID_SUITES)}")

    run_transit = only in (None, "transit")
    run_exposure = only in (None, "exposure")
    run_ldc3 = only in (None, "ldc3")
    run_vetting = only in (None, "vetting")

    optional_adapters = detect_optional_adapters()
    transit = run_transit_benchmarks(dps=dps) if run_transit else None
    exposure = run_exposure_benchmark() if run_exposure else None
    ldc3 = run_ldc3_audit(sample_count=ldc3_samples, seed=seed) if run_ldc3 else None
    vetting = run_vetting_diagnostics(seed=seed) if run_vetting else None

    summary, gates = evaluate_gates_and_findings(
        transit=transit,
        exposure=exposure,
        ldc3=ldc3,
        vetting=vetting,
        optional_adapters=optional_adapters,
    )

    reproduce_cmd = (
        FULL_REPRODUCE_CMD
        if only is None
        else f"cd packages/harness && uv run exocommons-bench run --only {only}"
    )

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo": resolve_repo_metadata(),
        "reproduce_cmd": reproduce_cmd,
        "environment": {
            "python": platform.python_version(),
            "numpy": str(np.__version__),
            "mpmath_dps": int(dps),
            "optional_adapters": optional_adapters,
        },
        "summary": summary,
    }
    if only is not None:
        payload["selected_suite"] = only
    if transit is not None:
        payload["transit_accuracy"] = transit
    if exposure is not None:
        payload["exposure_integration"] = exposure
    if ldc3 is not None:
        payload["ldc3_audit"] = ldc3
    if vetting is not None:
        payload["vetting_diagnostics"] = vetting

    return sanitize_json_value(payload), gates


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="exocommons-bench",
        description="Run ExoCommons differential verification and CI benchmark suites.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Execute benchmark suites and write JSON + Markdown outputs.")
    run_p.add_argument(
        "--only",
        choices=list(VALID_SUITES),
        default=None,
        help="Run only one benchmark chapter: transit, exposure, ldc3, or vetting (default: all).",
    )
    run_p.add_argument(
        "--out-json",
        type=Path,
        default=Path("benchmarks.json"),
        help="Output path for machine-readable benchmarks JSON.",
    )
    run_p.add_argument(
        "--out-md",
        type=Path,
        default=Path("benchmark-report.md"),
        help="Output path for human-readable Markdown report.",
    )
    run_p.add_argument(
        "--dps",
        type=int,
        default=DEFAULT_DPS,
        help="Decimal digits of precision for the mpmath transit oracle (default: 50).",
    )
    run_p.add_argument(
        "--ldc3-samples",
        type=int,
        default=10000,
        help="Monte Carlo sample count for the Kipping (2016) LDC3 audit (default: 10000).",
    )
    run_p.add_argument(
        "--seed",
        type=int,
        default=20261130,
        help="Deterministic PRNG seed (default: 20261130).",
    )
    run_p.add_argument(
        "--fail-on-pitfalls",
        action="store_true",
        help="Return non-zero exit status if pitfall-demonstration gates fail as well as reference gates.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `exocommons-bench`."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        payload, gates = run_all_benchmarks(
            dps=args.dps,
            ldc3_samples=args.ldc3_samples,
            seed=args.seed,
            only=args.only,
        )
        out_json: Path = args.out_json
        out_md: Path = args.out_md
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_md.parent.mkdir(parents=True, exist_ok=True)

        # allow_nan=False enforces strict JSON with zero NaN/Inf tokens.
        json_text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
        out_json.write_text(json_text, encoding="utf-8")

        md_text = render_markdown_report(payload)
        out_md.write_text(md_text, encoding="utf-8")

        ref_failures = [g["id"] for g in gates if g["must_pass"] and not g["passed"]]
        all_failures = [g["id"] for g in gates if not g["passed"]]
        summary = payload["summary"]
        print(
            f"Wrote {out_json} ({len(json_text)} bytes) and {out_md} ({len(md_text)} bytes). "
            f"Reference gates: {summary['reference_passed']} passed / {summary['reference_failed']} failed; "
            f"Pitfalls confirmed: {summary['pitfalls_confirmed']}."
        )
        if ref_failures:
            print(f"Reference regression gate failures: {', '.join(ref_failures)}", file=sys.stderr)
            return 1
        if args.fail_on_pitfalls and all_failures:
            print(f"Pitfall audit gates failed: {', '.join(all_failures)}", file=sys.stderr)
            return 1
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
