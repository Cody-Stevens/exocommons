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

from exocommons_harness.exposure_bench import run_exposure_benchmark
from exocommons_harness.ldc3_verify import run_ldc3_audit
from exocommons_harness.oracle import DEFAULT_DPS
from exocommons_harness.report import render_markdown_report
from exocommons_harness.transit_diff import (
    detect_optional_adapters,
    run_transit_benchmarks,
)
from exocommons_harness.vetting_checks import run_vetting_diagnostics

SCHEMA_VERSION = "1.0.0"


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
    transit: dict[str, Any],
    exposure: dict[str, Any],
    ldc3: dict[str, Any],
    vetting: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate deterministic CI regression gates and derive headline findings."""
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

    # Exposure monotonicity check per cadence.
    monotonic_ok = True
    for cadence in exposure["cadences_sec"]:
        c_rows = sorted(
            (r for r in exposure["rows"] if r["cadence_sec"] == cadence),
            key=lambda r: r["supersample_n"],
        )
        errs = [r["max_error_ppm"] for r in c_rows]
        if any(errs[i] < errs[i + 1] for i in range(len(errs) - 1)):
            monotonic_ok = False

    row_1800_n1 = next(
        r for r in exposure["rows"] if r["cadence_sec"] == 1800 and r["supersample_n"] == 1
    )
    row_1800_n21 = next(
        r for r in exposure["rows"] if r["cadence_sec"] == 1800 and r["supersample_n"] == 21
    )
    exposure_1800_n1_safe = row_1800_n1["max_error_ppm"] < 10.0

    ldc3_rt_f64_ok = ldc3["roundtrip_f64_max_err"] < 1e-11
    ldc3_full_valid = ldc3["physical_validity_pass_rate"] >= 1.0 - 1e-9

    checks_by_id = {c["id"]: c for c in vetting["checks"]}
    nan_ok = checks_by_id["spoc_nan_gap_handling"]["status"] == "pass"
    recovery_ok = checks_by_id["spoc_momentum_dump_recovery"]["status"] == "pass"
    neb_and_trilegal_ok = (
        checks_by_id["neb_dilution_sensitivity"]["status"] == "pass"
        and checks_by_id["trilegal_unreachable_fallback"]["status"] == "pass"
    )

    # Gates distinguish reference-suite regressions (must_pass=True) from
    # deliberate scientific pitfall demonstrations (must_pass=False).
    gates: list[dict[str, Any]] = [
        {"id": "gl_f64_all_regimes_sub_ppm", "passed": gl_all_pass, "must_pass": True},
        {"id": "ma_f64_zero_nans", "passed": ma64_zero_nans, "must_pass": True},
        {"id": "ma_f64_non_tangency_sub_ppm", "passed": ma64_non_tangency_pass, "must_pass": True},
        {"id": "ma_f64_all_regimes_sub_ppm", "passed": ma64_all_pass, "must_pass": False},
        {"id": "ma_f32_all_regimes_sub_ppm", "passed": ma32_all_pass, "must_pass": False},
        {"id": "exposure_monotonic_convergence", "passed": monotonic_ok, "must_pass": True},
        {"id": "exposure_1800s_n1_under_10ppm", "passed": exposure_1800_n1_safe, "must_pass": False},
        {"id": "ldc3_f64_roundtrip_under_1e11", "passed": ldc3_rt_f64_ok, "must_pass": True},
        {"id": "ldc3_100pct_unit_cube_validity", "passed": ldc3_full_valid, "must_pass": False},
        {"id": "vetting_spoc_nan_handling", "passed": nan_ok, "must_pass": True},
        {"id": "vetting_spoc_momentum_recovery", "passed": recovery_ok, "must_pass": True},
        {"id": "vetting_neb_and_trilegal_fallback", "passed": neb_and_trilegal_ok, "must_pass": True},
    ]

    crowding_85 = next(
        r for r in vetting["crowding_double_correction"] if abs(r["crowdsap"] - 0.85) < 1e-6
    )
    crowding_50 = next(
        r for r in vetting["crowding_double_correction"] if abs(r["crowdsap"] - 0.50) < 1e-6
    )

    headline_findings: list[dict[str, str]] = [
        {
            "id": "f32_precision_collapse",
            "title": "Naive float32 Mandel-Agol fails near contact and terrestrial scales",
            "metric": f"{ma32_worst[1]:,.1f} ppm peak error ({ma32_fail_count}/{len(regimes)} regimes failed)",
            "detail": (
                f"Single-precision Mandel-Agol peaks at {ma32_worst[1]:,.1f} ppm in {ma32_worst[0]} "
                f"and produces {ma32_small_p:.1f} ppm error on a 1.15 ppm terrestrial transit (p=0.001), "
                "reproducing the default float32 JAX trap."
            ),
            "severity": "critical",
        },
        {
            "id": "ma_f64_inner_tangency_pole",
            "title": "Canonical float64 Mandel-Agol spikes within 1e-12 of z = p",
            "metric": f"{ma64_worst[1]:.2f} ppm at {ma64_worst[0]} vs. {gl_worst_ppm:.2e} ppm for GL-64",
            "detail": (
                "Direct evaluation of (q/a)*Pi in canonical Mandel-Agol (2002) suffers cancellation "
                f"near abs(z - p) <= 1e-10, whereas cosine-substituted 64-node Gauss-Legendre stays "
                f"below {max(gl_worst_ppm, 1e-5):.5f} ppm across all 8 pathological regimes with 0 NaNs."
            ),
            "severity": "warn",
        },
        {
            "id": "exposure_binning_1800s",
            "title": "Un-supersampled 1800s cadence distorts high-impact transits by >1000 ppm",
            "metric": f"{row_1800_n1['max_error_ppm']:.1f} ppm (N=1) -> {row_1800_n21['max_error_ppm']:.2f} ppm (N=21)",
            "detail": (
                "For a P=2.5 d, a/R*=7.5, b=0.85 transit, Kipping (2010) midpoint resampling "
                "reduces 30-minute exposure distortion monotonically by nearly three orders of magnitude."
            ),
            "severity": "warn",
        },
        {
            "id": "ldc3_cone_approximation",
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
        },
        {
            "id": "pdcsap_double_crowding",
            "title": "Double-applying CROWDSAP to PDCSAP inflates planet radii by 8% to 41%",
            "metric": (
                f"+{crowding_85['radius_bias_pct']:.2f}% R_p at CROWDSAP=0.85 "
                f"(+{crowding_50['radius_bias_pct']:.2f}% at 0.50)"
            ),
            "detail": (
                "SPOC PDCSAP flux already removes aperture crowding; dividing depths by CROWDSAP "
                "again biases a 1000 ppm transit to 1176.5 ppm at CROWDSAP=0.85."
            ),
            "severity": "warn",
        },
    ]

    passed_gates = sum(1 for g in gates if g["passed"])
    failed_gates = len(gates) - passed_gates
    summary = {
        "total_checks": len(gates),
        "passed_gates": passed_gates,
        "failed_gates": failed_gates,
        "headline_findings": headline_findings,
    }
    return summary, gates


def run_all_benchmarks(
    dps: int = DEFAULT_DPS,
    ldc3_samples: int = 10000,
    seed: int = 20261130,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute every verification benchmark suite and assemble the canonical JSON payload."""
    transit = run_transit_benchmarks(dps=dps)
    exposure = run_exposure_benchmark()
    ldc3 = run_ldc3_audit(sample_count=ldc3_samples, seed=seed)
    vetting = run_vetting_diagnostics(seed=seed)

    summary, gates = evaluate_gates_and_findings(transit, exposure, ldc3, vetting)

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "python": platform.python_version(),
            "numpy": str(np.__version__),
            "mpmath_dps": int(dps),
            "optional_adapters": detect_optional_adapters(),
        },
        "summary": summary,
        "transit_accuracy": transit,
        "exposure_integration": exposure,
        "ldc3_audit": ldc3,
        "vetting_diagnostics": vetting,
    }
    return sanitize_json_value(payload), gates


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="exocommons-bench",
        description="Run ExoCommons differential verification and CI benchmark suites.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Execute all benchmark suites and write JSON + Markdown outputs.")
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
        print(
            f"Wrote {out_json} ({len(json_text)} bytes) and {out_md} ({len(md_text)} bytes). "
            f"Gates: {payload['summary']['passed_gates']}/{payload['summary']['total_checks']} passed."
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
