"""Tests for vetting diagnostics, CLI runner, Markdown report, and JSON schema."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from exocommons_harness.runner import main as cli_main
from exocommons_harness.vetting_checks import (
    analyze_spoc_light_curve,
    compute_crowding_double_correction,
    generate_spoc_like_light_curve,
    query_trilegal_with_fallback,
    run_vetting_diagnostics,
)


def test_crowding_double_correction_math() -> None:
    rows = {r["crowdsap"]: r for r in compute_crowding_double_correction()}
    assert set(rows.keys()) == {0.5, 0.7, 0.85, 0.92, 0.98}
    assert rows[0.85]["double_corrected_depth_ppm"] == pytest.approx(1176.5, abs=0.1)
    assert rows[0.85]["radius_bias_pct"] == pytest.approx(8.47, abs=0.02)
    assert rows[0.5]["double_corrected_depth_ppm"] == pytest.approx(2000.0, abs=0.1)
    assert rows[0.5]["radius_bias_pct"] == pytest.approx(41.42, abs=0.02)


def test_spoc_synthetic_light_curve_and_recovery() -> None:
    lc = generate_spoc_like_light_curve(seed=20261130, injected_depth_ppm=250.0)
    stats = analyze_spoc_light_curve(lc)
    assert stats["nan_count"] > 500
    assert stats["rms_filtered_ppm"] < stats["rms_unfiltered_ppm"]
    assert stats["recovery_snr"] > 10.0
    assert abs(stats["recovered_depth_ppm"] - 250.0) < 40.0


def test_trilegal_fallback_and_live_transport() -> None:
    degraded = query_trilegal_with_fallback(290.97, 44.53)
    assert degraded["degraded_fallback"] is True
    assert degraded["background_density_per_arcmin2"] > 0.0

    live = query_trilegal_with_fallback(290.97, 44.53, transport=lambda _url: "1.75")
    assert live["degraded_fallback"] is False
    assert live["background_density_per_arcmin2"] == 1.75


def test_vetting_diagnostics_statuses() -> None:
    res = run_vetting_diagnostics()
    checks = {c["id"]: c for c in res["checks"]}
    assert checks["spoc_nan_gap_handling"]["status"] == "pass"
    assert checks["spoc_momentum_dump_recovery"]["status"] == "pass"
    assert checks["neb_dilution_sensitivity"]["status"] == "pass"
    assert checks["trilegal_unreachable_fallback"]["status"] == "pass"
    assert checks["pdcsap_crowding_double_correction"]["status"] == "warn"


def test_cli_end_to_end_and_architecture_schema(tmp_path: Path) -> None:
    out_json = tmp_path / "benchmarks.json"
    out_md = tmp_path / "benchmark-report.md"

    exit_code = cli_main(
        [
            "run",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--ldc3-samples",
            "2000",
        ]
    )
    assert exit_code == 0
    assert out_json.exists() and out_json.stat().st_size > 1000
    assert out_md.exists() and out_md.stat().st_size > 1000

    raw_json = out_json.read_text(encoding="utf-8")
    raw_md = out_md.read_text(encoding="utf-8")

    # Strict JSON safety: reject bare NaN/Infinity tokens and zero em dashes.
    def _reject_constant(token: str) -> None:
        raise AssertionError(f"Non-standard JSON constant found: {token}")

    data = json.loads(raw_json, parse_constant=_reject_constant)
    assert "\u2014" not in raw_json
    assert "\u2014" not in raw_md

    def _assert_all_finite(node: object) -> None:
        if isinstance(node, dict):
            for v in node.values():
                _assert_all_finite(v)
        elif isinstance(node, list):
            for v in node:
                _assert_all_finite(v)
        elif isinstance(node, float):
            assert node == node and abs(node) != float("inf")

    _assert_all_finite(data)

    # Top-level schema contract from ARCHITECTURE.md.
    expected_top = {
        "schema_version",
        "generated_at",
        "environment",
        "summary",
        "transit_accuracy",
        "exposure_integration",
        "ldc3_audit",
        "vetting_diagnostics",
    }
    assert set(data.keys()) == expected_top
    assert data["schema_version"] == "1.0.0"

    # Environment block.
    assert set(data["environment"].keys()) == {
        "python",
        "numpy",
        "mpmath_dps",
        "optional_adapters",
    }
    assert data["environment"]["mpmath_dps"] == 50

    # Summary block.
    summary = data["summary"]
    assert set(summary.keys()) == {
        "total_checks",
        "passed_gates",
        "failed_gates",
        "headline_findings",
    }
    assert summary["passed_gates"] + summary["failed_gates"] == summary["total_checks"]
    assert len(summary["headline_findings"]) >= 4
    for finding in summary["headline_findings"]:
        assert set(finding.keys()) == {"id", "title", "metric", "detail", "severity"}
        assert finding["severity"] in {"info", "warn", "critical"}

    # Transit accuracy block.
    transit = data["transit_accuracy"]
    assert set(transit.keys()) == {"regimes", "z_profile"}
    assert len(transit["regimes"]) == 8
    for reg in transit["regimes"]:
        assert set(reg.keys()) == {"id", "label", "p", "z_description", "u1", "u2", "models"}
        for m in reg["models"]:
            assert set(m.keys()) == {
                "name",
                "dtype",
                "max_error_ppm",
                "median_error_ppm",
                "nan_count",
                "eval_us",
                "pass",
            }
            assert m["dtype"] in {"f64", "f32"}

    assert len(transit["z_profile"]) >= 60
    for pt in transit["z_profile"]:
        assert set(pt.keys()) == {
            "z",
            "oracle_flux",
            "ma_f64_err_ppm",
            "ma_f32_err_ppm",
            "gl_f64_err_ppm",
        }

    # Exposure integration block.
    exp = data["exposure_integration"]
    assert set(exp.keys()) == {"cadences_sec", "rows"}
    assert exp["cadences_sec"] == [20, 120, 200, 600, 1800]
    for row in exp["rows"]:
        assert set(row.keys()) == {
            "cadence_sec",
            "supersample_n",
            "max_error_ppm",
            "ingress_distortion_ppm",
            "impact_param",
        }

    # LDC3 audit block.
    ldc3 = data["ldc3_audit"]
    assert set(ldc3.keys()) == {
        "law_citation",
        "sample_count",
        "roundtrip_f64_max_err",
        "roundtrip_f32_max_err",
        "physical_validity_pass_rate",
        "coverage_in_unit_cube_rate",
        "uniformity_ks_stats",
        "boundary_checks",
    }
    assert set(ldc3["uniformity_ks_stats"].keys()) == {"c2", "c3", "c4"}
    assert len(ldc3["boundary_checks"]) == 8
    for bc in ldc3["boundary_checks"]:
        assert set(bc.keys()) == {"corner", "c2", "c3", "c4", "valid", "note"}

    # Vetting diagnostics block.
    vet = data["vetting_diagnostics"]
    assert set(vet.keys()) == {"crowding_double_correction", "checks"}
    for row in vet["crowding_double_correction"]:
        assert set(row.keys()) == {
            "crowdsap",
            "true_depth_ppm",
            "double_corrected_depth_ppm",
            "radius_bias_pct",
        }
    for chk in vet["checks"]:
        assert set(chk.keys()) == {"id", "name", "status", "summary"}
        assert chk["status"] in {"pass", "warn", "fail"}
