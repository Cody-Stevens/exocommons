"""Tests for vetting diagnostics, CLI runner, --only filtering, Markdown report, and v1.1.0 JSON schema."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from exocommons_harness.runner import main as cli_main
from exocommons_harness.transit_diff import MA_F64_SINGULARITY_REGIMES
from exocommons_harness.vetting_checks import (
    analyze_spoc_light_curve,
    compute_crowding_double_correction,
    generate_spoc_like_light_curve,
    query_trilegal_with_fallback,
    run_vetting_diagnostics,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _assert_explainer(obj: Any, ctx: str) -> None:
    assert isinstance(obj, dict), f"Missing explainer dict on {ctx}"
    assert set(obj.keys()) == {"beginner", "intermediate", "expert"}, f"Bad explainer keys on {ctx}"
    for track, text in obj.items():
        assert isinstance(text, str) and len(text.strip()) >= 20, f"Short/empty {track} explainer on {ctx}"
        assert "\u2014" not in text, f"Forbidden em dash in {ctx}.{track}"


def _assert_verified_source(src: dict[str, Any], ctx: str) -> None:
    assert set(src.keys()) >= {"path", "symbol", "line"}, f"Incomplete source metadata on {ctx}"
    assert isinstance(src["path"], str) and src["path"].startswith("packages/harness/src/exocommons_harness/")
    assert isinstance(src["symbol"], str) and src["symbol"]
    assert isinstance(src["line"], int) and src["line"] >= 1

    target_file = REPO_ROOT / src["path"]
    assert target_file.is_file(), f"Source path does not exist for {ctx}: {target_file}"
    lines = target_file.read_text(encoding="utf-8").splitlines()
    assert src["line"] <= len(lines), f"Line out of range for {ctx}: {src}"
    actual_line = lines[src["line"] - 1].lstrip()
    assert actual_line.startswith(f"def {src['symbol']}("), (
        f"Expected `def {src['symbol']}(` at {src['path']}:{src['line']} for {ctx}, got: {actual_line!r}"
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
    assert checks["spoc_nan_gap_handling"]["gate_kind"] == "reference"
    assert checks["spoc_momentum_dump_recovery"]["status"] == "pass"
    assert checks["spoc_momentum_dump_recovery"]["gate_kind"] == "reference"
    assert checks["neb_dilution_sensitivity"]["status"] == "pass"
    assert checks["neb_dilution_sensitivity"]["gate_kind"] == "reference"
    assert checks["trilegal_unreachable_fallback"]["status"] == "pass"
    assert checks["trilegal_unreachable_fallback"]["gate_kind"] == "reference"
    assert checks["pdcsap_crowding_double_correction"]["status"] == "warn"
    assert checks["pdcsap_crowding_double_correction"]["gate_kind"] == "pitfall"


def test_cli_end_to_end_and_v110_schema(tmp_path: Path) -> None:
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

    # Top-level v1.1.0 schema contract (backward-compatible with v1 + additive fields).
    expected_top = {
        "schema_version",
        "generated_at",
        "repo",
        "reproduce_cmd",
        "environment",
        "summary",
        "transit_accuracy",
        "exposure_integration",
        "ldc3_audit",
        "vetting_diagnostics",
    }
    assert set(data.keys()) == expected_top
    assert data["schema_version"] == "1.1.0"
    assert data["repo"]["url"] == "https://github.com/Cody-Stevens/exocommons"
    assert isinstance(data["repo"]["commit"], str) and (
        data["repo"]["commit"] == "main" or len(data["repo"]["commit"]) == 40
    )
    assert "exocommons-bench run" in data["reproduce_cmd"]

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
        "reference_passed",
        "reference_failed",
        "pitfalls_confirmed",
        "headline_findings",
    }
    assert summary["total_checks"] == 12
    assert summary["passed_gates"] + summary["failed_gates"] == summary["total_checks"]
    assert summary["reference_passed"] == 8
    assert summary["reference_failed"] == 0
    assert summary["pitfalls_confirmed"] == 4
    assert len(summary["headline_findings"]) == 5

    valid_chapters = {"transit", "exposure", "ldc3", "vetting"}
    valid_ev_sections = {"transit_regime", "exposure_row", "ldc3_corner", "crowding_row", "vetting_check"}
    for finding in summary["headline_findings"]:
        assert set(finding.keys()) == {
            "id",
            "chapter",
            "title",
            "metric",
            "detail",
            "severity",
            "gate_kind",
            "evidence",
            "related_nodes",
            "related_archives",
            "reproduce_cmd",
            "source",
            "explainer",
        }
        assert finding["chapter"] in valid_chapters
        assert finding["severity"] in {"info", "warn", "critical"}
        assert finding["gate_kind"] in {"reference", "pitfall"}
        assert len(finding["evidence"]) >= 1
        for ev in finding["evidence"]:
            assert ev["section"] in valid_ev_sections
            assert isinstance(ev["id"], str) and ev["id"]
        assert isinstance(finding["related_nodes"], list) and finding["related_nodes"]
        assert isinstance(finding["related_archives"], list)
        assert f"--only {finding['chapter']}" in finding["reproduce_cmd"]
        _assert_verified_source(finding["source"], f"finding:{finding['id']}")
        _assert_explainer(finding["explainer"], f"finding:{finding['id']}")

    # Transit accuracy block.
    transit = data["transit_accuracy"]
    assert {"regimes", "z_profile", "source", "related_nodes", "related_archives", "gate_kind", "explainer"}.issubset(
        transit.keys()
    )
    _assert_verified_source(transit["source"], "transit_accuracy")
    _assert_explainer(transit["explainer"], "transit_accuracy")
    assert len(transit["regimes"]) == 8
    for reg in transit["regimes"]:
        assert set(reg.keys()) == {
            "id",
            "label",
            "p",
            "z_description",
            "z_values",
            "gate_ppm",
            "u1",
            "u2",
            "source",
            "related_nodes",
            "explainer",
            "models",
        }
        assert reg["gate_ppm"] == 1.0
        assert isinstance(reg["z_values"], list) and len(reg["z_values"]) >= 4
        _assert_verified_source(reg["source"], f"regime:{reg['id']}")
        _assert_explainer(reg["explainer"], f"regime:{reg['id']}")
        assert reg["related_nodes"]

        for m in reg["models"]:
            assert set(m.keys()) == {
                "name",
                "dtype",
                "max_error_ppm",
                "median_error_ppm",
                "nan_count",
                "eval_us",
                "pass",
                "gate_kind",
                "implementation",
            }
            assert m["dtype"] in {"f64", "f32"}
            assert m["gate_kind"] in {"reference", "pitfall"}
            if m["name"] == "gauss_legendre_f64":
                assert m["gate_kind"] == "reference"
            elif m["name"] == "mandel_agol_f32":
                assert m["gate_kind"] == "pitfall"
            elif m["name"] == "mandel_agol_f64":
                expected_gk = "pitfall" if reg["id"] in MA_F64_SINGULARITY_REGIMES else "reference"
                assert m["gate_kind"] == expected_gk

            impl = m["implementation"]
            assert set(impl.keys()) == {"kind", "path", "symbol", "line", "upstream_node"}
            assert impl["kind"] in {"in_repo_reference", "external_adapter"}
            _assert_verified_source(impl, f"model:{reg['id']}:{m['name']}")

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
    assert {
        "cadences_sec",
        "source",
        "related_nodes",
        "related_archives",
        "gate_kind",
        "orbit",
        "explainer",
        "rows",
    }.issubset(exp.keys())
    _assert_verified_source(exp["source"], "exposure_integration")
    _assert_explainer(exp["explainer"], "exposure_integration")
    assert exp["cadences_sec"] == [20, 120, 200, 600, 1800]
    for row in exp["rows"]:
        assert set(row.keys()) == {
            "id",
            "cadence_sec",
            "supersample_n",
            "max_error_ppm",
            "ingress_distortion_ppm",
            "impact_param",
        }
        assert row["id"] == f"{row['cadence_sec']}-{row['supersample_n']}"

    # LDC3 audit block.
    ldc3 = data["ldc3_audit"]
    assert {
        "law_citation",
        "sample_count",
        "roundtrip_f64_max_err",
        "roundtrip_f32_max_err",
        "physical_validity_pass_rate",
        "coverage_in_unit_cube_rate",
        "uniformity_ks_stats",
        "source",
        "related_nodes",
        "related_archives",
        "gate_kind",
        "explainer",
        "boundary_checks",
    }.issubset(ldc3.keys())
    _assert_verified_source(ldc3["source"], "ldc3_audit")
    _assert_explainer(ldc3["explainer"], "ldc3_audit")
    assert set(ldc3["uniformity_ks_stats"].keys()) == {"c2", "c3", "c4"}
    assert len(ldc3["boundary_checks"]) == 8
    for bc in ldc3["boundary_checks"]:
        assert set(bc.keys()) == {"id", "corner", "c2", "c3", "c4", "valid", "note"}
        assert bc["id"] == bc["corner"]

    # Vetting diagnostics block.
    vet = data["vetting_diagnostics"]
    assert {
        "source",
        "related_nodes",
        "related_archives",
        "gate_kind",
        "explainer",
        "crowding_double_correction",
        "checks",
    }.issubset(vet.keys())
    _assert_verified_source(vet["source"], "vetting_diagnostics")
    _assert_explainer(vet["explainer"], "vetting_diagnostics")
    for row in vet["crowding_double_correction"]:
        assert set(row.keys()) == {
            "id",
            "crowdsap",
            "true_depth_ppm",
            "double_corrected_depth_ppm",
            "radius_bias_pct",
        }
    for chk in vet["checks"]:
        assert set(chk.keys()) == {
            "id",
            "name",
            "status",
            "gate_kind",
            "summary",
            "source",
            "related_nodes",
            "related_archives",
            "explainer",
        }
        assert chk["status"] in {"pass", "warn", "fail"}
        assert chk["gate_kind"] in {"reference", "pitfall"}
        _assert_verified_source(chk["source"], f"vetting_check:{chk['id']}")
        _assert_explainer(chk["explainer"], f"vetting_check:{chk['id']}")


@pytest.mark.parametrize(
    ("suite", "expected_section", "expected_findings"),
    [
        ("transit", "transit_accuracy", 2),
        ("exposure", "exposure_integration", 1),
        ("ldc3", "ldc3_audit", 1),
        ("vetting", "vetting_diagnostics", 1),
    ],
)
def test_cli_only_filter(
    tmp_path: Path,
    suite: str,
    expected_section: str,
    expected_findings: int,
) -> None:
    out_json = tmp_path / f"{suite}.json"
    out_md = tmp_path / f"{suite}.md"

    exit_code = cli_main(
        [
            "run",
            "--only",
            suite,
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--ldc3-samples",
            "1000",
        ]
    )
    assert exit_code == 0
    raw_json = out_json.read_text(encoding="utf-8")
    raw_md = out_md.read_text(encoding="utf-8")
    assert "\u2014" not in raw_json
    assert "\u2014" not in raw_md

    data = json.loads(raw_json)
    assert data["selected_suite"] == suite
    assert f"--only {suite}" in data["reproduce_cmd"]
    assert expected_section in data
    all_sections = {"transit_accuracy", "exposure_integration", "ldc3_audit", "vetting_diagnostics"}
    for other in all_sections - {expected_section}:
        assert other not in data

    findings = data["summary"]["headline_findings"]
    assert len(findings) == expected_findings
    assert all(f["chapter"] == suite for f in findings)
    assert data["summary"]["reference_failed"] == 0


def test_harness_files_contain_no_em_dashes_or_ai_trailers() -> None:
    pkg_root = Path(__file__).resolve().parent.parent
    forbidden_trailers = ("Co-Authored-By:", "Generated with ", "Signed-off-by:")
    for subdir in ("src", "tests"):
        for file_path in (pkg_root / subdir).rglob("*"):
            if file_path.is_file() and file_path.suffix in {".py", ".json", ".md", ".toml"}:
                content = file_path.read_text(encoding="utf-8")
                assert "\u2014" not in content, f"Forbidden em dash in {file_path}"
                if file_path.name != "test_vetting_and_schema.py":
                    for trailer in forbidden_trailers:
                        assert trailer not in content, f"Forbidden trailer {trailer!r} in {file_path}"
