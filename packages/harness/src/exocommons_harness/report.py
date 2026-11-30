"""Markdown report generator for ExoCommons verification benchmark runs."""

from __future__ import annotations

from typing import Any


def _fmt_num(value: float | None, decimals: int = 4) -> str:
    if value is None:
        return "N/A"
    if value == 0.0:
        return "0.0"
    if abs(value) < 10 ** (-decimals):
        return f"{value:.2e}"
    return f"{value:.{decimals}f}"


def _esc_cell(text: str) -> str:
    return text.replace("|", "\\|")


def _gate_badge(passed: bool, gate_kind: str) -> str:
    if gate_kind == "pitfall":
        return "PITFALL PASS" if passed else "PITFALL CONFIRMED"
    return "REFERENCE PASS" if passed else "REFERENCE FAIL"


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Render a concise, quantitative Markdown benchmark report from benchmarks.json data."""
    env = payload["environment"]
    summary = payload["summary"]
    repo = payload.get("repo", {})
    transit = payload.get("transit_accuracy")
    exposure = payload.get("exposure_integration")
    ldc3 = payload.get("ldc3_audit")
    vetting = payload.get("vetting_diagnostics")

    adapters_str = ", ".join(env["optional_adapters"]) if env["optional_adapters"] else "none installed"
    commit_str = repo.get("commit", "main")
    repo_url = repo.get("url", "https://github.com/Cody-Stevens/exocommons")

    lines: list[str] = [
        "# ExoCommons Verification Benchmark Report",
        "",
        f"- **Schema Version:** `{payload['schema_version']}`",
        f"- **Generated (UTC):** `{payload['generated_at']}`",
        f"- **Repository:** `{repo_url}` (`{commit_str}`)",
        f"- **Reproduce:** `{payload.get('reproduce_cmd', 'uv run exocommons-bench run')}`",
        f"- **Environment:** Python `{env['python']}`, NumPy `{env['numpy']}`, `mpmath` precision `{env['mpmath_dps']}` decimal digits",
        f"- **Optional Adapters Detected:** {adapters_str}",
        (
            f"- **CI Gate Summary:** `{summary['reference_passed']}` reference gates passed, "
            f"`{summary['reference_failed']}` reference gates failed, "
            f"`{summary['pitfalls_confirmed']}` known pitfalls confirmed "
            f"(`{summary['total_checks']}` total checks)"
        ),
        "",
        "## Headline Findings",
        "",
        "| Chapter | Kind | Severity | Finding | Metric | Detail |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    for finding in summary["headline_findings"]:
        lines.append(
            f"| `{finding.get('chapter', 'general')}` | `{finding.get('gate_kind', 'pitfall')}` "
            f"| `{finding['severity']}` | {_esc_cell(finding['title'])} "
            f"| **{_esc_cell(finding['metric'])}** | {_esc_cell(finding['detail'])} |"
        )

    if transit is not None:
        lines.extend(
            [
                "",
                "## 1. Differential Transit Model Accuracy (vs. 50-Digit `mpmath` Oracle)",
                "",
                "Pass gate per regime: max absolute error `<= 1.0 ppm` and `0` NaN/Inf outputs.",
                "",
            ]
        )

        for regime in transit["regimes"]:
            lines.extend(
                [
                    f"### {regime['label']} (`{regime['id']}`)",
                    "",
                    f"Parameters: `p = {regime['p']}`, `u1 = {regime['u1']}`, `u2 = {regime['u2']}` ({regime['z_description']}).",
                    "",
                    "| Model | Dtype | Implementation | Max Error (ppm) | Median Error (ppm) | NaN Count | Runtime (us/eval) | Gate |",
                    "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
                ]
            )
            for m in regime["models"]:
                impl = m.get("implementation", {})
                impl_label = f"`{impl.get('kind', 'in_repo_reference')}` (`{impl.get('symbol', m['name'])}`)"
                gate = _gate_badge(bool(m["pass"]), str(m.get("gate_kind", "reference")))
                lines.append(
                    f"| `{m['name']}` | `{m['dtype']}` | {impl_label} | {_fmt_num(m['max_error_ppm'], 4)} "
                    f"| {_fmt_num(m['median_error_ppm'], 4)} | {m['nan_count']} "
                    f"| {_fmt_num(m['eval_us'], 3)} | {gate} |"
                )
            lines.append("")

        z_prof = transit["z_profile"]
        ma64_vals = [r["ma_f64_err_ppm"] for r in z_prof if r["ma_f64_err_ppm"] is not None]
        ma32_vals = [r["ma_f32_err_ppm"] for r in z_prof if r["ma_f32_err_ppm"] is not None]
        gl64_vals = [r["gl_f64_err_ppm"] for r in z_prof if r["gl_f64_err_ppm"] is not None]
        lines.extend(
            [
                f"Dense `z`-profile summary (`p = 0.1, u1 = 0.3, u2 = 0.2`, `{len(z_prof)}` separation samples in `[0, 1.15]`):",
                f"- `mandel_agol_f64` peak error: `{_fmt_num(max(ma64_vals) if ma64_vals else None, 4)} ppm`",
                f"- `mandel_agol_f32` peak error: `{_fmt_num(max(ma32_vals) if ma32_vals else None, 4)} ppm`",
                f"- `gauss_legendre_f64` peak error: `{_fmt_num(max(gl64_vals) if gl64_vals else None, 6)} ppm`",
            ]
        )

    if exposure is not None:
        lines.extend(
            [
                "",
                "## 2. Kipping (2010) Finite-Exposure Integration Benchmark",
                "",
                "Orbit: `P = 2.5 days`, `a/R* = 7.5`, `b = 0.85`, `p = 0.1`, `u1 = 0.3`, `u2 = 0.2`.",
                "",
                "| Cadence (s) | Supersample `N` | Max Error (ppm) | Ingress Distortion (ppm) | Impact Param `b` |",
                "| ---: | ---: | ---: | ---: | ---: |",
            ]
        )

        for row in exposure["rows"]:
            lines.append(
                f"| {row['cadence_sec']} | {row['supersample_n']} | {row['max_error_ppm']:.4f} "
                f"| {row['ingress_distortion_ppm']:.4f} | {row['impact_param']:.2f} |"
            )

    if ldc3 is not None:
        ks = ldc3["uniformity_ks_stats"]
        lines.extend(
            [
                "",
                "## 3. Kipping (2016) `LDC3` Reparametrization Audit",
                "",
                f"Law reference: {ldc3['law_citation']}.",
                "",
                "| Audit Metric | Value |",
                "| --- | ---: |",
                f"| Monte Carlo sample count | {ldc3['sample_count']} |",
                f"| Interior round-trip max error (`f64`) | {ldc3['roundtrip_f64_max_err']:.3e} |",
                f"| Interior round-trip max error (`f32`) | {ldc3['roundtrip_f32_max_err']:.3e} |",
                f"| Physical validity pass rate (200-pt `mu` grid) | {ldc3['physical_validity_pass_rate'] * 100:.2f}% |",
                f"| Unit-cube coverage of Kipping-valid volume | {ldc3['coverage_in_unit_cube_rate'] * 100:.2f}% |",
                f"| 2-sample KS statistic (`c2`, `c3`, `c4`) | `{ks['c2']:.4f}`, `{ks['c3']:.4f}`, `{ks['c4']:.4f}` |",
                "",
                "### Unit-Cube Corner Checks (`(alpha_h, alpha_r, alpha_t)`)",
                "",
                "| Corner | `c2` | `c3` | `c4` | Physically Valid | Note |",
                "| --- | ---: | ---: | ---: | --- | --- |",
            ]
        )

        for bc in ldc3["boundary_checks"]:
            valid_str = "yes" if bc["valid"] else "no"
            lines.append(
                f"| `{bc['corner']}` | {bc['c2']:.6f} | {bc['c3']:.6f} | {bc['c4']:.6f} "
                f"| {valid_str} | {bc['note']} |"
            )

    if vetting is not None:
        lines.extend(
            [
                "",
                "## 4. Vetting & Crowding Diagnostics",
                "",
                "### PDCSAP Crowding Double-Correction Bias (`true_depth_ppm = 1000.0`)",
                "",
                "| `CROWDSAP` | True Depth (ppm) | Double-Corrected Depth (ppm) | Implied `R_p` Inflation (%) |",
                "| ---: | ---: | ---: | ---: |",
            ]
        )

        for row in vetting["crowding_double_correction"]:
            lines.append(
                f"| {row['crowdsap']:.2f} | {row['true_depth_ppm']:.1f} "
                f"| {row['double_corrected_depth_ppm']:.1f} | +{row['radius_bias_pct']:.2f}% |"
            )

        lines.extend(
            [
                "",
                "### Pipeline Diagnostic Checks",
                "",
                "| Check ID | Name | Kind | Status | Summary |",
                "| --- | --- | --- | --- | --- |",
            ]
        )

        for chk in vetting["checks"]:
            lines.append(
                f"| `{chk['id']}` | {chk['name']} | `{chk.get('gate_kind', 'reference')}` "
                f"| `{chk['status']}` | {chk['summary']} |"
            )

    lines.append("")
    return "\n".join(lines)
