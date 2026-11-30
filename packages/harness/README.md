# exocommons-harness

Differential verification and CI benchmark suite for exoplanet transit modeling, finite-exposure integration, limb-darkening reparametrizations, and light-curve vetting checks.

## Components

- `oracle.py`: 50-digit `mpmath` occultation flux oracle for quadratic and Sing (2009) 3-parameter limb darkening.
- `transit_diff.py`: Differential accuracy and timing benchmarks comparing analytical Mandel-Agol (2002) in `float64` and `float32`, 64-node Gauss-Legendre `float64` quadrature, and optional installed adapters (`batman`, `jaxoplanet`).
- `exposure_bench.py`: Kipping (2010) finite-exposure binning benchmark across TESS and Kepler cadences (`20s` to `1800s`) and supersampling factors `N in [1, 3, 5, 7, 11, 21]`.
- `ldc3_verify.py`: Five-part audit of Kipping (2016, MNRAS 455, 1680) `LDC3` unit-cube reparametrization for the Sing (2009) 3-parameter law.
- `vetting_checks.py`: Quantitative PDCSAP crowding double-correction (`CROWDSAP`) bias, nearby eclipsing binary dilution checks, synthetic SPOC-like light-curve diagnostic (red noise, momentum dumps, normal NaN cadence gaps, injected 250 ppm transit), and TRILEGAL-unreachable fallback verification.
- `runner.py` and `report.py`: CLI `exocommons-bench` for running all suites (or one chapter via `--only transit|exposure|ldc3|vetting`), evaluating CI regression gates, and exporting v1.1.0 JSON and Markdown artifacts with verified source line numbers.

## Quickstart

```bash
cd packages/harness
uv venv
uv pip install -e ".[dev]"
.venv/bin/pytest
.venv/bin/exocommons-bench run \
  --out-json ../../shared-data/benchmarks.json \
  --out-md ../../shared-data/benchmark-report.md

# Or run a single chapter
.venv/bin/exocommons-bench run --only transit
```
