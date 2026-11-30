# ExoCommons

Open-source differential verification benchmarks, a vetted exoplanet archive knowledge registry, and a protocol-level data-integrity validator for exoplanet research.

- **Interactive Web Hub & Ecosystem Atlas:** https://exocommons.pages.dev
- **Machine-Readable Agent Entrypoint:** `shared-data/llms.txt` (also published at `https://exocommons.pages.dev/llms.txt`)

## Packages

1. **`packages/harness` (`exocommons-bench`):** Grades transit forward models, Kipping (2010) finite-exposure integrators, and Kipping (2016) `LDC3` reparametrizations of the Sing (2009) 3-parameter limb-darkening law against a 50-digit `mpmath` occultation oracle in ppm error.
2. **`packages/archive-kit` (`exocommons`):** Canonical vetted metadata for 7 flagship exoplanet archives (MAST/TESScut, NASA Exoplanet Archive TAP, ExoFOP-TESS, ESA Gaia TAP, CDS SIMBAD, CDS VizieR, Padova TRILEGAL), client-side pacing helpers, AAS and NASA SPD-41a provenance receipt generators, and a protocol-level VOTable/CSV/FITS integrity validator.
3. **`shared-data/`:** Machine-generated benchmark JSON, Markdown discrepancy reports, static `/api/v1/*.json` endpoints, OpenAPI 3.1 schema, and `llms.txt`.

## Headline Measured Results (`packages/harness`)

All values are generated directly by `exocommons-bench run` against the 50-digit `mpmath` oracle (full tables in [shared-data/benchmark-report.md](shared-data/benchmark-report.md)):

- **Default `float32` precision hazard:** Naive `float32` Mandel-Agol fails 7/8 pathological regimes, peaking at **100,961.6 ppm** error near `z = p` and producing **48.96 ppm** error on a **1.15 ppm** (`p = 0.001`) terrestrial transit.
- **Canonical `float64` Mandel-Agol singularity cancellation:** Direct `(q/a) * Pi` evaluation spikes to **12.43 ppm** within `1e-12` of `z = p` (**2.98 ppm** at `p = 0.5`), whereas cosine-substituted 64-node Gauss-Legendre (`float64`) holds `<= 5e-6 ppm` across all 8 regimes with zero NaNs.
- **Kipping (2010) exposure binning:** Un-supersampled `1800s` cadence distorts a high-impact (`b = 0.85`, `P = 2.5 d`, `a/R* = 7.5`) transit by **1024.16 ppm**, dropping monotonically to **1.24 ppm** at `N = 21`.
- **Kipping (2016) `LDC3` audit (`N = 10,000`):** Interior `f64` round-trip error `6.61e-14`, **98.18%** physical validity on a 200-point `mu` grid, **93.97%** volume coverage, and all four `alpha_h = 1` corners confirmed to cross `I(0) = 0` (`I(0) = -0.00486`).
- **PDCSAP crowding double-correction:** Dividing already crowding-corrected SPOC PDCSAP depths by `CROWDSAP` inflates planet radii by **+8.47%** at `CROWDSAP = 0.85` and **+41.42%** at `CROWDSAP = 0.50`.

## Quickstart

```bash
# Run differential verification harness
cd packages/harness
uv sync --frozen
uv run pytest -v
uv run exocommons-bench run \
  --out-json ../../shared-data/benchmarks.json \
  --out-md ../../shared-data/benchmark-report.md

# Run archive integrity validator & export static API
cd ../archive-kit
uv sync --frozen
uv run pytest -v
uv run exocommons export --out-dir ../../shared-data
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for verification requirements and scientific reviewer onboarding.
