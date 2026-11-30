# ExoCommons: Final Architecture & Data Contracts (Post-Review v2)

**Project:** ExoCommons: Exoplanet Verification Harness, Interactive Ecosystem Atlas & Agent Archive Kit  
**Design Standard:** High-craft scientific observatory aesthetic aligned with `cody-design` (no uppercase eyebrows, restrained high-contrast palette, tabular numbers, concentric radii, WCAG AA contrast, reduced-motion support).  
**Scientific Standard:** Zero fabricated numbers, zero unverified rate limits, zero hosted data proxying, explicit ppm error bounds against an arbitrary-precision `mpmath` oracle, and strict separation of AAS journal data-citation guidelines from NASA SMD policy SPD-41a.

---

## Monorepo Layout & Worker File Ownership

```text
.
├── ARCHITECTURE.md                  # Canonical architecture & JSON schemas (read-only for workers)
├── README.md                        # Root documentation & quickstart (parent integrates)
├── .github/workflows/               # CI + scheduled ecosystem/VOSI refresh (parent integrates)
├── shared-data/                     # Machine-generated outputs consumed by apps/hub
│   ├── benchmarks.json              # Written by Worker 1 (packages/harness)
│   ├── benchmark-report.md          # Written by Worker 1 (packages/harness)
│   ├── llms.txt                     # Written by Worker 2 (packages/archive-kit)
│   └── api/v1/                      # Written by Worker 2 (packages/archive-kit)
│       ├── index.json
│       ├── archives.json
│       ├── recipes.json
│       ├── ecosystem.json
│       ├── tracks.json
│       ├── programs.json
│       ├── validator-spec.json
│       └── openapi.json
├── packages/
│   ├── harness/                     # OWNED BY WORKER 1 (Gemini 4 Neon xhigh)
│   └── archive-kit/                 # OWNED BY WORKER 2 (Gemini 4 Neon xhigh)
└── apps/
    └── hub/                         # OWNED BY WORKER 3 (Claude Opus 5.5 high)
```

---

## Track 1: Differential Verification & CI Benchmark Suite (`packages/harness`)

Python 3.11+ package (`uv`-compatible `pyproject.toml`, `exocommons-harness`, CLI `exocommons-bench`) producing real numerical results:

1. **Arbitrary-Precision Transit Oracle (`oracle.py`):**
   - Uses `mpmath` (50+ decimal digits of precision) to compute exact occulted-disk flux deficits for both **quadratic** (`I(mu) = 1 - u1(1-mu) - u2(1-mu)^2`) and **Sing (2009) 3-parameter** (`I(mu) = 1 - c2(1-mu) - c3(1-mu^(3/2)) - c4(1-mu^2)`) limb darkening via high-precision 1D radial integration of the exact circle-circle overlap arc angle `2 * arccos((r^2 + z^2 - p^2)/(2*r*z))`.
   - Every forward model is graded in **ppm error** against this oracle (never claiming "exact").
2. **Forward-Model Pathological Grid (`transit_diff.py`):**
   - Evaluates standard analytical Mandel-Agol (`f64`), naive `f32` (reproducing JAX's default `float32` trap), numerical Gauss-Legendre quadrature (`f64`), and optional installed adapters (`batman`, `jaxoplanet`) on a dense stress grid concentrating on:
     - `z = 0` (center), `z = p` (inner tangency / elliptic-integral singularity), `z = 1 - p` (2nd/3rd contact), `z = 1 + p` (1st/4th contact), `p = 0.5`, `p = 0.001` (small terrestrial), `p = 1.15` (companion > star / grazing EB), and grazing geometry `b = 0.95`.
   - Reports max ppm error, median ppm error, NaN/Inf failure count, and runtime microseconds per evaluation.
3. **Kipping (2010) Exposure-Time Integration Benchmark (`exposure_bench.py`):**
   - Quantifies binning distortion across TESS/Kepler cadences (`20s`, `120s`, `200s`, `600s`, `1800s`) for short-period & grazing planets as a function of supersampling factor `N in [1, 3, 5, 7, 11, 21]` against the `mpmath` time-integrated oracle.
4. **Kipping (2016) `LDC3` Reparametrization Audit (`ldc3_verify.py`):**
   - Clearly labeled as Kipping (2016)'s unit-cube reparametrization (`alpha_h, alpha_t, alpha_r in [0,1]^3`) of the **Sing (2009) three-parameter limb-darkening law**.
   - Runs all 5 substantive audits:
     1. Forward + inverse round-trip error (`f64` and `f32`, max abs error & edge stability).
     2. Dense `mu` grid physical validity (`I(mu) >= 0` and `dI/dmu >= 0` across sampled `[0,1]^3`).
     3. Coverage audit: rejection-sample valid `(c2, c3, c4)` triples, apply inverse mapping, measure fraction landing inside `[0,1]^3` and document any boundary/cone misses.
     4. Uniformity audit: compare `LDC3` marginal distributions (`c2, c3, c4`) against direct rejection sampling (KS statistic & Jacobian uniformity check).
     5. Corner/edge boundary audit at `alpha in {0, 1}`.
5. **Vetting & Crowding Diagnostics (`vetting_checks.py`):**
   - Deterministic synthetic + realistic red-noise/momentum-dump SPOC-like light-curve diagnostic testing:
     - PDCSAP crowding double-correction (`CROWDSAP`) bias in transit depth & implied planet radius (`R_p` inflation error in percent).
     - Blended nearby eclipsing binary dilution & aperture contamination sensitivity.
     - Fallback behavior check when external TRILEGAL catalog is unreachable.

### Output Schema: `shared-data/benchmarks.json`
```json
{
  "schema_version": "1.0.0",
  "generated_at": "ISO-8601 UTC",
  "environment": {
    "python": "3.x.x",
    "numpy": "x.y.z",
    "mpmath_dps": 50,
    "optional_adapters": ["batman", "jaxoplanet"]
  },
  "summary": {
    "total_checks": 0,
    "passed_gates": 0,
    "failed_gates": 0,
    "headline_findings": [
      {"id": "string", "title": "string", "metric": "string", "detail": "string", "severity": "info|warn|critical"}
    ]
  },
  "transit_accuracy": {
    "regimes": [
      {
        "id": "string",
        "label": "string",
        "p": 0.1,
        "z_description": "string",
        "u1": 0.3,
        "u2": 0.2,
        "models": [
          {"name": "string", "dtype": "f64|f32", "max_error_ppm": 0.0, "median_error_ppm": 0.0, "nan_count": 0, "eval_us": 0.0, "pass": true}
        ]
      }
    ],
    "z_profile": [
      {"z": 0.0, "oracle_flux": 0.99, "ma_f64_err_ppm": 0.0, "ma_f32_err_ppm": 0.0, "gl_f64_err_ppm": 0.0}
    ]
  },
  "exposure_integration": {
    "cadences_sec": [20, 120, 200, 600, 1800],
    "rows": [
      {"cadence_sec": 1800, "supersample_n": 1, "max_error_ppm": 0.0, "ingress_distortion_ppm": 0.0, "impact_param": 0.85}
    ]
  },
  "ldc3_audit": {
    "law_citation": "Sing (2009) 3-parameter law; Kipping (2016, MNRAS 455, 1680) unit-cube reparametrization",
    "sample_count": 10000,
    "roundtrip_f64_max_err": 0.0,
    "roundtrip_f32_max_err": 0.0,
    "physical_validity_pass_rate": 1.0,
    "coverage_in_unit_cube_rate": 0.0,
    "uniformity_ks_stats": {"c2": 0.0, "c3": 0.0, "c4": 0.0},
    "boundary_checks": [{"corner": "string", "c2": 0.0, "c3": 0.0, "c4": 0.0, "valid": true, "note": "string"}]
  },
  "vetting_diagnostics": {
    "crowding_double_correction": [
      {"crowdsap": 0.85, "true_depth_ppm": 1000.0, "double_corrected_depth_ppm": 1176.5, "radius_bias_pct": 8.47}
    ],
    "checks": [
      {"id": "string", "name": "string", "status": "pass|warn|fail", "summary": "string"}
    ]
  }
}
```

---

## Track 2: Archive Knowledge Registry, Agent Backend & Data-Integrity Validator (`packages/archive-kit`)

Python 3.11+ package (`exocommons-archive`, CLI `exocommons`) serving both humans and autonomous coding agents WITHOUT proxying NASA/ESA/CDS archive traffic:

1. **Canonical Vetted Registry (`registry/`):**
   - `archives.json`: MAST / `TESScut`, NASA Exoplanet Archive (TAP), ExoFOP-TESS, ESA Gaia Archive (TAP), CDS SIMBAD, CDS VizieR, Padova TRILEGAL. Every limit and quirk includes `source_url`, `last_verified`, and `verification_status` (`official_doc` vs `community_observed`).
   - `recipes.json`: Copy-pasteable, vetted Python/ADQL/curl snippets for each archive, explicitly tagged with `track` (`beginner`, `intermediate`, `expert`), including key-range pagination (`ORDER BY`), `COUNT(*)` verification, `default_flag = 1` on `ps`, `pscomppars` non-self-consistency warning, `Vizier.ROW_LIMIT = -1`, `Tesscut.enable_cloud_dataset(provider='AWS')`, and `QUALITY` bitmask filtering (treating `NaN` flux as normal in SPOC curves).
   - `ecosystem.json`: Descriptive typed nodes (`mission`, `archive`, `core_library`, `analysis_tool`, `lab`, `science_gap`, `citizen_science`) and typed edges (`produces_data`, `queries`, `depends_on`, `addresses_gap`, `feeds_followup`, `benchmarks`). Neutral, factual maintenance signals (`active`, `archival`, `official_gap`) with ZERO subjective shaming grades on external labs.
   - `tracks.json`: Structured guides and checklists for **Beginner**, **Intermediate**, and **Domain Expert**.
   - `programs.json`: Real, active citizen-science & open-astronomy programs (`ExoClock`, `Exoplanet Watch / EXOTIC`, `TFOP SG1`, `Planet Hunters TESS`, `Planet Patrol`, `OpenAstronomy`) plus an open **Lab Need Submission Template** (clearly marked as open for labs to register needs, zero fabricated endorsements).
2. **Protocol-Level Data-Integrity Validator (`validator.py`):**
   - **VOTable / TAP truncation detection:** Parses XML `<INFO name="QUERY_STATUS" value="OVERFLOW"/>` (and `ERROR`), checks against optional user-supplied `expected_count` from `COUNT(*)`, and detects HTML error pages (`<!DOCTYPE html>`, HTTP 502/503/504 wrappers) masquerading as CSV/VOTable.
   - **FITS verification:** Uses `astropy.io.fits` (or lightweight pure-Python FITS header parser fallback if astropy is absent) to verify `CHECKSUM`/`DATASUM` presence & validity, expected HDU extensions (`LIGHTCURVE`, `APERTURE`), byte size against expected size, time-system headers (`TIMESYS`, `TIMEREF`, `BJDREFI`, `BJDREFF`, `TIMEUNIT`, BTJD/BKJD offset & 69.184 s UTC-to-TDB awareness), and SPOC `QUALITY` bitmask summary (never misclassifying normal SPOC `NaN` rows as corruption).
   - **Semantic table checks:** Flags NASA Exoplanet Archive `ps` downloads missing `default_flag = 1` deduplication (duplicate `pl_name` rows) and warns when `pscomppars` is used for self-consistent physical modeling.
3. **Client-Side Pacing & Provenance Receipts (`pacing.py`, `provenance.py`):**
   - Per-archive local token-bucket pacer with exponential backoff, jitter, mirror failover, and AWS S3 toggle.
   - Generates structured JSON + Markdown provenance receipts containing exact endpoint URL, ADQL query, expected vs. actual row count, SHA-256 checksum, UTC access timestamp, library versions, archive DOIs, and separate citation guidance for **AAS Journals** vs. **NASA SPD-41a**.
4. **Static Agent Backend Exporter (`exporter.py` + `cli.py`):**
   - Exports `shared-data/llms.txt` and `shared-data/api/v1/*.json` (including `openapi.json` and `validator-spec.json`) so ANY coding agent can fetch complete, machine-readable archive docs, pacing rules, recipes, and validation rules directly from GitHub Pages with zero hosted server: plus a local `exocommons` CLI (`docs`, `recipe`, `pace-config`, `validate`, `receipt`, `export`).

### Output Schemas: `shared-data/api/v1/`
- `archives.json`: `{ "schema_version": "1.0.0", "last_updated": "...", "archives": [ { "id", "name", "operator", "protocol", "base_url", "vosi_availability_url", "status", "rate_limits": [ { "rule", "value", "verification_status", "source_url", "last_verified" } ], "truncation_traps": [ { "id", "title", "detection", "fix", "source_url" } ], "semantic_traps": [ { "id", "title", "detail", "fix", "source_url" } ], "time_system", "doi_citation", "mirror_urls": [] } ] }`
- `recipes.json`: `{ "schema_version": "1.0.0", "recipes": [ { "id", "title", "archive_id", "track": "beginner|intermediate|expert", "language", "summary", "code", "pacing_notes", "validation_command", "citations": [] } ] }`
- `ecosystem.json`: `{ "schema_version": "1.0.0", "nodes": [ { "id", "label", "kind": "mission|archive|core_library|analysis_tool|lab|science_gap|citizen_science", "stage": "observation|archiving|search|vetting|modeling|atmospheres|coordination", "url", "repo", "summary", "tracks": ["beginner"|"intermediate"|"expert"], "status": "active|archival|official_gap", "tags": [] } ], "edges": [ { "source", "target", "relation": "produces_data|queries|depends_on|addresses_gap|feeds_followup|benchmarks", "label" } ] }`
- `tracks.json`: `{ "schema_version": "1.0.0", "tracks": [ { "id": "beginner|intermediate|expert", "title", "audience", "summary", "goals": [], "recommended_nodes": [], "recommended_recipes": [], "checklist": [ { "step", "action", "resource_ref" } ] } ] }`
- `programs.json`: `{ "schema_version": "1.0.0", "programs": [ { "id", "name", "organizer", "participation_type", "equipment_needed", "credit_model", "url", "summary", "track" } ], "lab_need_template": { "title", "required_fields": [], "acceptance_criteria": [] } }`

---

## Track 3: Interactive Exoplanet Hub Frontend (`apps/hub`)

Vite + React 19 + TypeScript static app (deploys cleanly to GitHub Pages, `base: "./"`):

- **Design Direction (per `cody-design`):** Deep graphite/observatory control-room clarity inspired by `relay` (`#0B0E14` / `#121620` opaque surfaces, crisp hairline borders, cool ice-blue primary action `#60A5FA` / `#93C5FD`, semantic categorical colors for graph node types without neon rainbows, tabular numerals `font-variant-numeric: tabular-nums`, concentric radii, WCAG AA contrast, zero uppercase eyebrow tags above headlines, `prefers-reduced-motion` support, responsive at `390x844` mobile and desktop).
- **Core Views / Sections (all cleanly navigable, cohesive single-page/tabbed workspace):**
  1. **Hero + 3-Track Selector (`Beginner` / `Intermediate` / `Domain Expert`):** Immediate clarity on what ExoCommons is, lets any visitor pick their track once and dynamically adapts highlighted graph nodes, archive recipes, onboarding checklist, and technical density across the entire app.
  2. **Interactive Ecosystem & Workflow Graph:** Interactive pan/zoom/searchable/filterable SVG/Canvas graph of missions, archives, core libraries, analysis tools, labs (including Cool Worlds Lab), NASA ExEP gaps, and citizen-science programs. Clicking any node opens a clean detail drawer showing its connections, live status metadata, related recipes, and official links. Color-coded descriptively by node kind with an optional "NASA ExEP Science Gaps" highlight overlay.
  3. **Differential Benchmark Explorer:** Renders real data from `/api/v1/benchmarks.json` (with graceful local fallback): interactive SVG charts of `z`-profile ppm error against the `mpmath` oracle (`f64` vs `f32`), pathological contact-point comparison table, Kipping (2010) exposure-time supersampling heatmap/chart across `20s-1800s`, Kipping (2016) `LDC3` 5-part audit results, and PDCSAP crowding double-correction table.
  4. **Archive Playbook & Agent Backend Console:** Vetted API cards for all 7 archives with sourced rate limits, truncation traps, semantic traps (`ps` `default_flag = 1`, `pscomppars`), copyable code snippets filtered by active track, PLUS an **Agent Backend & Validator tab** displaying `/llms.txt`, live clickable `/api/v1/*.json` endpoints, exact CLI validation commands (`exocommons validate`), and an interactive in-browser sample validator/receipt inspector.
  5. **Citizen Science & Lab Participation:** Routes novices/amateurs to real programs (`ExoClock`, `Exoplanet Watch`, `TFOP SG1`, `Planet Hunters TESS`, `Planet Patrol`, `OpenAstronomy`) and presents the strict, transparent **Register a Verified Lab Need** template for maintainers.
