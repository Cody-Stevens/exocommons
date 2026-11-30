# exocommons-archive

Zero-proxy archive knowledge registry, client-side pacing toolkit, provenance receipt generator, and protocol-level data-integrity validator for exoplanet research workflows.

## Installation

Create a local environment with `uv`:

```bash
cd packages/archive-kit
uv venv
uv pip install -e ".[dev]"
```

For `astropy.io.fits` support in FITS verification (in addition to the built-in pure-Python FITS parser):

```bash
uv pip install -e ".[fits,dev]"
```

## CLI commands

- `exocommons archives [--id <archive_id>] [--json]`: List the seven vetted archive entries or inspect one archive's endpoints, rate limits, truncation traps, and semantic traps.
- `exocommons recipe [<recipe_id>] [--list] [--archive <id>] [--track beginner|intermediate|expert]`: Print a copy-pasteable recipe or list recipes filtered by archive or track.
- `exocommons pace <archive_id> [--json]`: Print the recommended local token-bucket pacing settings, backoff bounds, mirror failover list, and cloud-access options.
- `exocommons validate <file> --archive <id> [--expected-count N] [--expected-bytes B] [--table ps|pscomppars] [--format auto|votable|csv|tsv|fits] [--json]`: Check a downloaded VOTable, CSV/TSV, or FITS file for truncation, disguised HTML error payloads, semantic table traps, checksum presence, and time-system caveats.
- `exocommons receipt --archive <id> --endpoint <url> [--query <adql>] [--file <path>] [--expected-count N] [--actual-count N] [--out-json <path>] [--out-md <path>]`: Generate reproducible JSON and Markdown provenance receipts with separate AAS Journal Data Guidelines and NASA SMD Policy SPD-41a sections.
- `exocommons export --out-dir <path>`: Export `llms.txt` and `api/v1/*.json` (including `index.json`, `validator-spec.json`, and OpenAPI 3.1 `openapi.json`) for static hosting.

## Registry layout

All canonical knowledge files live in `registry/`:

- `registry/archives.json`: Seven flagship archives with sourced rate limits (`official_doc` vs `community_observed`), truncation traps, semantic traps, time systems, mirrors, and DOIs.
- `registry/recipes.json`: Vetted Python, ADQL, and curl recipes covering all seven archives and all three tracks (`beginner`, `intermediate`, `expert`).
- `registry/ecosystem.json`: Descriptive typed graph of 7 pipeline stages and 43 nodes (missions, archives, core libraries, analysis tools, labs, NASA ExEP science gaps, and citizen-science programs) with taglines, 3-track explainers, and benchmark references.
- `registry/glossary.json`: Track-adapted definitions (`beginner`, `intermediate`, `expert`) for core exoplanet photometry, transit math, and archive verification terms.
- `registry/tracks.json`: Structured guides and step-by-step checklists for `beginner`, `intermediate`, and `expert`.
- `registry/programs.json`: Active citizen-science and open-astronomy programs plus an open template for labs to register verified engineering needs.

## Tests

```bash
uv run pytest
```
