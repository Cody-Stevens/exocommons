# Contributing to ExoCommons

ExoCommons welcomes contributions from astronomers, research software engineers, and volunteer developers. Because scientific tooling requires reproducible numerical behavior, every pull request must pass automated verification before merge.

## Contribution standards

1. **Numerical verification (`packages/harness`):** Any new transit adapter, exposure integrator, or limb-darkening routine must be graded in ppm error against the 50-digit `mpmath` oracle across the standard pathological contact-point regimes, with `pytest` tests and regenerated benchmark outputs.
2. **Sourced archive metadata (`packages/archive-kit`):** Every rate limit, truncation trap, or semantic warning added to `registry/archives.json` must include a `source_url`, `last_verified` date, and `verification_status` (`official_doc` or `community_observed`). Never add unsourced limits.
3. **Zero-proxy architecture:** Do not add hosted data proxies for NASA, STScI, ESA, or CDS archives. Keep all downloads client-side against official endpoints or public cloud mirrors so provenance DOIs and per-user rate-limit isolation stay intact.
4. **Local verification before opening a PR:**
   ```bash
   (cd packages/harness && uv sync --frozen && uv run pytest -v)
   (cd packages/archive-kit && uv sync --frozen && uv run pytest -v)
   ```

## Scientific reviewers and maintainers

Domain experts and lab maintainers who would like review ownership over specific packages, archive registries, or benchmark suites can open an issue or PR to be added to `.github/CODEOWNERS`.
