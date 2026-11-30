"""Static API (api/v1/*.json) and agent-optimized llms.txt exporter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import __version__
from .registry import (
    load_archives,
    load_ecosystem,
    load_glossary,
    load_programs,
    load_recipes,
    load_tracks,
)
from .validator import get_validator_spec


def build_index_document() -> dict[str, Any]:
    """Build api/v1/index.json manifest describing all static endpoints and counts."""
    archives = load_archives()
    recipes = load_recipes()
    ecosystem = load_ecosystem()
    tracks = load_tracks()
    programs = load_programs()
    glossary = load_glossary()

    return {
        "schema_version": "1.0.0",
        "package_version": __version__,
        "last_updated": archives.get("last_updated", "2026-11-30"),
        "mode": "static-zero-proxy",
        "llms_txt": "./llms.txt",
        "endpoints": {
            "index": "./api/v1/index.json",
            "archives": "./api/v1/archives.json",
            "recipes": "./api/v1/recipes.json",
            "ecosystem": "./api/v1/ecosystem.json",
            "tracks": "./api/v1/tracks.json",
            "programs": "./api/v1/programs.json",
            "glossary": "./api/v1/glossary.json",
            "validator_spec": "./api/v1/validator-spec.json",
            "openapi": "./api/v1/openapi.json",
            "benchmarks": "./benchmarks.json",
        },
        "counts": {
            "archives": len(archives["archives"]),
            "recipes": len(recipes["recipes"]),
            "ecosystem_stages": len(ecosystem.get("stages", [])),
            "ecosystem_nodes": len(ecosystem["nodes"]),
            "ecosystem_edges": len(ecosystem["edges"]),
            "tracks": len(tracks["tracks"]),
            "programs": len(programs["programs"]),
            "glossary_terms": len(glossary["terms"]),
        },
        "cli": {
            "package": "exocommons-archive",
            "command": "exocommons",
            "subcommands": [
                "archives",
                "recipe",
                "pace",
                "docs",
                "validate",
                "receipt",
                "export",
            ],
        },
    }


def build_openapi_document() -> dict[str, Any]:
    """Build an OpenAPI 3.1.0 document for the static JSON knowledge API."""
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "ExoCommons Static Archive Knowledge & Validator API",
            "version": __version__,
            "summary": "Zero-proxy static JSON API for vetted astronomical archive rules, recipes, ecosystem graph, tracks, citizen-science programs, and validator specifications.",
            "description": (
                "Static JSON files exported by `exocommons-archive` for direct consumption by "
                "humans, web frontends, and autonomous coding tools without proxying NASA, ESA, "
                "STScI, or CDS archive traffic."
            ),
            "license": {"name": "MIT"},
        },
        "servers": [
            {
                "url": "./",
                "description": "Relative static deployment root (GitHub Pages or local static host)",
            }
        ],
        "paths": {
            "/llms.txt": {
                "get": {
                    "operationId": "getLlmsTxt",
                    "summary": "Compact agent-readable briefing of endpoints, pacing, traps, and CLI commands",
                    "responses": {
                        "200": {
                            "description": "Plain-text markdown guide",
                            "content": {"text/plain": {"schema": {"type": "string"}}},
                        }
                    },
                }
            },
            "/api/v1/index.json": {
                "get": {
                    "operationId": "getIndex",
                    "summary": "API discovery manifest and dataset counts",
                    "responses": {
                        "200": {
                            "description": "Static API index",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/IndexDocument"}
                                }
                            },
                        }
                    },
                }
            },
            "/api/v1/archives.json": {
                "get": {
                    "operationId": "getArchives",
                    "summary": "Seven vetted astronomical archives with sourced rate limits, truncation traps, and semantic traps",
                    "responses": {
                        "200": {
                            "description": "Archive registry",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/ArchivesDocument"}
                                }
                            },
                        }
                    },
                }
            },
            "/api/v1/recipes.json": {
                "get": {
                    "operationId": "getRecipes",
                    "summary": "Copy-pasteable Python, ADQL, and curl recipes tagged by archive and track",
                    "responses": {
                        "200": {
                            "description": "Recipe collection",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/RecipesDocument"}
                                }
                            },
                        }
                    },
                }
            },
            "/api/v1/ecosystem.json": {
                "get": {
                    "operationId": "getEcosystem",
                    "summary": "Typed exoplanet ecosystem graph of missions, archives, libraries, tools, labs, ExEP gaps, and citizen-science programs",
                    "responses": {
                        "200": {
                            "description": "Ecosystem graph",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/EcosystemDocument"}
                                }
                            },
                        }
                    },
                }
            },
            "/api/v1/tracks.json": {
                "get": {
                    "operationId": "getTracks",
                    "summary": "Structured onboarding tracks and checklists for beginner, intermediate, and expert users",
                    "responses": {
                        "200": {
                            "description": "Track definitions",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/TracksDocument"}
                                }
                            },
                        }
                    },
                }
            },
            "/api/v1/programs.json": {
                "get": {
                    "operationId": "getPrograms",
                    "summary": "Active citizen-science and open-astronomy programs plus lab need submission template",
                    "responses": {
                        "200": {
                            "description": "Programs directory",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/ProgramsDocument"}
                                }
                            },
                        }
                    },
                }
            },
            "/api/v1/glossary.json": {
                "get": {
                    "operationId": "getGlossary",
                    "summary": "Track-adapted glossary of exoplanet photometry, transit math, and archive verification terms",
                    "responses": {
                        "200": {
                            "description": "Glossary terminology document",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/GlossaryDocument"}
                                }
                            },
                        }
                    },
                }
            },
            "/api/v1/validator-spec.json": {
                "get": {
                    "operationId": "getValidatorSpec",
                    "summary": "Machine-readable specification of exocommons protocol-level validation checks and constants",
                    "responses": {
                        "200": {
                            "description": "Validator specification",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/ValidatorSpecDocument"}
                                }
                            },
                        }
                    },
                }
            },
        },
        "components": {
            "schemas": {
                "IndexDocument": {
                    "type": "object",
                    "required": ["schema_version", "package_version", "endpoints", "counts"],
                    "properties": {
                        "schema_version": {"type": "string"},
                        "package_version": {"type": "string"},
                        "last_updated": {"type": "string"},
                        "mode": {"type": "string"},
                        "llms_txt": {"type": "string"},
                        "endpoints": {"type": "object", "additionalProperties": {"type": "string"}},
                        "counts": {"type": "object", "additionalProperties": {"type": "integer"}},
                    },
                },
                "RateLimitEntry": {
                    "type": "object",
                    "required": ["rule", "value", "verification_status", "source_url", "last_verified"],
                    "properties": {
                        "rule": {"type": "string"},
                        "value": {"type": "string"},
                        "verification_status": {"type": "string", "enum": ["official_doc", "community_observed"]},
                        "source_url": {"type": "string", "format": "uri"},
                        "last_verified": {"type": "string"},
                    },
                },
                "ArchiveEntry": {
                    "type": "object",
                    "required": [
                        "id",
                        "name",
                        "operator",
                        "protocol",
                        "base_url",
                        "status",
                        "rate_limits",
                        "truncation_traps",
                        "semantic_traps",
                        "time_system",
                        "doi_citation",
                        "mirror_urls",
                    ],
                    "properties": {
                        "id": {"type": "string"},
                        "name": {"type": "string"},
                        "operator": {"type": "string"},
                        "protocol": {"type": "string"},
                        "base_url": {"type": "string"},
                        "vosi_availability_url": {"type": ["string", "null"]},
                        "status": {"type": "string"},
                        "rate_limits": {
                            "type": "array",
                            "items": {"$ref": "#/components/schemas/RateLimitEntry"},
                        },
                        "truncation_traps": {"type": "array", "items": {"type": "object"}},
                        "semantic_traps": {"type": "array", "items": {"type": "object"}},
                        "time_system": {"type": "string"},
                        "doi_citation": {"type": "string"},
                        "mirror_urls": {"type": "array", "items": {"type": "string"}},
                    },
                },
                "ArchivesDocument": {
                    "type": "object",
                    "required": ["schema_version", "last_updated", "archives"],
                    "properties": {
                        "schema_version": {"type": "string"},
                        "last_updated": {"type": "string"},
                        "archives": {
                            "type": "array",
                            "items": {"$ref": "#/components/schemas/ArchiveEntry"},
                        },
                    },
                },
                "RecipesDocument": {
                    "type": "object",
                    "required": ["schema_version", "recipes"],
                    "properties": {
                        "schema_version": {"type": "string"},
                        "recipes": {"type": "array", "items": {"type": "object"}},
                    },
                },
                "EcosystemDocument": {
                    "type": "object",
                    "required": ["schema_version", "stages", "nodes", "edges"],
                    "properties": {
                        "schema_version": {"type": "string"},
                        "stages": {"type": "array", "items": {"type": "object"}},
                        "nodes": {"type": "array", "items": {"type": "object"}},
                        "edges": {"type": "array", "items": {"type": "object"}},
                    },
                },
                "GlossaryTerm": {
                    "type": "object",
                    "required": ["id", "term", "aliases", "beginner", "intermediate", "expert"],
                    "properties": {
                        "id": {"type": "string"},
                        "term": {"type": "string"},
                        "aliases": {"type": "array", "items": {"type": "string"}},
                        "beginner": {"type": "string"},
                        "intermediate": {"type": "string"},
                        "expert": {"type": "string"},
                    },
                },
                "GlossaryDocument": {
                    "type": "object",
                    "required": ["schema_version", "terms"],
                    "properties": {
                        "schema_version": {"type": "string"},
                        "terms": {
                            "type": "array",
                            "items": {"$ref": "#/components/schemas/GlossaryTerm"},
                        },
                    },
                },
                "TracksDocument": {
                    "type": "object",
                    "required": ["schema_version", "tracks"],
                    "properties": {
                        "schema_version": {"type": "string"},
                        "tracks": {"type": "array", "items": {"type": "object"}},
                    },
                },
                "ProgramsDocument": {
                    "type": "object",
                    "required": ["schema_version", "programs", "lab_need_template"],
                    "properties": {
                        "schema_version": {"type": "string"},
                        "programs": {"type": "array", "items": {"type": "object"}},
                        "lab_need_template": {"type": "object"},
                    },
                },
                "ValidatorSpecDocument": {
                    "type": "object",
                    "required": ["schema_version", "supported_formats", "checks"],
                    "properties": {
                        "schema_version": {"type": "string"},
                        "supported_formats": {"type": "array", "items": {"type": "string"}},
                        "checks": {"type": "array", "items": {"type": "object"}},
                    },
                },
            }
        },
    }


def render_llms_txt() -> str:
    """Render a crisp, high-signal llms.txt briefing for autonomous coding tools."""
    archives_doc = load_archives()
    recipes_doc = load_recipes()
    archives = archives_doc["archives"]

    lines: list[str] = [
        "# ExoCommons Archive Knowledge Registry & Data-Integrity Validator",
        "",
        "> Zero-proxy static knowledge base and local Python CLI (`exocommons`) for querying NASA, STScI, ESA, CDS, and INAF exoplanet archives safely and validating downloaded VOTable, CSV/TSV, and FITS outputs.",
        "",
        "## Static JSON API Endpoints (no auth, zero proxying)",
        "",
        "- `./api/v1/index.json`: Discovery manifest and dataset counts",
        "- `./api/v1/archives.json`: Vetted endpoints, sourced rate limits (`official_doc` vs `community_observed`), truncation traps, semantic traps, mirrors, and DOIs for all 7 archives",
        "- `./api/v1/recipes.json`: Copy-pasteable Python, ADQL, and curl recipes tagged by archive and track (`beginner`, `intermediate`, `expert`)",
        "- `./api/v1/ecosystem.json`: Descriptive typed graph of missions, archives, core libraries, analysis tools, labs, NASA ExEP science gaps, and citizen-science programs",
        "- `./api/v1/tracks.json`: Step-by-step checklists for beginner, intermediate, and expert tracks",
        "- `./api/v1/programs.json`: Active citizen-science programs and verified lab need submission template",
        "- `./api/v1/glossary.json`: Track-adapted definitions (beginner, intermediate, expert) for core transit math, photometry, and archive verification terms",
        "- `./api/v1/validator-spec.json`: Validator check IDs, TESS SPOC QUALITY bitmask table, and time-system constants",
        "- `./api/v1/openapi.json`: OpenAPI 3.1.0 schema for this static API",
        "",
        "## Core Safety Rules Before Querying Any Archive",
        "",
        "1. Never proxy or loop per-object queries against SIMBAD, ExoFOP, or Padova TRILEGAL. Batch IDs, download bulk tables once, or use AWS S3 for TESS FFIs.",
        "2. Always run a `SELECT COUNT(*)` preflight before large TAP downloads and paginate deterministically with `ORDER BY <key>` key ranges rather than `OFFSET`.",
        "3. On NASA Exoplanet Archive `ps`, always filter `WHERE default_flag = 1` to avoid duplicate rows per planet. Do not use `pscomppars` for physically self-consistent interior or density fits.",
        "4. On `astroquery.vizier` and `astroquery.gaia`, explicitly set `ROW_LIMIT = -1` to disable the silent 50-row default cap.",
        "5. On MAST/TESScut bulk FFI jobs, call `Tesscut.enable_cloud_dataset(provider='AWS')` and `Observations.enable_cloud_dataset(provider='AWS')`.",
        "6. In TESS SPOC light curves, `NaN` flux cadences are normal spacecraft/telemetry gaps (filter via `QUALITY` bitmask; never treat them as file corruption), and `PDCSAP_FLUX` already includes `CROWDSAP` crowding correction.",
        "7. Always harmonize time systems to `BJD_TDB`: TESS `BTJD = BJD_TDB - 2457000.0`, Kepler/K2 `BKJD = BJD_TDB - 2454833.0`, and `TDB - UTC = 69.184 s` (since 2017-01-01).",
        "8. Keep publication citations under AAS Journal Data Guidelines separate from NASA SMD Policy SPD-41a open-data archiving obligations.",
        "",
        "## Archive Quick Reference (last verified 2026-11-30)",
        "",
    ]

    for arch in archives:
        pacing = arch.get("pacing_defaults", {})
        vosi = arch.get("vosi_availability_url") or "none (non-IVOA endpoint)"
        mirrors = ", ".join(arch.get("mirror_urls", [])) or "none"
        lines.extend([
            f"### {arch['id']} ({arch['name']})",
            f"- Operator: {arch['operator']}",
            f"- Base URL: `{arch['base_url']}`",
            f"- VOSI Availability: `{vosi}`",
            f"- Mirrors / Cloud: `{mirrors}`",
            f"- Local Pacing Default: `{pacing.get('requests_per_second', 1.0)} req/s`, burst `{pacing.get('burst', 2)}`, max concurrency `{pacing.get('max_concurrency', 1)}`",
            f"- Time System: {arch['time_system']}",
            f"- DOI / Citation: {arch['doi_citation']}",
            "- Rate Limits:",
        ])
        for rl in arch["rate_limits"]:
            lines.append(
                f"  - [{rl['verification_status']}] {rl['rule']}: {rl['value']} ({rl['source_url']})"
            )
        lines.append("- Key Truncation & Semantic Traps:")
        for trap in arch["truncation_traps"]:
            lines.append(f"  - [truncation:{trap['id']}] {trap['title']}. Fix: {trap['fix']}")
        for trap in arch["semantic_traps"]:
            lines.append(f"  - [semantic:{trap['id']}] {trap['title']}. Fix: {trap['fix']}")
        lines.append("")

    lines.extend([
        "## Local CLI Validation & Provenance Commands (`exocommons`)",
        "",
        "```bash",
        "# Inspect archive rules and local pacing defaults",
        "exocommons archives --id nasa-exoplanet-archive",
        "exocommons pace cds-simbad --json",
        "exocommons recipe --list --track expert",
        "",
        "# Validate downloaded VOTable, CSV/TSV, or FITS files",
        "exocommons validate result.vot --archive gaia-tap --expected-count 1240",
        "exocommons validate nea_ps.csv --archive nasa-exoplanet-archive --table ps --expected-count 5800",
        "exocommons validate tess_lc.fits --archive mast-tess --expected-bytes 576000",
        "",
        "# Emit reproducible JSON + Markdown provenance receipts (separate AAS & NASA SPD-41a sections)",
        "exocommons receipt --archive nasa-exoplanet-archive \\",
        "  --endpoint 'https://exoplanetarchive.ipac.caltech.edu/TAP/sync' \\",
        "  --query 'SELECT pl_name, default_flag FROM ps WHERE default_flag = 1 ORDER BY pl_name' \\",
        "  --file nea_ps.csv --expected-count 5800 \\",
        "  --out-json receipt.json --out-md receipt.md",
        "```",
        "",
        "## Available Vetted Recipe IDs",
        "",
    ])

    for rec in recipes_doc["recipes"]:
        lines.append(
            f"- `{rec['id']}` (`{rec['archive_id']}`, `{rec['track']}`, `{rec['language']}`): {rec['title']}"
        )
    lines.append("")

    return "\n".join(lines)


def export_static_api(out_dir: str | Path) -> dict[str, Path]:
    """Export llms.txt and api/v1/*.json into out_dir and return written paths."""
    root = Path(out_dir)
    api_dir = root / "api" / "v1"
    api_dir.mkdir(parents=True, exist_ok=True)

    payloads: dict[str, Any] = {
        "index.json": build_index_document(),
        "archives.json": load_archives(),
        "recipes.json": load_recipes(),
        "ecosystem.json": load_ecosystem(),
        "tracks.json": load_tracks(),
        "programs.json": load_programs(),
        "glossary.json": load_glossary(),
        "validator-spec.json": get_validator_spec(),
        "openapi.json": build_openapi_document(),
    }

    written: dict[str, Path] = {}
    for filename, doc in payloads.items():
        target = api_dir / filename
        target.write_text(
            json.dumps(doc, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        written[f"api/v1/{filename}"] = target

    llms_path = root / "llms.txt"
    llms_path.write_text(render_llms_txt(), encoding="utf-8")
    written["llms.txt"] = llms_path

    return written
