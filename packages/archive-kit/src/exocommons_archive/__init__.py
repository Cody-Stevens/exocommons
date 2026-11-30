"""ExoCommons archive knowledge registry, pacing, provenance, and validator."""

from __future__ import annotations

__version__ = "0.1.0"

from .exporter import build_index_document, build_openapi_document, export_static_api, render_llms_txt
from .pacing import (
    ArchivePacer,
    PacingConfig,
    TokenBucket,
    build_count_query,
    build_keyrange_query,
    compute_backoff_delay,
    get_pacing_config,
)
from .provenance import ProvenanceReceipt, generate_receipt
from .registry import (
    get_archive,
    get_glossary_term,
    get_recipe,
    list_archives,
    list_glossary_terms,
    list_recipes,
    load_archives,
    load_ecosystem,
    load_glossary,
    load_programs,
    load_recipes,
    load_tracks,
)
from .validator import ValidationCheck, ValidationReport, get_validator_spec, validate_file

__all__ = [
    "__version__",
    "ArchivePacer",
    "PacingConfig",
    "ProvenanceReceipt",
    "TokenBucket",
    "ValidationCheck",
    "ValidationReport",
    "build_count_query",
    "build_index_document",
    "build_keyrange_query",
    "build_openapi_document",
    "compute_backoff_delay",
    "export_static_api",
    "generate_receipt",
    "get_archive",
    "get_glossary_term",
    "get_pacing_config",
    "get_recipe",
    "get_validator_spec",
    "list_archives",
    "list_glossary_terms",
    "list_recipes",
    "load_archives",
    "load_ecosystem",
    "load_glossary",
    "load_programs",
    "load_recipes",
    "load_tracks",
    "render_llms_txt",
    "validate_file",
]
