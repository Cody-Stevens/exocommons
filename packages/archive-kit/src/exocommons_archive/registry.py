"""Canonical registry loader for ExoCommons archive knowledge files."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

REGISTRY_FILES = (
    "archives.json",
    "recipes.json",
    "ecosystem.json",
    "tracks.json",
    "programs.json",
    "glossary.json",
)


def get_registry_dir() -> Path:
    """Resolve the directory holding the canonical registry JSON files."""
    pkg_dir = Path(__file__).resolve().parent
    repo_registry = pkg_dir.parent.parent / "registry"
    if repo_registry.is_dir() and (repo_registry / "archives.json").is_file():
        return repo_registry

    bundled = pkg_dir / "_registry"
    if bundled.is_dir() and (bundled / "archives.json").is_file():
        return bundled

    raise FileNotFoundError(
        f"Could not locate ExoCommons registry directory near {pkg_dir}"
    )


@lru_cache(maxsize=8)
def load_registry_file(filename: str) -> dict[str, Any]:
    """Load and parse one canonical registry JSON file."""
    if filename not in REGISTRY_FILES:
        raise ValueError(
            f"Unknown registry file {filename!r}. Expected one of: {', '.join(REGISTRY_FILES)}"
        )
    path = get_registry_dir() / filename
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_archives() -> dict[str, Any]:
    """Return the full archives.json document."""
    return load_registry_file("archives.json")


def list_archives() -> list[dict[str, Any]]:
    """Return all archive entries."""
    return list(load_archives()["archives"])


def get_archive(archive_id: str) -> dict[str, Any]:
    """Return a single archive entry by ID."""
    for archive in list_archives():
        if archive["id"] == archive_id:
            return archive
    valid = ", ".join(a["id"] for a in list_archives())
    raise KeyError(f"Unknown archive_id {archive_id!r}. Valid archive IDs: {valid}")


def load_recipes() -> dict[str, Any]:
    """Return the full recipes.json document."""
    return load_registry_file("recipes.json")


def list_recipes(
    archive_id: str | None = None,
    track: str | None = None,
) -> list[dict[str, Any]]:
    """Return recipes optionally filtered by archive_id and/or track."""
    recipes = list(load_recipes()["recipes"])
    if archive_id is not None:
        recipes = [r for r in recipes if r["archive_id"] == archive_id]
    if track is not None:
        recipes = [r for r in recipes if r["track"] == track]
    return recipes


def get_recipe(recipe_id: str) -> dict[str, Any]:
    """Return a single recipe by ID."""
    for recipe in load_recipes()["recipes"]:
        if recipe["id"] == recipe_id:
            return recipe
    valid = ", ".join(r["id"] for r in load_recipes()["recipes"])
    raise KeyError(f"Unknown recipe_id {recipe_id!r}. Valid recipe IDs: {valid}")


def load_ecosystem() -> dict[str, Any]:
    """Return the full ecosystem.json graph document."""
    return load_registry_file("ecosystem.json")


def load_tracks() -> dict[str, Any]:
    """Return the full tracks.json guide document."""
    return load_registry_file("tracks.json")


def load_programs() -> dict[str, Any]:
    """Return the full programs.json citizen-science document."""
    return load_registry_file("programs.json")


def load_glossary() -> dict[str, Any]:
    """Return the full glossary.json terminology document."""
    return load_registry_file("glossary.json")


def list_glossary_terms() -> list[dict[str, Any]]:
    """Return all glossary term entries."""
    return list(load_glossary()["terms"])


def get_glossary_term(term_id: str) -> dict[str, Any]:
    """Return a single glossary term by ID."""
    for term in list_glossary_terms():
        if term["id"] == term_id:
            return term
    valid = ", ".join(t["id"] for t in list_glossary_terms())
    raise KeyError(f"Unknown glossary term_id {term_id!r}. Valid IDs: {valid}")
