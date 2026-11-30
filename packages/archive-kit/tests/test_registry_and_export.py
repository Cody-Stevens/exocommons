"""Tests for canonical registry integrity, schema compliance, glossary, and static API export."""

from __future__ import annotations

import json
from pathlib import Path

from exocommons_archive.exporter import export_static_api
from exocommons_archive.registry import (
    get_glossary_term,
    list_glossary_terms,
    load_archives,
    load_ecosystem,
    load_glossary,
    load_programs,
    load_recipes,
    load_tracks,
)

EXPECTED_ARCHIVE_IDS = {
    "mast-tess",
    "nasa-exoplanet-archive",
    "exofop-tess",
    "gaia-tap",
    "cds-simbad",
    "cds-vizier",
    "padova-trilegal",
}

EXPECTED_NODE_KINDS = {
    "mission",
    "archive",
    "core_library",
    "analysis_tool",
    "lab",
    "science_gap",
    "citizen_science",
}

EXPECTED_EDGE_RELATIONS = {
    "produces_data",
    "queries",
    "depends_on",
    "addresses_gap",
    "feeds_followup",
    "benchmarks",
}

EXPECTED_STAGES = [
    "observation",
    "archiving",
    "search",
    "vetting",
    "modeling",
    "atmospheres",
    "coordination",
]

EXPECTED_GLOSSARY_IDS = {
    "ppm",
    "z",
    "p",
    "limb-darkening",
    "float32",
    "cadence",
    "supersampling",
    "pdcsap",
    "crowdsap",
    "bjd-tdb",
    "btjd",
    "votable-overflow",
    "tap-adql",
    "fpp",
    "ldc3",
    "oracle",
    "mandel-agol",
    "ttv",
}

EXPECTED_BENCHMARK_FINDING_IDS = {
    "f32_precision_collapse",
    "ma_f64_inner_tangency_pole",
    "exposure_binning_1800s",
    "ldc3_cone_approximation",
    "pdcsap_double_crowding",
}


def test_archives_registry_schema_and_provenance() -> None:
    doc = load_archives()
    assert doc["schema_version"] == "1.0.0"
    assert doc["last_updated"] == "2026-11-30"
    archives = doc["archives"]
    assert {a["id"] for a in archives} == EXPECTED_ARCHIVE_IDS

    required_fields = {
        "id",
        "name",
        "operator",
        "protocol",
        "base_url",
        "vosi_availability_url",
        "status",
        "rate_limits",
        "truncation_traps",
        "semantic_traps",
        "time_system",
        "doi_citation",
        "mirror_urls",
    }
    for arch in archives:
        assert required_fields.issubset(arch.keys()), f"Missing fields in {arch['id']}"
        assert isinstance(arch["time_system"], str) and arch["time_system"]
        assert isinstance(arch["doi_citation"], str) and arch["doi_citation"]
        assert isinstance(arch["mirror_urls"], list)
        assert len(arch["rate_limits"]) >= 2

        for rl in arch["rate_limits"]:
            assert rl["verification_status"] in {"official_doc", "community_observed"}
            assert rl["source_url"].startswith("https://")
            assert rl["last_verified"] == "2026-11-30"

        for trap in arch["truncation_traps"]:
            assert trap["source_url"].startswith("https://")
            assert trap["last_verified"] == "2026-11-30"
            assert trap["verification_status"] in {"official_doc", "community_observed"}

        for trap in arch["semantic_traps"]:
            assert trap["source_url"].startswith("https://")
            assert trap["last_verified"] == "2026-11-30"
            assert trap["verification_status"] in {"official_doc", "community_observed"}


def test_recipes_cover_all_archives_and_tracks() -> None:
    doc = load_recipes()
    assert doc["schema_version"] == "1.0.0"
    recipes = doc["recipes"]
    assert len(recipes) >= 12
    assert {r["archive_id"] for r in recipes} == EXPECTED_ARCHIVE_IDS
    assert {r["track"] for r in recipes} == {"beginner", "intermediate", "expert"}

    combined_code = "\n".join(r["code"] for r in recipes)
    assert "default_flag = 1" in combined_code
    assert "pscomppars" in combined_code
    assert "row_limit=-1" in combined_code
    assert "Gaia.ROW_LIMIT = -1" in combined_code
    assert "Tesscut.enable_cloud_dataset(provider='AWS')" in combined_code
    assert "ORDER BY" in combined_code
    assert "COUNT(*)" in combined_code

    for rec in recipes:
        assert rec["validation_command"].startswith("exocommons validate ")
        assert rec["citations"]


def test_ecosystem_graph_integrity_stages_and_enrichments() -> None:
    doc = load_ecosystem()
    assert doc["schema_version"] == "1.0.0"
    stages = doc["stages"]
    nodes = doc["nodes"]
    edges = doc["edges"]

    # Pipeline stages metadata in exact order.
    assert [s["id"] for s in stages] == EXPECTED_STAGES
    for stage in stages:
        assert set(stage.keys()) == {"id", "label", "tagline", "explainer"}
        assert isinstance(stage["tagline"], str) and stage["tagline"]
        assert set(stage["explainer"].keys()) == {"beginner", "intermediate", "expert"}
        for text in stage["explainer"].values():
            assert isinstance(text, str) and len(text.strip()) >= 20

    assert len(nodes) == 43
    assert len(edges) >= 70

    node_ids = {n["id"] for n in nodes}
    assert len(node_ids) == len(nodes), "Duplicate node IDs detected"
    assert {n["kind"] for n in nodes} == EXPECTED_NODE_KINDS
    assert {n["stage"] for n in nodes} == set(EXPECTED_STAGES)
    assert EXPECTED_ARCHIVE_IDS.issubset(node_ids)

    core_beginner_nodes: list[dict[str, object]] = []
    for node in nodes:
        assert node["status"] in {"active", "archival", "official_gap"}
        assert set(node["tracks"]).issubset({"beginner", "intermediate", "expert"})
        assert node["url"].startswith("https://")

        # Additive v2 redesign enrichments on every node.
        tagline = node["tagline"]
        assert isinstance(tagline, str) and tagline.strip()
        assert len(tagline.split()) <= 8, f"Tagline exceeds 8 words on {node['id']}: {tagline!r}"

        explainer = node["explainer"]
        assert set(explainer.keys()) == {"beginner", "intermediate", "expert"}
        for track, text in explainer.items():
            assert isinstance(text, str) and len(text.strip()) >= 20, f"Short {track} explainer on {node['id']}"

        refs = node["benchmark_refs"]
        assert isinstance(refs, list)
        assert set(refs).issubset(EXPECTED_BENCHMARK_FINDING_IDS), f"Unknown benchmark_refs on {node['id']}: {refs}"

        assert isinstance(node["core_beginner"], bool)
        if node["core_beginner"]:
            core_beginner_nodes.append(node)

    assert 12 <= len(core_beginner_nodes) <= 18
    assert {n["stage"] for n in core_beginner_nodes} == set(EXPECTED_STAGES)

    # ExoCommons Harness node and its benchmark edges.
    harness = next(n for n in nodes if n["id"] == "tool-exocommons-harness")
    assert harness["kind"] == "analysis_tool"
    assert harness["stage"] == "modeling"
    assert harness["repo"] == "https://github.com/Cody-Stevens/exocommons"
    assert harness["url"] == "https://exocommons.pages.dev/#benchmarks"
    assert set(harness["benchmark_refs"]) == EXPECTED_BENCHMARK_FINDING_IDS

    harness_targets = {
        e["target"]
        for e in edges
        if e["source"] == "tool-exocommons-harness" and e["relation"] == "benchmarks"
    }
    assert {
        "tool-batman",
        "lib-jaxoplanet",
        "tool-ldc3",
        "tool-triceratops",
        "tool-squishyplanet",
    }.issubset(harness_targets)

    assert {e["relation"] for e in edges} == EXPECTED_EDGE_RELATIONS
    for edge in edges:
        assert edge["source"] in node_ids, f"Unknown edge source {edge['source']}"
        assert edge["target"] in node_ids, f"Unknown edge target {edge['target']}"
        assert edge["label"]


def test_glossary_schema_and_required_terms() -> None:
    doc = load_glossary()
    assert doc["schema_version"] == "1.0.0"
    terms = list_glossary_terms()
    assert len(terms) >= 18

    ids = [t["id"] for t in terms]
    assert len(set(ids)) == len(ids), "Duplicate glossary term IDs detected"
    assert EXPECTED_GLOSSARY_IDS.issubset(set(ids))

    for term in terms:
        assert set(term.keys()) == {"id", "term", "aliases", "beginner", "intermediate", "expert"}
        assert isinstance(term["term"], str) and term["term"]
        assert isinstance(term["aliases"], list) and len(term["aliases"]) >= 1
        for track in ("beginner", "intermediate", "expert"):
            assert isinstance(term[track], str) and len(term[track].strip()) >= 20
            assert "\u2014" not in term[track]

    ppm = get_glossary_term("ppm")
    assert ppm["term"] == "ppm"


def test_tracks_and_programs_referential_integrity() -> None:
    tracks_doc = load_tracks()
    ecosystem_ids = {n["id"] for n in load_ecosystem()["nodes"]}
    recipe_ids = {r["id"] for r in load_recipes()["recipes"]}

    assert {t["id"] for t in tracks_doc["tracks"]} == {"beginner", "intermediate", "expert"}
    for track in tracks_doc["tracks"]:
        assert track["goals"]
        assert track["checklist"]
        for node_id in track["recommended_nodes"]:
            assert node_id in ecosystem_ids, f"Dangling node ref {node_id} in track {track['id']}"
        for rec_id in track["recommended_recipes"]:
            assert rec_id in recipe_ids, f"Dangling recipe ref {rec_id} in track {track['id']}"

    programs_doc = load_programs()
    program_ids = {p["id"] for p in programs_doc["programs"]}
    assert {
        "exoclock",
        "exoplanet-watch",
        "tfop-sg1",
        "planet-hunters-tess",
        "planet-patrol",
        "openastronomy",
    }.issubset(program_ids)

    template = programs_doc["lab_need_template"]
    assert template["title"]
    assert len(template["required_fields"]) >= 5
    assert len(template["acceptance_criteria"]) >= 4


def test_export_static_api_outputs(tmp_path: Path) -> None:
    written = export_static_api(tmp_path)
    expected_keys = {
        "llms.txt",
        "api/v1/index.json",
        "api/v1/archives.json",
        "api/v1/recipes.json",
        "api/v1/ecosystem.json",
        "api/v1/tracks.json",
        "api/v1/programs.json",
        "api/v1/glossary.json",
        "api/v1/validator-spec.json",
        "api/v1/openapi.json",
    }
    assert set(written.keys()) == expected_keys

    for rel, path in written.items():
        assert path.is_file()
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Found forbidden em dash in {rel}"
        if rel.endswith(".json"):
            parsed = json.loads(text)
            assert isinstance(parsed, dict)

    index_doc = json.loads((tmp_path / "api" / "v1" / "index.json").read_text(encoding="utf-8"))
    assert index_doc["endpoints"]["glossary"] == "./api/v1/glossary.json"
    assert index_doc["counts"]["glossary_terms"] >= 18
    assert index_doc["counts"]["ecosystem_stages"] == 7

    glossary_doc = json.loads((tmp_path / "api" / "v1" / "glossary.json").read_text(encoding="utf-8"))
    assert EXPECTED_GLOSSARY_IDS.issubset({t["id"] for t in glossary_doc["terms"]})

    openapi = json.loads((tmp_path / "api" / "v1" / "openapi.json").read_text(encoding="utf-8"))
    assert openapi["openapi"] == "3.1.0"
    assert "/api/v1/archives.json" in openapi["paths"]
    assert "/api/v1/glossary.json" in openapi["paths"]
    assert "/api/v1/validator-spec.json" in openapi["paths"]
    assert "/llms.txt" in openapi["paths"]

    llms_text = (tmp_path / "llms.txt").read_text(encoding="utf-8")
    for arch_id in EXPECTED_ARCHIVE_IDS:
        assert arch_id in llms_text
    assert "./api/v1/glossary.json" in llms_text
    assert "default_flag = 1" in llms_text
    assert "69.184 s" in llms_text
    assert "SPD-41a" in llms_text
    assert "AAS Journal Data Guidelines" in llms_text


def test_package_files_contain_no_em_dashes_or_ai_authorship_trailers() -> None:
    pkg_root = Path(__file__).resolve().parent.parent
    forbidden_trailers = ("Co-Authored-By:", "Generated with ", "Signed-off-by:")
    for subdir in ("registry", "src", "tests"):
        for file_path in (pkg_root / subdir).rglob("*"):
            if file_path.is_file() and file_path.suffix in {".py", ".json", ".md", ".toml"}:
                content = file_path.read_text(encoding="utf-8")
                assert "\u2014" not in content, f"Forbidden em dash in {file_path}"
                if file_path.name != "test_registry_and_export.py":
                    for trailer in forbidden_trailers:
                        assert trailer not in content, f"Forbidden trailer {trailer!r} in {file_path}"
    readme = (pkg_root / "README.md").read_text(encoding="utf-8")
    assert "\u2014" not in readme
