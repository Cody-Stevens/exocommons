"""Reproducible JSON and Markdown provenance receipts for astronomical archive queries."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .registry import get_archive
from .validator import validate_file

TRACKED_PACKAGES = (
    "exocommons-archive",
    "astropy",
    "astroquery",
    "lightkurve",
    "pyvo",
    "numpy",
)

AAS_DATA_GUIDELINES_URL = "https://journals.aas.org/reference-instructions/"
AAS_DATA_GUIDE_URL = "https://journals.aas.org/data-guide/"
NASA_SPD41A_POLICY_URL = "https://science.nasa.gov/researchers/science-data/science-information-policy"
NASA_SPD41A_PDF_URL = "https://science.nasa.gov/wp-content/uploads/2023/09/SPD-41a.pdf"


def collect_package_versions() -> dict[str, str]:
    """Return installed versions for core Python astronomy packages."""
    versions: dict[str, str] = {"exocommons-archive": __version__}
    for pkg in TRACKED_PACKAGES:
        if pkg == "exocommons-archive":
            continue
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a local file in 64 KiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class ProvenanceReceipt:
    """Structured provenance record separating AAS journal citations from NASA SPD-41a policy."""

    schema_version: str
    receipt_id: str
    created_at_utc: str
    archive_id: str
    archive_name: str
    archive_operator: str
    archive_doi: str
    endpoint_url: str
    query: str | None
    params: dict[str, Any]
    expected_count: int | None
    actual_count: int | None
    count_verified: bool | None
    file_path: str | None
    byte_size: int | None
    sha256: str | None
    validation_ok: bool | None
    python_version: str
    package_versions: dict[str, str]
    aas_journal_data_guidelines: dict[str, Any]
    nasa_smd_spd41a: dict[str, Any]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False) + "\n"

    def to_markdown(self) -> str:
        lines: list[str] = [
            f"# Provenance Receipt: {self.archive_name}",
            "",
            f"- **Receipt ID:** `{self.receipt_id}`",
            f"- **Captured (UTC):** `{self.created_at_utc}`",
            f"- **Archive ID:** `{self.archive_id}` ({self.archive_operator})",
            f"- **Archive DOI:** `{self.archive_doi}`",
            f"- **Endpoint URL:** `{self.endpoint_url}`",
            f"- **Expected Row Count:** `{self.expected_count if self.expected_count is not None else 'not provided'}`",
            f"- **Actual Row Count:** `{self.actual_count if self.actual_count is not None else 'not measured'}`",
            f"- **Count Verified:** `{self.count_verified if self.count_verified is not None else 'n/a'}`",
            f"- **File Path:** `{self.file_path or 'n/a'}`",
            f"- **File Size (bytes):** `{self.byte_size if self.byte_size is not None else 'n/a'}`",
            f"- **SHA-256:** `{self.sha256 or 'n/a'}`",
            f"- **Validation Passed:** `{self.validation_ok if self.validation_ok is not None else 'not run'}`",
            "",
        ]

        if self.query:
            lines.extend([
                "## Query",
                "",
                "```sql",
                self.query.strip(),
                "```",
                "",
            ])

        if self.params:
            lines.extend([
                "## Request Parameters",
                "",
                "```json",
                json.dumps(self.params, indent=2, sort_keys=True),
                "```",
                "",
            ])

        lines.extend([
            "## Software Environment",
            "",
            f"- **Python:** `{self.python_version}`",
        ])
        for pkg, ver in sorted(self.package_versions.items()):
            lines.append(f"- **{pkg}:** `{ver}`")
        lines.append("")

        aas = self.aas_journal_data_guidelines
        lines.extend([
            "## AAS Journal Data Guidelines (Publication Citation Guidance)",
            "",
            f"- **Scope:** {aas['scope']}",
            f"- **Reference:** {aas['reference_url']}",
            f"- **Data Guide:** {aas['data_guide_url']}",
            f"- **Suggested Citation:** {aas['citation_snippet']}",
            f"- **AASTeX Tags:** `{aas['aastex_tags']}`",
            "- **Checklist:**",
        ])
        for item in aas["checklist"]:
            lines.append(f"  - {item}")
        lines.append("")

        spd = self.nasa_smd_spd41a
        lines.extend([
            "## NASA SMD Policy SPD-41a (Open-Science Archiving Policy)",
            "",
            f"- **Scope:** {spd['scope']}",
            f"- **Policy Page:** {spd['policy_url']}",
            f"- **Policy PDF:** {spd['policy_pdf_url']}",
            f"- **Distinction Note:** {spd['distinction_note']}",
            "- **Compliance Checklist:**",
        ])
        for item in spd["checklist"]:
            lines.append(f"  - {item}")
        lines.append("")

        if self.notes:
            lines.append("## Additional Notes")
            lines.append("")
            for note in self.notes:
                lines.append(f"- {note}")
            lines.append("")

        return "\n".join(lines)


def _aastex_facility_for_archive(archive_id: str) -> str:
    mapping = {
        "mast-tess": r"\facility{TESS}, \facility{MAST}",
        "nasa-exoplanet-archive": r"\facility{Exoplanet Archive}",
        "exofop-tess": r"\facility{TESS}, \facility{ExoFOP}",
        "gaia-tap": r"\facility{Gaia}",
        "cds-simbad": r"\facility{CDS:SIMBAD}",
        "cds-vizier": r"\facility{CDS:VizieR}",
        "padova-trilegal": r"\software{TRILEGAL}",
    }
    return mapping.get(archive_id, r"\facility{Archive}")


def generate_receipt(
    *,
    archive_id: str,
    endpoint_url: str | None = None,
    query: str | None = None,
    params: dict[str, Any] | None = None,
    file_path: str | Path | None = None,
    expected_count: int | None = None,
    actual_count: int | None = None,
    table: str | None = None,
    run_validation: bool = True,
    notes: list[str] | None = None,
) -> ProvenanceReceipt:
    """Create a structured provenance receipt with separate AAS and SPD-41a sections."""
    archive = get_archive(archive_id)
    now_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    resolved_endpoint = endpoint_url or archive["base_url"]

    resolved_file: str | None = None
    byte_size: int | None = None
    sha256: str | None = None
    validation_ok: bool | None = None
    measured_count = actual_count

    if file_path is not None:
        path = Path(file_path)
        resolved_file = str(path)
        if path.is_file():
            byte_size = path.stat().st_size
            sha256 = compute_file_sha256(path)
            if run_validation:
                report = validate_file(
                    path,
                    archive_id=archive_id,
                    expected_count=expected_count,
                    table=table,
                )
                validation_ok = report.ok
                if measured_count is None:
                    measured_count = report.row_count

    count_verified: bool | None = None
    if expected_count is not None and measured_count is not None:
        count_verified = expected_count == measured_count

    doi = archive.get("doi", "see archive documentation")
    if archive_id == "nasa-exoplanet-archive" and table and table.lower() == "pscomppars":
        doi = "10.26133/NEA13"

    pkg_versions = collect_package_versions()
    software_list = ", ".join(f"{name} ({ver})" for name, ver in sorted(pkg_versions.items()))

    aas_section = {
        "scope": "Manuscript citation and dataset attribution formatting for AAS Journals (ApJ, AJ, PSJ, ApJS, RNAAS).",
        "reference_url": AAS_DATA_GUIDELINES_URL,
        "data_guide_url": AAS_DATA_GUIDE_URL,
        "citation_snippet": (
            f"{archive['name']}, accessed {now_utc} via {resolved_endpoint}, "
            f"DOI: {doi} (rows={measured_count if measured_count is not None else 'unspecified'})."
        ),
        "aastex_tags": f"{_aastex_facility_for_archive(archive_id)}; \\software{{{software_list}}}",
        "checklist": [
            "Cite both the dataset persistent identifier (DOI) and the canonical mission or catalog paper in the bibliography.",
            "Include AASTeX \\facility{} and \\software{} macros in the manuscript.",
            "Record exact query timestamp, row count, and table name (for example `ps` with `default_flag = 1` vs `pscomppars`).",
            "Submit derived data behind figures as AAS machine-readable tables or linked repository artifacts.",
        ],
    }

    spd41a_section = {
        "scope": "Open-science sharing, repository archiving, and licensing requirements for NASA Science Mission Directorate-funded research.",
        "policy_url": NASA_SPD41A_POLICY_URL,
        "policy_pdf_url": NASA_SPD41A_PDF_URL,
        "distinction_note": (
            "NASA SPD-41a is a federal funder open-data and open-software policy, separate from AAS Journal "
            "citation formatting guidelines. Complying with journal citation style alone does not satisfy SPD-41a."
        ),
        "checklist": [
            "Deposit derived science-ready datasets needed to reproduce figures/tables in a public community repository (such as MAST HLSP, Zenodo, or NASA Exoplanet Archive) at publication time.",
            "Publish analysis code and query scripts under a permissive open-source license alongside pinned software versions.",
            "Preserve exact query strings, SHA-256 checksums, and retrieval timestamps (this receipt) in the archival package.",
            "Verify that no proprietary data or credentials are embedded in public artifacts or receipts.",
        ],
    }

    return ProvenanceReceipt(
        schema_version="1.0.0",
        receipt_id=str(uuid.uuid4()),
        created_at_utc=now_utc,
        archive_id=archive["id"],
        archive_name=archive["name"],
        archive_operator=archive["operator"],
        archive_doi=doi,
        endpoint_url=resolved_endpoint,
        query=query,
        params=dict(params or {}),
        expected_count=expected_count,
        actual_count=measured_count,
        count_verified=count_verified,
        file_path=resolved_file,
        byte_size=byte_size,
        sha256=sha256,
        validation_ok=validation_ok,
        python_version=platform.python_version(),
        package_versions=pkg_versions,
        aas_journal_data_guidelines=aas_section,
        nasa_smd_spd41a=spd41a_section,
        notes=list(notes or []),
    )
