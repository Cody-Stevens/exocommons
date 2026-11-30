"""Protocol-level data-integrity validator for VOTable, CSV/TSV/PSV, and FITS files."""

from __future__ import annotations

import csv
import io
import math
import re
import struct
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# TESS Science Data Products Description Document (EXP-TESS-ARC-ICD-TM-0014)
TESS_SPOC_QUALITY_FLAGS: dict[int, str] = {
    1: "Attitude Tweak",
    2: "Safe Mode",
    4: "Coarse Point",
    8: "Earth Point",
    16: "Argabrightening / Zero Crossing",
    32: "Desaturation Event (Momentum Dump)",
    64: "Cosmic Ray in Optimal Aperture",
    128: "Manual Exclude",
    256: "Discontinuity Corrected",
    512: "Impulsive Outlier",
    1024: "Collateral Cosmic Ray",
    2048: "Straylight",
    4096: "Planet Search Exclude / CCD Argabrightening",
    8192: "Bad Calibration Exclude / Collateral CR",
    16384: "Insufficient Targets / Detector Anomaly",
    32768: "Bad Background / No Fine Point",
}

TDB_MINUS_UTC_SECONDS_POST_2017 = 69.184
BTJD_OFFSET_DAYS = 2457000.0
BKJD_OFFSET_DAYS = 2454833.0
FITS_BLOCK_BYTES = 2880

_HTML_PREFIX_RE = re.compile(
    rb"^\s*(?:<!doctype\s+html|<html\b|<head\b|<title\b|<body\b|<h1\b)",
    re.IGNORECASE,
)
_HTTP_ERROR_TEXT_RE = re.compile(
    rb"\b(?:502\s+bad\s+gateway|503\s+service\s+(?:temporarily\s+)?unavailable|"
    rb"504\s+gateway\s+time-?out|429\s+too\s+many\s+requests|"
    rb"403\s+forbidden|access\s+denied)\b",
    re.IGNORECASE,
)

# FITS Seaman checksum ASCII alphabet ('0'-'9', 'A'-'Z', 'a'-'z' excluding punctuation)
_FITS_CHECKSUM_EXCLUDE = set(range(0x3A, 0x41)) | set(range(0x5B, 0x61))


@dataclass(frozen=True)
class ValidationCheck:
    """Single named integrity check emitted by the validator."""

    id: str
    status: str  # "pass" | "info" | "warn" | "error"
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationReport:
    """Structured result of validating one downloaded archive file."""

    file_path: str
    archive_id: str | None
    detected_format: str
    ok: bool
    byte_size: int
    row_count: int | None = None
    expected_count: int | None = None
    checks: list[ValidationCheck] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def error_count(self) -> int:
        return sum(1 for c in self.checks if c.status == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for c in self.checks if c.status == "warn")

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_path": self.file_path,
            "archive_id": self.archive_id,
            "detected_format": self.detected_format,
            "ok": self.ok,
            "byte_size": self.byte_size,
            "row_count": self.row_count,
            "expected_count": self.expected_count,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "checks": [asdict(c) for c in self.checks],
            "metadata": self.metadata,
        }


def _looks_like_html_error(head_bytes: bytes) -> tuple[bool, str | None]:
    if _HTML_PREFIX_RE.search(head_bytes):
        match = _HTTP_ERROR_TEXT_RE.search(head_bytes)
        snippet = match.group(0).decode("ascii", errors="replace") if match else "HTML document"
        return True, snippet
    if _HTTP_ERROR_TEXT_RE.search(head_bytes[:4096]) and b"<" in head_bytes[:512]:
        match = _HTTP_ERROR_TEXT_RE.search(head_bytes[:4096])
        snippet = match.group(0).decode("ascii", errors="replace") if match else "HTTP gateway error"
        return True, snippet
    return False, None


def detect_file_format(path: Path, head_bytes: bytes) -> str:
    """Detect whether a downloaded file is fits, votable, csv, tsv, or html."""
    if head_bytes.startswith(b"SIMPLE  ="):
        return "fits"
    is_html, _ = _looks_like_html_error(head_bytes)
    if is_html:
        return "html"

    stripped = head_bytes.lstrip()
    if stripped.startswith(b"<?xml") or b"<VOTABLE" in head_bytes[:2048] or b"<votable" in head_bytes[:2048]:
        return "votable"

    suffix = path.suffix.lower()
    if suffix in {".fits", ".fit", ".fts"}:
        return "fits"
    if suffix in {".vot", ".votable", ".xml"}:
        return "votable"
    if suffix == ".tsv":
        return "tsv"
    if suffix in {".csv", ".psv", ".txt", ".dat"}:
        return "csv"
    return "csv"


def _strip_xml_ns(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _check_nea_table_semantics(
    *,
    columns: list[str],
    rows: list[dict[str, str]],
    table: str | None,
    archive_id: str | None,
    checks: list[ValidationCheck],
) -> None:
    col_map = {c.strip().lower(): c for c in columns}
    inferred_table = table.lower() if table else None
    if inferred_table is None and archive_id == "nasa-exoplanet-archive":
        if "default_flag" in col_map and "pl_name" in col_map:
            inferred_table = "ps"

    if inferred_table == "ps":
        if "pl_name" not in col_map:
            checks.append(
                ValidationCheck(
                    id="nea_ps_missing_pl_name",
                    status="warn",
                    message="Table declared as NASA Exoplanet Archive `ps`, but `pl_name` column is absent; duplicate-planet check could not run.",
                )
            )
        else:
            pl_col = col_map["pl_name"]
            names = [r.get(pl_col, "").strip() for r in rows if r.get(pl_col, "").strip()]
            counts = Counter(names)
            duplicates = {k: v for k, v in counts.items() if v > 1}

            has_default_flag = "default_flag" in col_map
            non_default_count = 0
            if has_default_flag:
                df_col = col_map["default_flag"]
                for r in rows:
                    val = str(r.get(df_col, "")).strip()
                    if val not in {"1", "1.0", "true", "True"}:
                        non_default_count += 1

            if duplicates and (not has_default_flag or non_default_count > 0):
                sample_dups = sorted(duplicates.keys())[:5]
                checks.append(
                    ValidationCheck(
                        id="nea_ps_duplicate_planets",
                        status="error",
                        message=(
                            f"Detected {len(duplicates)} duplicate `pl_name` entries in `ps` table "
                            f"(for example: {', '.join(sample_dups)}). Add `WHERE default_flag = 1` "
                            "to obtain one canonical parameter set per planet."
                        ),
                        details={
                            "duplicate_planet_count": len(duplicates),
                            "sample_duplicates": sample_dups,
                            "default_flag_present": has_default_flag,
                            "non_default_rows": non_default_count,
                        },
                    )
                )
            elif duplicates:
                checks.append(
                    ValidationCheck(
                        id="nea_ps_duplicate_planets",
                        status="error",
                        message=(
                            f"Detected {len(duplicates)} duplicate `pl_name` rows even with `default_flag = 1`. "
                            "Check for overlapping pagination pages or duplicate joins."
                        ),
                        details={"duplicate_planet_count": len(duplicates)},
                    )
                )
            elif has_default_flag and non_default_count > 0:
                checks.append(
                    ValidationCheck(
                        id="nea_ps_non_default_rows",
                        status="warn",
                        message=(
                            f"Found {non_default_count} rows with `default_flag != 1` in `ps` table. "
                            "Filter with `WHERE default_flag = 1` unless intentionally comparing multi-paper solutions."
                        ),
                        details={"non_default_rows": non_default_count},
                    )
                )
            elif not has_default_flag and len(rows) > 0:
                checks.append(
                    ValidationCheck(
                        id="nea_ps_default_flag_not_selected",
                        status="warn",
                        message=(
                            "No duplicate `pl_name` values detected, but `default_flag` column was not selected. "
                            "Include `default_flag` in `SELECT` to make deduplication auditable."
                        ),
                    )
                )
            else:
                checks.append(
                    ValidationCheck(
                        id="nea_ps_deduplicated",
                        status="pass",
                        message="All `ps` rows have unique `pl_name` values and `default_flag = 1`.",
                    )
                )

        if "pl_tranmid" in col_map and "pl_tranmid_systemref" not in col_map:
            checks.append(
                ValidationCheck(
                    id="nea_mixed_time_systemref",
                    status="warn",
                    message=(
                        "`pl_tranmid` is present without `pl_tranmid_systemref`. Literature rows mix "
                        f"BJD_TDB, BJD_UTC (69.184 s offset since 2017-01-01), and HJD."
                    ),
                )
            )

    elif inferred_table == "pscomppars":
        checks.append(
            ValidationCheck(
                id="nea_pscomppars_mixed_references",
                status="warn",
                message=(
                    "`pscomppars` combines parameters from heterogeneous publications into one row per planet "
                    "and is NOT physically self-consistent (mass, radius, density, and stellar properties can "
                    "come from different papers). Use `ps` with `WHERE default_flag = 1` for physical modeling."
                ),
            )
        )


def _check_count_and_cap_heuristics(
    *,
    actual_count: int,
    expected_count: int | None,
    archive_id: str | None,
    checks: list[ValidationCheck],
) -> None:
    if expected_count is not None:
        if actual_count != expected_count:
            checks.append(
                ValidationCheck(
                    id="row_count_mismatch",
                    status="error",
                    message=(
                        f"Row count mismatch: file contains {actual_count} rows, "
                        f"but expected {expected_count} from COUNT(*) preflight."
                    ),
                    details={"actual_count": actual_count, "expected_count": expected_count},
                )
            )
        else:
            checks.append(
                ValidationCheck(
                    id="row_count_match",
                    status="pass",
                    message=f"Actual row count ({actual_count}) matches COUNT(*) preflight ({expected_count}).",
                    details={"actual_count": actual_count, "expected_count": expected_count},
                )
            )

    if archive_id in {"cds-vizier", "gaia-tap"} and actual_count == 50 and expected_count != 50:
        client_hint = "Vizier.ROW_LIMIT = -1" if archive_id == "cds-vizier" else "Gaia.ROW_LIMIT = -1"
        checks.append(
            ValidationCheck(
                id="silent_50_row_cap_suspect",
                status="warn",
                message=(
                    f"Returned exactly 50 rows from `{archive_id}`, which matches astroquery's default "
                    f"silent 50-row cap. Set `{client_hint}` and verify against a COUNT(*) preflight."
                ),
                details={"actual_count": actual_count},
            )
        )
    if archive_id == "gaia-tap" and actual_count == 50000 and expected_count != 50000:
        checks.append(
            ValidationCheck(
                id="gaia_anonymous_50k_cap_suspect",
                status="warn",
                message=(
                    "Returned exactly 50,000 rows from `gaia-tap`, matching ESA Gaia's anonymous TAP row ceiling. "
                    "Authenticate with an ESA account or paginate via `ORDER BY source_id`."
                ),
                details={"actual_count": actual_count},
            )
        )


def _validate_votable(
    path: Path,
    raw: bytes,
    *,
    archive_id: str | None,
    expected_count: int | None,
    table: str | None,
) -> ValidationReport:
    checks: list[ValidationCheck] = []
    metadata: dict[str, Any] = {}

    is_html, html_reason = _looks_like_html_error(raw[:4096])
    if is_html:
        checks.append(
            ValidationCheck(
                id="html_error_disguised_as_data",
                status="error",
                message=f"File appears to be an HTML error page ({html_reason}) instead of a VOTable XML payload.",
            )
        )
        return ValidationReport(
            file_path=str(path),
            archive_id=archive_id,
            detected_format="votable",
            ok=False,
            byte_size=len(raw),
            expected_count=expected_count,
            checks=checks,
            metadata=metadata,
        )

    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        checks.append(
            ValidationCheck(
                id="votable_xml_parse_error",
                status="error",
                message=f"Invalid or truncated VOTable XML: {exc}",
            )
        )
        return ValidationReport(
            file_path=str(path),
            archive_id=archive_id,
            detected_format="votable",
            ok=False,
            byte_size=len(raw),
            expected_count=expected_count,
            checks=checks,
            metadata=metadata,
        )

    if _strip_xml_ns(root.tag).upper() != "VOTABLE":
        checks.append(
            ValidationCheck(
                id="votable_invalid_root",
                status="error",
                message=f"Expected <VOTABLE> XML root element, found <{_strip_xml_ns(root.tag)}>.",
            )
        )

    query_statuses: list[dict[str, str]] = []
    fields: list[str] = []
    table_rows: list[dict[str, str]] = []
    tr_count = 0
    has_binary = False

    for elem in root.iter():
        tag = _strip_xml_ns(elem.tag).upper()
        if tag == "INFO" and elem.attrib.get("name", "").upper() == "QUERY_STATUS":
            val = elem.attrib.get("value", "").strip().upper()
            text = (elem.text or "").strip()
            query_statuses.append({"value": val, "message": text})
        elif tag == "FIELD":
            col_name = elem.attrib.get("name") or elem.attrib.get("ID") or ""
            if col_name:
                fields.append(col_name)
        elif tag in {"BINARY", "BINARY2"}:
            has_binary = True
        elif tag == "TR":
            tr_count += 1
            if fields:
                cells = [
                    (td.text or "").strip()
                    for td in elem
                    if _strip_xml_ns(td.tag).upper() == "TD"
                ]
                if len(cells) == len(fields):
                    table_rows.append(dict(zip(fields, cells)))

    metadata["query_statuses"] = query_statuses
    metadata["columns"] = fields

    if not query_statuses:
        checks.append(
            ValidationCheck(
                id="votable_missing_query_status",
                status="warn",
                message="VOTable does not include an <INFO name='QUERY_STATUS'> element; verify row count explicitly.",
            )
        )
    else:
        for qs in query_statuses:
            status_val = qs["value"]
            detail_msg = f" ({qs['message']})" if qs["message"] else ""
            if status_val == "OVERFLOW":
                checks.append(
                    ValidationCheck(
                        id="votable_query_overflow",
                        status="error",
                        message=(
                            f"VOTable reports QUERY_STATUS=OVERFLOW{detail_msg}: server truncated output. "
                            "Use /async or deterministic `ORDER BY` key-range pagination."
                        ),
                        details=qs,
                    )
                )
            elif status_val == "ERROR":
                checks.append(
                    ValidationCheck(
                        id="votable_query_error",
                        status="error",
                        message=f"VOTable reports QUERY_STATUS=ERROR{detail_msg}.",
                        details=qs,
                    )
                )
            elif status_val == "OK":
                checks.append(
                    ValidationCheck(
                        id="votable_query_status_ok",
                        status="pass",
                        message="VOTable QUERY_STATUS is OK.",
                    )
                )
            else:
                checks.append(
                    ValidationCheck(
                        id="votable_query_status_unknown",
                        status="warn",
                        message=f"Unrecognized VOTable QUERY_STATUS={status_val!r}{detail_msg}.",
                        details=qs,
                    )
                )

    row_count: int | None = tr_count
    if tr_count == 0 and has_binary:
        row_count = None
        checks.append(
            ValidationCheck(
                id="votable_binary_stream",
                status="info",
                message="VOTable uses BINARY/BINARY2 encoding; XML <TR> row count is not available without binary decoding.",
            )
        )
    else:
        _check_count_and_cap_heuristics(
            actual_count=tr_count,
            expected_count=expected_count,
            archive_id=archive_id,
            checks=checks,
        )

    if fields and table_rows:
        _check_nea_table_semantics(
            columns=fields,
            rows=table_rows,
            table=table,
            archive_id=archive_id,
            checks=checks,
        )

    ok = not any(c.status == "error" for c in checks)
    return ValidationReport(
        file_path=str(path),
        archive_id=archive_id,
        detected_format="votable",
        ok=ok,
        byte_size=len(raw),
        row_count=row_count,
        expected_count=expected_count,
        checks=checks,
        metadata=metadata,
    )


def _detect_delimiter(header_line: str, requested_format: str, archive_id: str | None) -> str:
    if requested_format == "tsv":
        return "\t"
    if archive_id == "exofop-tess" and "|" in header_line:
        return "|"
    counts = {
        ",": header_line.count(","),
        "\t": header_line.count("\t"),
        "|": header_line.count("|"),
    }
    best_delim, best_count = max(counts.items(), key=lambda item: item[1])
    if best_count > 0:
        return best_delim
    return ","


def _validate_delimited(
    path: Path,
    raw: bytes,
    *,
    requested_format: str,
    archive_id: str | None,
    expected_count: int | None,
    table: str | None,
) -> ValidationReport:
    checks: list[ValidationCheck] = []
    metadata: dict[str, Any] = {}

    if not raw.strip():
        checks.append(
            ValidationCheck(
                id="empty_file",
                status="error",
                message="Downloaded tabular file is empty (0 non-whitespace bytes).",
            )
        )
        return ValidationReport(
            file_path=str(path),
            archive_id=archive_id,
            detected_format=requested_format,
            ok=False,
            byte_size=len(raw),
            row_count=0,
            expected_count=expected_count,
            checks=checks,
            metadata=metadata,
        )

    is_html, html_reason = _looks_like_html_error(raw[:4096])
    if is_html:
        checks.append(
            ValidationCheck(
                id="html_error_disguised_as_data",
                status="error",
                message=(
                    f"File appears to be an HTML error page ({html_reason}) disguised as {requested_format.upper()}. "
                    "Check HTTP status code and Content-Type before writing output."
                ),
            )
        )
        return ValidationReport(
            file_path=str(path),
            archive_id=archive_id,
            detected_format=requested_format,
            ok=False,
            byte_size=len(raw),
            row_count=0,
            expected_count=expected_count,
            checks=checks,
            metadata=metadata,
        )

    text = raw.decode("utf-8", errors="replace")
    all_lines = text.splitlines()
    comment_lines: list[str] = []
    data_lines: list[str] = []
    for line in all_lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            comment_lines.append(stripped)
        else:
            data_lines.append(line)

    if archive_id == "padova-trilegal":
        terminated = any("TRILEGAL normally terminated" in c for c in comment_lines)
        metadata["trilegal_terminated_marker"] = terminated
        if terminated:
            checks.append(
                ValidationCheck(
                    id="trilegal_normal_termination",
                    status="pass",
                    message="Found `#TRILEGAL normally terminated` sentinel.",
                )
            )
        else:
            checks.append(
                ValidationCheck(
                    id="trilegal_missing_termination_marker",
                    status="warn",
                    message=(
                        "Did not find `#TRILEGAL normally terminated` marker; CGI output may be truncated "
                        "or converted from raw TRILEGAL output."
                    ),
                )
            )

    if not data_lines:
        checks.append(
            ValidationCheck(
                id="no_tabular_rows",
                status="error",
                message="File contains only comments or blank lines and no header/data rows.",
            )
        )
        return ValidationReport(
            file_path=str(path),
            archive_id=archive_id,
            detected_format=requested_format,
            ok=False,
            byte_size=len(raw),
            row_count=0,
            expected_count=expected_count,
            checks=checks,
            metadata=metadata,
        )

    delimiter = _detect_delimiter(data_lines[0], requested_format, archive_id)
    metadata["delimiter"] = delimiter
    if archive_id == "padova-trilegal" and delimiter == "," and "," not in data_lines[0]:
        # Whitespace-separated TRILEGAL table
        header = data_lines[0].split()
        raw_rows = [line.split() for line in data_lines[1:]]
        metadata["delimiter"] = "whitespace"
    else:
        reader = csv.reader(io.StringIO("\n".join(data_lines)), delimiter=delimiter)
        parsed = list(reader)
        header = [h.strip() for h in parsed[0]]
        raw_rows = parsed[1:]

    metadata["columns"] = header
    expected_cols = len(header)
    ragged_rows = 0
    dict_rows: list[dict[str, str]] = []
    for row in raw_rows:
        if len(row) != expected_cols:
            ragged_rows += 1
        padded = row + [""] * max(0, expected_cols - len(row))
        dict_rows.append(dict(zip(header, padded[:expected_cols])))

    if ragged_rows > 0:
        hint = (
            " For ExoFOP-TESS, use `output=pipe` instead of `output=csv` to avoid unescaped commas in comments."
            if archive_id == "exofop-tess"
            else ""
        )
        checks.append(
            ValidationCheck(
                id="ragged_row_columns",
                status="error",
                message=(
                    f"Found {ragged_rows} rows whose column count differs from header ({expected_cols} columns).{hint}"
                ),
                details={"ragged_rows": ragged_rows, "expected_columns": expected_cols},
            )
        )
    else:
        checks.append(
            ValidationCheck(
                id="tabular_structure_ok",
                status="pass",
                message=f"Parsed {len(dict_rows)} rows with consistent {expected_cols}-column structure.",
            )
        )

    _check_count_and_cap_heuristics(
        actual_count=len(dict_rows),
        expected_count=expected_count,
        archive_id=archive_id,
        checks=checks,
    )

    _check_nea_table_semantics(
        columns=header,
        rows=dict_rows,
        table=table,
        archive_id=archive_id,
        checks=checks,
    )

    ok = not any(c.status == "error" for c in checks)
    return ValidationReport(
        file_path=str(path),
        archive_id=archive_id,
        detected_format="tsv" if delimiter == "\t" else "csv",
        ok=ok,
        byte_size=len(raw),
        row_count=len(dict_rows),
        expected_count=expected_count,
        checks=checks,
        metadata=metadata,
    )


def compute_fits_datasum(data: bytes) -> int:
    """Compute FITS 32-bit 1's-complement checksum (Seaman/Pence standard)."""
    pad_len = (-len(data)) % 4
    padded = data + (b"\x00" * pad_len)
    hi = 0
    lo = 0
    for i in range(0, len(padded), 4):
        hi += (padded[i] << 8) | padded[i + 1]
        lo += (padded[i + 2] << 8) | padded[i + 3]
    while True:
        hicarry = hi >> 16
        locarry = lo >> 16
        if hicarry == 0 and locarry == 0:
            break
        hi = (hi & 0xFFFF) + locarry
        lo = (lo & 0xFFFF) + hicarry
    return ((hi & 0xFFFF) << 16) | (lo & 0xFFFF)


def encode_fits_checksum(value: int) -> str:
    """Encode a 32-bit FITS complement value into a 16-character ASCII CHECKSUM."""
    complement = (~value) & 0xFFFFFFFF
    ch = [0] * 16
    for i in range(4):
        byte_val = (complement >> (24 - 8 * i)) & 0xFF
        quot = byte_val // 4 + 0x30
        rem = byte_val % 4
        vals = [quot + rem, quot, quot, quot]
        for pair_hi, pair_lo in ((0, 1), (2, 3)):
            while vals[pair_hi] in _FITS_CHECKSUM_EXCLUDE or vals[pair_lo] in _FITS_CHECKSUM_EXCLUDE:
                vals[pair_hi] += 1
                vals[pair_lo] -= 1
        for j in range(4):
            ch[4 * j + i] = vals[j]
    # Rotate right by 1 character per FITS Checksum Convention
    rotated = [ch[-1]] + ch[:-1]
    return "".join(chr(c) for c in rotated)


def _parse_fits_card(card: bytes) -> tuple[str, Any, str]:
    text = card.decode("ascii", errors="replace")
    key = text[:8].strip()
    if text[8:10] != "= ":
        return key, None, text[8:].strip()
    rest = text[10:]
    if rest.lstrip().startswith("'"):
        start = rest.index("'") + 1
        chars: list[str] = []
        idx = start
        while idx < len(rest):
            if rest[idx] == "'":
                if idx + 1 < len(rest) and rest[idx + 1] == "'":
                    chars.append("'")
                    idx += 2
                    continue
                idx += 1
                break
            chars.append(rest[idx])
            idx += 1
        comment = rest[idx:].lstrip(" /").strip()
        return key, "".join(chars).rstrip(), comment

    val_part, _, comment_part = rest.partition("/")
    token = val_part.strip()
    comment = comment_part.strip()
    if token == "T":
        return key, True, comment
    if token == "F":
        return key, False, comment
    try:
        return key, int(token), comment
    except ValueError:
        pass
    try:
        return key, float(token.replace("D", "E").replace("d", "e")), comment
    except ValueError:
        return key, token, comment


def _hdu_data_byte_size(header: dict[str, Any]) -> int:
    bitpix = int(header.get("BITPIX", 8))
    naxis = int(header.get("NAXIS", 0))
    if naxis == 0:
        return 0
    total_elements = 1
    for axis in range(1, naxis + 1):
        total_elements *= int(header.get(f"NAXIS{axis}", 0))
    pcount = int(header.get("PCOUNT", 0))
    gcount = int(header.get("GCOUNT", 1))
    return (abs(bitpix) // 8) * gcount * (total_elements + pcount)


def _parse_fits_hdus_pure_python(raw: bytes) -> list[dict[str, Any]]:
    """Parse FITS HDUs (headers, raw header/data slices, and BINTABLE metadata) in pure Python."""
    hdus: list[dict[str, Any]] = []
    offset = 0
    total_len = len(raw)

    while offset < total_len:
        header_start = offset
        cards: dict[str, Any] = {}
        found_end = False
        while offset + FITS_BLOCK_BYTES <= total_len:
            block = raw[offset : offset + FITS_BLOCK_BYTES]
            offset += FITS_BLOCK_BYTES
            for pos in range(0, FITS_BLOCK_BYTES, 80):
                card = block[pos : pos + 80]
                if card.startswith(b"END     ") or card.strip() == b"END":
                    found_end = True
                    break
                key, val, _ = _parse_fits_card(card)
                if key and key not in {"COMMENT", "HISTORY"} and val is not None:
                    cards[key] = val
            if found_end:
                break

        if not found_end:
            raise ValueError(f"HDU starting at byte {header_start} is missing an END card.")

        header_bytes = raw[header_start:offset]
        data_bytes_exact = _hdu_data_byte_size(cards)
        padded_data_len = ((data_bytes_exact + FITS_BLOCK_BYTES - 1) // FITS_BLOCK_BYTES) * FITS_BLOCK_BYTES
        if offset + padded_data_len > total_len:
            raise ValueError(
                f"HDU {cards.get('EXTNAME', 'PRIMARY')!r} truncated: expected {padded_data_len} data bytes, "
                f"only {total_len - offset} bytes remain."
            )
        data_slice = raw[offset : offset + padded_data_len]
        offset += padded_data_len

        hdus.append(
            {
                "index": len(hdus),
                "extname": str(cards.get("EXTNAME", "PRIMARY" if len(hdus) == 0 else f"HDU{len(hdus)}")),
                "xtension": str(cards.get("XTENSION", "PRIMARY")),
                "header": cards,
                "header_bytes": header_bytes,
                "data_bytes": data_slice,
                "data_bytes_exact": data_bytes_exact,
            }
        )
    return hdus


_TFORM_RE = re.compile(r"^(\d*)([LXBIJKADECMPQ])$")
_FITS_SCALAR_STRUCT = {
    "B": (1, "B"),
    "I": (2, "h"),
    "J": (4, "i"),
    "K": (8, "q"),
    "E": (4, "f"),
    "D": (8, "d"),
    "L": (1, "b"),
}


def _extract_bintable_columns_pure_python(
    header: dict[str, Any],
    data_bytes: bytes,
    wanted: set[str],
) -> tuple[int, dict[str, list[Any]]]:
    nrows = int(header.get("NAXIS2", 0))
    row_width = int(header.get("NAXIS1", 0))
    tfields = int(header.get("TFIELDS", 0))

    col_specs: list[tuple[str, int, int, str]] = []
    byte_cursor = 0
    for idx in range(1, tfields + 1):
        name = str(header.get(f"TTYPE{idx}", f"COL{idx}")).strip().upper()
        tform = str(header.get(f"TFORM{idx}", "")).strip().upper()
        match = _TFORM_RE.match(tform)
        if not match:
            return nrows, {}
        repeat = int(match.group(1)) if match.group(1) else 1
        code = match.group(2)
        if code in _FITS_SCALAR_STRUCT:
            item_size, struct_code = _FITS_SCALAR_STRUCT[code]
            width = repeat * item_size
            if name in wanted and repeat == 1:
                col_specs.append((name, byte_cursor, width, f">{struct_code}"))
            byte_cursor += width
        elif code == "A":
            byte_cursor += repeat
        elif code == "X":
            byte_cursor += (repeat + 7) // 8
        elif code == "C":
            byte_cursor += repeat * 8
        elif code == "M":
            byte_cursor += repeat * 16
        elif code == "P":
            byte_cursor += 8
        elif code == "Q":
            byte_cursor += 16

    extracted: dict[str, list[Any]] = {spec[0]: [] for spec in col_specs}
    if not col_specs or row_width <= 0:
        return nrows, extracted

    for r in range(nrows):
        row_start = r * row_width
        for name, col_off, width, fmt in col_specs:
            val = struct.unpack_from(fmt, data_bytes, row_start + col_off)[0]
            extracted[name].append(val)
    return nrows, extracted


def _summarize_spoc_lightcurve(
    nrows: int,
    columns: dict[str, list[Any]],
    checks: list[ValidationCheck],
    metadata: dict[str, Any],
) -> None:
    if "QUALITY" in columns:
        quality_vals = [int(v) for v in columns["QUALITY"]]
        clean_count = sum(1 for v in quality_vals if v == 0)
        flagged_count = len(quality_vals) - clean_count
        flag_breakdown: dict[str, int] = {}
        for bit_val, label in TESS_SPOC_QUALITY_FLAGS.items():
            hits = sum(1 for v in quality_vals if (v & bit_val) != 0)
            if hits > 0:
                flag_breakdown[f"bit_{bit_val}_{label}"] = hits
        metadata["quality_summary"] = {
            "total_cadences": len(quality_vals),
            "clean_cadences_quality_zero": clean_count,
            "flagged_cadences": flagged_count,
            "flag_breakdown": flag_breakdown,
        }
        checks.append(
            ValidationCheck(
                id="spoc_quality_summary",
                status="info",
                message=(
                    f"SPOC QUALITY summary: {clean_count}/{len(quality_vals)} cadences have QUALITY=0; "
                    f"{flagged_count} cadences carry spacecraft/pipeline flags."
                ),
                details=metadata["quality_summary"],
            )
        )

    flux_cols = [c for c in ("PDCSAP_FLUX", "SAP_FLUX", "FLUX") if c in columns]
    if flux_cols:
        nan_stats: dict[str, dict[str, int]] = {}
        for col in flux_cols:
            vals = columns[col]
            nan_count = sum(1 for v in vals if isinstance(v, float) and math.isnan(v))
            finite_count = len(vals) - nan_count
            nan_stats[col] = {
                "total": len(vals),
                "finite": finite_count,
                "nan": nan_count,
            }
        metadata["flux_nan_summary"] = nan_stats
        any_all_nan = any(stat["total"] > 0 and stat["finite"] == 0 for stat in nan_stats.values())
        if any_all_nan:
            checks.append(
                ValidationCheck(
                    id="spoc_all_flux_nan",
                    status="warn",
                    message="All flux values in at least one flux column are NaN; no finite photometry remains.",
                    details=nan_stats,
                )
            )
        else:
            checks.append(
                ValidationCheck(
                    id="spoc_nan_flux_normal",
                    status="pass",
                    message=(
                        "Flux NaN cadences are treated as normal SPOC operational/telemetry gaps "
                        "(not file corruption); filter with QUALITY bitmask and finite masking."
                    ),
                    details=nan_stats,
                )
            )


def _validate_fits(
    path: Path,
    raw: bytes,
    *,
    archive_id: str | None,
    expected_bytes: int | None,
    expected_count: int | None,
    expected_extensions: list[str] | None,
) -> ValidationReport:
    checks: list[ValidationCheck] = []
    metadata: dict[str, Any] = {}

    is_html, html_reason = _looks_like_html_error(raw[:4096])
    if is_html:
        checks.append(
            ValidationCheck(
                id="html_error_disguised_as_data",
                status="error",
                message=f"File is an HTML error page ({html_reason}) disguised as a FITS file.",
            )
        )
        return ValidationReport(
            file_path=str(path),
            archive_id=archive_id,
            detected_format="fits",
            ok=False,
            byte_size=len(raw),
            expected_count=expected_count,
            checks=checks,
            metadata=metadata,
        )

    if not raw.startswith(b"SIMPLE  ="):
        checks.append(
            ValidationCheck(
                id="fits_invalid_magic",
                status="error",
                message="File does not begin with valid FITS primary header magic bytes `SIMPLE  =`.",
            )
        )
        return ValidationReport(
            file_path=str(path),
            archive_id=archive_id,
            detected_format="fits",
            ok=False,
            byte_size=len(raw),
            expected_count=expected_count,
            checks=checks,
            metadata=metadata,
        )

    if expected_bytes is not None:
        if len(raw) != expected_bytes:
            checks.append(
                ValidationCheck(
                    id="fits_byte_size_mismatch",
                    status="error",
                    message=f"FITS byte size mismatch: got {len(raw)} bytes, expected {expected_bytes} bytes.",
                    details={"actual_bytes": len(raw), "expected_bytes": expected_bytes},
                )
            )
        else:
            checks.append(
                ValidationCheck(
                    id="fits_byte_size_match",
                    status="pass",
                    message=f"FITS byte size ({len(raw)} bytes) matches expected size.",
                )
            )

    if len(raw) % FITS_BLOCK_BYTES != 0:
        checks.append(
            ValidationCheck(
                id="fits_block_alignment_error",
                status="error",
                message=(
                    f"FITS file size ({len(raw)} bytes) is not a multiple of {FITS_BLOCK_BYTES} bytes, "
                    "indicating a truncated download."
                ),
                details={"byte_size": len(raw), "remainder": len(raw) % FITS_BLOCK_BYTES},
            )
        )
    else:
        checks.append(
            ValidationCheck(
                id="fits_block_alignment_ok",
                status="pass",
                message=f"FITS file size ({len(raw)} bytes) is aligned to 2880-byte FITS blocks.",
            )
        )

    try:
        import astropy.io.fits as astropy_fits  # type: ignore[import-not-found]
    except ImportError:
        astropy_fits = None

    metadata["fits_backend"] = "astropy+pure_python" if astropy_fits is not None else "pure_python"
    if astropy_fits is not None:
        try:
            with astropy_fits.open(io.BytesIO(raw), checksum=False) as hdul:
                metadata["astropy_hdu_names"] = [h.name for h in hdul]
        except Exception as exc:
            checks.append(
                ValidationCheck(
                    id="fits_astropy_parse_error",
                    status="error",
                    message=f"astropy.io.fits failed to open FITS stream: {exc}",
                )
            )

    try:
        hdus = _parse_fits_hdus_pure_python(raw)
    except ValueError as exc:
        checks.append(
            ValidationCheck(
                id="fits_parse_error",
                status="error",
                message=f"Malformed or truncated FITS structure: {exc}",
            )
        )
        return ValidationReport(
            file_path=str(path),
            archive_id=archive_id,
            detected_format="fits",
            ok=False,
            byte_size=len(raw),
            expected_count=expected_count,
            checks=checks,
            metadata=metadata,
        )

    extnames = [h["extname"].upper() for h in hdus]
    metadata["extensions"] = extnames
    metadata["hdu_count"] = len(hdus)

    # Check expected HDU extensions
    req_exts = [e.upper() for e in expected_extensions] if expected_extensions else None
    if req_exts is None and archive_id == "mast-tess":
        if "LIGHTCURVE" in extnames or "APERTURE" in extnames or "PIXELS" in extnames:
            req_exts = ["LIGHTCURVE", "APERTURE"] if "LIGHTCURVE" in extnames else ["PIXELS", "APERTURE"]
        else:
            req_exts = ["LIGHTCURVE", "APERTURE"]

    if req_exts is not None:
        missing = [ext for ext in req_exts if ext not in extnames]
        if missing:
            checks.append(
                ValidationCheck(
                    id="fits_missing_extensions",
                    status="warn" if expected_extensions is None else "error",
                    message=(
                        f"Missing expected FITS HDU extension(s): {', '.join(missing)}. "
                        f"Present extensions: {', '.join(extnames)}."
                    ),
                    details={"missing": missing, "present": extnames},
                )
            )
        else:
            checks.append(
                ValidationCheck(
                    id="fits_expected_extensions_ok",
                    status="pass",
                    message=f"Verified expected FITS HDU extensions: {', '.join(req_exts)}.",
                )
            )

    # Verify CHECKSUM / DATASUM headers across HDUs
    checksum_summary: list[dict[str, Any]] = []
    missing_checksum_hdus: list[str] = []
    for hdu in hdus:
        hdr = hdu["header"]
        extname = hdu["extname"]
        has_checksum = "CHECKSUM" in hdr
        has_datasum = "DATASUM" in hdr
        entry: dict[str, Any] = {
            "extname": extname,
            "has_checksum": has_checksum,
            "has_datasum": has_datasum,
        }
        if not has_checksum or not has_datasum:
            missing_checksum_hdus.append(extname)
        if has_datasum:
            raw_ds = str(hdr["DATASUM"]).strip()
            try:
                recorded_ds = int(raw_ds)
                computed_ds = compute_fits_datasum(hdu["data_bytes"])
                entry["datasum_valid"] = recorded_ds == computed_ds
                if recorded_ds != computed_ds:
                    checks.append(
                        ValidationCheck(
                            id="fits_datasum_mismatch",
                            status="error",
                            message=(
                                f"HDU `{extname}` DATASUM mismatch: header={recorded_ds}, "
                                f"computed={computed_ds} (corrupted data block)."
                            ),
                            details={"extname": extname, "recorded": recorded_ds, "computed": computed_ds},
                        )
                    )
            except ValueError:
                entry["datasum_valid"] = False
                checks.append(
                    ValidationCheck(
                        id="fits_datasum_invalid_format",
                        status="warn",
                        message=f"HDU `{extname}` DATASUM value {raw_ds!r} is not a base-10 unsigned integer.",
                    )
                )
        if has_checksum:
            hdu_sum = compute_fits_datasum(hdu["header_bytes"] + hdu["data_bytes"])
            # Under the Seaman FITS checksum convention, the 1's-complement sum of a valid HDU is 0xFFFFFFFF (or 0)
            entry["checksum_valid"] = hdu_sum in {0, 0xFFFFFFFF}
            if not entry["checksum_valid"]:
                checks.append(
                    ValidationCheck(
                        id="fits_checksum_mismatch",
                        status="error",
                        message=(
                            f"HDU `{extname}` CHECKSUM verification failed (HDU 1's-complement sum=0x{hdu_sum:08X}, "
                            "expected 0xFFFFFFFF)."
                        ),
                        details={"extname": extname, "hdu_sum_hex": f"0x{hdu_sum:08X}"},
                    )
                )
        checksum_summary.append(entry)

    metadata["checksums"] = checksum_summary
    if missing_checksum_hdus:
        checks.append(
            ValidationCheck(
                id="fits_missing_checksum_headers",
                status="warn",
                message=(
                    f"HDU(s) missing CHECKSUM/DATASUM integrity headers: {', '.join(missing_checksum_hdus)}."
                ),
                details={"hdus": missing_checksum_hdus},
            )
        )
    elif not any(c.id in {"fits_datasum_mismatch", "fits_checksum_mismatch"} for c in checks):
        checks.append(
            ValidationCheck(
                id="fits_checksums_verified",
                status="pass",
                message="All FITS HDUs contain valid CHECKSUM and DATASUM headers.",
            )
        )

    # Time-system inspection (prefer LIGHTCURVE/PIXELS header, fall back to PRIMARY)
    time_hdr: dict[str, Any] = {}
    for candidate in ("LIGHTCURVE", "PIXELS", "TARGETTABLES", "PRIMARY"):
        for hdu in hdus:
            if hdu["extname"].upper() == candidate:
                for key in ("TIMESYS", "TIMEREF", "BJDREFI", "BJDREFF", "TIMEUNIT", "CROWDSAP", "FLFRCSAP"):
                    if key in hdu["header"] and key not in time_hdr:
                        time_hdr[key] = hdu["header"][key]

    metadata["time_headers"] = time_hdr
    timesys = str(time_hdr.get("TIMESYS", "")).strip().upper()
    timeref = str(time_hdr.get("TIMEREF", "")).strip().upper()
    bjdrefi = time_hdr.get("BJDREFI")
    bjdreff = time_hdr.get("BJDREFF", 0.0)

    if not timesys:
        checks.append(
            ValidationCheck(
                id="fits_missing_timesys",
                status="warn",
                message=(
                    "FITS header lacks `TIMESYS` keyword. Verify whether timestamps are UTC or TDB "
                    f"(TDB - UTC = {TDB_MINUS_UTC_SECONDS_POST_2017} s since 2017-01-01)."
                ),
            )
        )
    elif timesys == "UTC":
        checks.append(
            ValidationCheck(
                id="fits_time_utc_tdb_gap",
                status="warn",
                message=(
                    f"FITS header reports `TIMESYS='UTC'`. Convert timestamps to `BJD_TDB` before joint "
                    f"transit/ephemeris fitting; TDB leads UTC by {TDB_MINUS_UTC_SECONDS_POST_2017} s since 2017-01-01."
                ),
                details={"timesys": timesys, "tdb_minus_utc_sec": TDB_MINUS_UTC_SECONDS_POST_2017},
            )
        )
    elif timesys == "TDB":
        checks.append(
            ValidationCheck(
                id="fits_timesys_tdb_ok",
                status="pass",
                message=f"FITS time scale is `TDB` (TIMEREF={timeref or 'unspecified'}).",
                details={"timesys": timesys, "timeref": timeref},
            )
        )
    else:
        checks.append(
            ValidationCheck(
                id="fits_timesys_other",
                status="info",
                message=f"FITS time scale is `{timesys}`; verify conversion to BJD_TDB before multi-mission fits.",
                details={"timesys": timesys, "timeref": timeref},
            )
        )

    if bjdrefi is not None:
        try:
            ref_total = float(bjdrefi) + float(bjdreff or 0.0)
        except (TypeError, ValueError):
            ref_total = None
        if ref_total is not None:
            if abs(ref_total - BTJD_OFFSET_DAYS) < 1e-6:
                checks.append(
                    ValidationCheck(
                        id="fits_btjd_offset",
                        status="info",
                        message="Detected TESS BTJD epoch offset (`BJDREFI=2457000`): add 2457000.0 to obtain full BJD_TDB.",
                        details={"epoch_system": "BTJD", "offset_days": BTJD_OFFSET_DAYS},
                    )
                )
            elif abs(ref_total - BKJD_OFFSET_DAYS) < 1e-6:
                checks.append(
                    ValidationCheck(
                        id="fits_bkjd_offset",
                        status="info",
                        message="Detected Kepler/K2 BKJD epoch offset (`BJDREFI=2454833`): add 2454833.0 to obtain full BJD_TDB.",
                        details={"epoch_system": "BKJD", "offset_days": BKJD_OFFSET_DAYS},
                    )
                )
            else:
                checks.append(
                    ValidationCheck(
                        id="fits_custom_bjdref",
                        status="info",
                        message=f"Detected custom BJD reference offset BJDREFI+BJDREFF = {ref_total}.",
                        details={"offset_days": ref_total},
                    )
                )

    if "CROWDSAP" in time_hdr:
        checks.append(
            ValidationCheck(
                id="fits_crowdsap_note",
                status="info",
                message=(
                    f"Header reports CROWDSAP={time_hdr['CROWDSAP']}. `PDCSAP_FLUX` already includes crowding "
                    "correction; do not divide PDCSAP_FLUX by CROWDSAP again."
                ),
                details={"crowdsap": time_hdr["CROWDSAP"], "flfrcsap": time_hdr.get("FLFRCSAP")},
            )
        )

    # Extract LIGHTCURVE BINTABLE QUALITY & NaN flux summary
    row_count: int | None = None
    lc_hdu = next((h for h in hdus if h["extname"].upper() == "LIGHTCURVE"), None)
    if lc_hdu is not None and lc_hdu["xtension"].upper() == "BINTABLE":
        wanted = {"TIME", "SAP_FLUX", "PDCSAP_FLUX", "FLUX", "QUALITY"}
        nrows, cols = _extract_bintable_columns_pure_python(
            lc_hdu["header"],
            lc_hdu["data_bytes"],
            wanted,
        )
        row_count = nrows
        _summarize_spoc_lightcurve(nrows, cols, checks, metadata)
        if expected_count is not None:
            _check_count_and_cap_heuristics(
                actual_count=nrows,
                expected_count=expected_count,
                archive_id=archive_id,
                checks=checks,
            )

    ok = not any(c.status == "error" for c in checks)
    return ValidationReport(
        file_path=str(path),
        archive_id=archive_id,
        detected_format="fits",
        ok=ok,
        byte_size=len(raw),
        row_count=row_count,
        expected_count=expected_count,
        checks=checks,
        metadata=metadata,
    )


def validate_file(
    file_path: str | Path,
    *,
    archive_id: str | None = None,
    expected_count: int | None = None,
    expected_bytes: int | None = None,
    table: str | None = None,
    file_format: str = "auto",
    expected_extensions: list[str] | None = None,
) -> ValidationReport:
    """Validate a downloaded archive file (VOTable, CSV/TSV/PSV, or FITS)."""
    path = Path(file_path)
    if not path.is_file():
        return ValidationReport(
            file_path=str(path),
            archive_id=archive_id,
            detected_format=file_format,
            ok=False,
            byte_size=0,
            expected_count=expected_count,
            checks=[
                ValidationCheck(
                    id="file_not_found",
                    status="error",
                    message=f"File does not exist: {path}",
                )
            ],
        )

    raw = path.read_bytes()
    fmt = file_format.lower()
    if fmt == "auto":
        fmt = detect_file_format(path, raw[:4096])

    if fmt == "html":
        _, reason = _looks_like_html_error(raw[:4096])
        return ValidationReport(
            file_path=str(path),
            archive_id=archive_id,
            detected_format="html",
            ok=False,
            byte_size=len(raw),
            expected_count=expected_count,
            checks=[
                ValidationCheck(
                    id="html_error_disguised_as_data",
                    status="error",
                    message=f"Downloaded file is an HTML error page ({reason or 'HTML document'}), not scientific data.",
                )
            ],
        )
    if fmt == "votable":
        return _validate_votable(
            path,
            raw,
            archive_id=archive_id,
            expected_count=expected_count,
            table=table,
        )
    if fmt in {"csv", "tsv", "psv"}:
        return _validate_delimited(
            path,
            raw,
            requested_format=fmt,
            archive_id=archive_id,
            expected_count=expected_count,
            table=table,
        )
    if fmt == "fits":
        return _validate_fits(
            path,
            raw,
            archive_id=archive_id,
            expected_bytes=expected_bytes,
            expected_count=expected_count,
            expected_extensions=expected_extensions,
        )

    raise ValueError(f"Unsupported file_format {file_format!r}. Use auto, votable, csv, tsv, or fits.")


def get_validator_spec() -> dict[str, Any]:
    """Return the machine-readable specification of all validator rules and constants."""
    return {
        "schema_version": "1.0.0",
        "supported_formats": ["auto", "votable", "csv", "tsv", "fits"],
        "severity_levels": ["pass", "info", "warn", "error"],
        "time_constants": {
            "tdb_minus_utc_seconds_post_2017": TDB_MINUS_UTC_SECONDS_POST_2017,
            "btjd_offset_days": BTJD_OFFSET_DAYS,
            "bkjd_offset_days": BKJD_OFFSET_DAYS,
            "note": "TDB leads UTC by 69.184 s since 2017-01-01 (37 leap seconds + 32.184 s).",
        },
        "tess_spoc_quality_flags": {
            str(bit): desc for bit, desc in TESS_SPOC_QUALITY_FLAGS.items()
        },
        "checks": [
            {
                "id": "html_error_disguised_as_data",
                "formats": ["votable", "csv", "tsv", "fits"],
                "severity": "error",
                "description": "Catches HTML gateway/proxy error pages (502/503/504/429/403 or DOCTYPE html) saved into data files.",
            },
            {
                "id": "votable_query_overflow",
                "formats": ["votable"],
                "severity": "error",
                "description": "Fails when VOTable XML contains <INFO name='QUERY_STATUS' value='OVERFLOW'/>.",
            },
            {
                "id": "votable_query_error",
                "formats": ["votable"],
                "severity": "error",
                "description": "Fails when VOTable XML contains <INFO name='QUERY_STATUS' value='ERROR'/>.",
            },
            {
                "id": "row_count_mismatch",
                "formats": ["votable", "csv", "tsv", "fits"],
                "severity": "error",
                "description": "Fails when actual parsed row count differs from the --expected-count preflight COUNT(*) value.",
            },
            {
                "id": "silent_50_row_cap_suspect",
                "formats": ["votable", "csv", "tsv"],
                "severity": "warn",
                "description": "Warns when CDS VizieR or ESA Gaia returns exactly 50 rows without expected_count=50.",
            },
            {
                "id": "nea_ps_duplicate_planets",
                "formats": ["votable", "csv", "tsv"],
                "severity": "error",
                "description": "Fails when NASA Exoplanet Archive `ps` downloads contain duplicate `pl_name` rows from missing `WHERE default_flag = 1`.",
            },
            {
                "id": "nea_pscomppars_mixed_references",
                "formats": ["votable", "csv", "tsv"],
                "severity": "warn",
                "description": "Warns that `pscomppars` mixes heterogeneous references per row and is not physically self-consistent.",
            },
            {
                "id": "fits_block_alignment_error",
                "formats": ["fits"],
                "severity": "error",
                "description": "Fails when FITS file byte length is not a multiple of 2880 bytes.",
            },
            {
                "id": "fits_byte_size_mismatch",
                "formats": ["fits"],
                "severity": "error",
                "description": "Fails when FITS file byte length differs from --expected-bytes.",
            },
            {
                "id": "fits_datasum_mismatch",
                "formats": ["fits"],
                "severity": "error",
                "description": "Verifies Seaman 32-bit 1's-complement DATASUM against each HDU's data block.",
            },
            {
                "id": "fits_checksum_mismatch",
                "formats": ["fits"],
                "severity": "error",
                "description": "Verifies Seaman 16-character CHECKSUM across each complete FITS HDU.",
            },
            {
                "id": "fits_time_utc_tdb_gap",
                "formats": ["fits"],
                "severity": "warn",
                "description": "Flags TIMESYS='UTC' and reminds callers of the 69.184 s UTC-to-TDB offset.",
            },
            {
                "id": "spoc_nan_flux_normal",
                "formats": ["fits"],
                "severity": "pass",
                "description": "Explicitly treats SPOC NaN flux cadences as normal operational gaps rather than corruption.",
            },
            {
                "id": "spoc_quality_summary",
                "formats": ["fits"],
                "severity": "info",
                "description": "Decodes TESS SPOC QUALITY bitmask flags across LIGHTCURVE cadences.",
            },
        ],
        "cli_examples": [
            "exocommons validate result.vot --archive nasa-exoplanet-archive --expected-count 5800",
            "exocommons validate nea_ps.csv --archive nasa-exoplanet-archive --table ps --expected-count 5800",
            "exocommons validate tess_lc.fits --archive mast-tess --expected-bytes 576000",
        ],
    }
