"""Tests for VOTable, CSV/TSV/PSV, and FITS protocol-level validation."""

from __future__ import annotations

import math
import struct
from pathlib import Path

from exocommons_archive.validator import (
    FITS_BLOCK_BYTES,
    compute_fits_datasum,
    encode_fits_checksum,
    validate_file,
)


def _format_fits_card(key: str, value: object, comment: str = "") -> bytes:
    k = key.ljust(8)[:8]
    if isinstance(value, bool):
        val_str = f"{'T' if value else 'F':>20s}"
    elif isinstance(value, int):
        val_str = f"{value:>20d}"
    elif isinstance(value, float):
        val_str = f"{value:>20.6f}"
    else:
        s = str(value).replace("'", "''")
        val_str = f"'{s:<8s}'" if len(s) < 8 else f"'{s}'"
    card = f"{k}= {val_str}"
    if comment:
        card = f"{card} / {comment}"
    return card.ljust(80)[:80].encode("ascii")


def _pad_fits_block(data: bytes, fill: bytes) -> bytes:
    rem = len(data) % FITS_BLOCK_BYTES
    if rem == 0 and len(data) > 0:
        return data
    pad_len = FITS_BLOCK_BYTES - rem if rem else FITS_BLOCK_BYTES
    return data + (fill * pad_len)


def _finalize_hdu_with_checksums(cards: list[bytes], raw_data: bytes, add_checksums: bool = True) -> bytes:
    padded_data = b"" if len(raw_data) == 0 else _pad_fits_block(raw_data, b"\x00")
    all_cards = list(cards)
    if add_checksums:
        datasum = compute_fits_datasum(padded_data)
        all_cards.append(_format_fits_card("DATASUM", str(datasum), "data unit checksum"))
        all_cards.append(_format_fits_card("CHECKSUM", "0000000000000000", "HDU checksum"))
    all_cards.append(b"END".ljust(80))
    header_bytes = _pad_fits_block(b"".join(all_cards), b" ")
    if add_checksums:
        hdu_sum = compute_fits_datasum(header_bytes + padded_data)
        encoded = encode_fits_checksum(hdu_sum).encode("ascii")
        header_bytes = header_bytes.replace(b"'0000000000000000'", b"'" + encoded + b"'", 1)
    return header_bytes + padded_data


def _build_synthetic_tess_fits(
    *,
    timesys: str = "TDB",
    bjdrefi: int = 2457000,
    include_aperture: bool = True,
    add_checksums: bool = True,
    corrupt_data_byte: bool = False,
) -> bytes:
    # Primary HDU (no data)
    primary_cards = [
        _format_fits_card("SIMPLE", True, "conforms to FITS standard"),
        _format_fits_card("BITPIX", 8, "array data type"),
        _format_fits_card("NAXIS", 0, "number of array dimensions"),
        _format_fits_card("EXTEND", True, "file may contain extensions"),
        _format_fits_card("TELESCOP", "TESS", "telescope"),
        _format_fits_card("TIMESYS", timesys, "time scale"),
    ]
    primary_hdu = _finalize_hdu_with_checksums(primary_cards, b"", add_checksums=add_checksums)

    # LIGHTCURVE BINTABLE HDU: TIME (D, 8B), SAP_FLUX (E, 4B), PDCSAP_FLUX (E, 4B), QUALITY (J, 4B) -> 20B/row
    rows = [
        (1325.10, 1000.0, 1001.5, 0),
        (1325.12, float("nan"), float("nan"), 32),  # Normal SPOC momentum-dump NaN cadence
        (1325.14, 999.2, 1000.8, 0),
        (1325.16, 1002.1, 1001.9, 2048),  # Straylight flagged
        (1325.18, 1000.4, 1000.2, 0),
    ]
    table_bytes = b"".join(struct.pack(">dffI", t, sap, pdc, q) for t, sap, pdc, q in rows)
    lc_cards = [
        _format_fits_card("XTENSION", "BINTABLE", "binary table extension"),
        _format_fits_card("BITPIX", 8, "8-bit bytes"),
        _format_fits_card("NAXIS", 2, "2-dimensional binary table"),
        _format_fits_card("NAXIS1", 20, "width of table in bytes"),
        _format_fits_card("NAXIS2", len(rows), "number of rows in table"),
        _format_fits_card("PCOUNT", 0, "size of special data area"),
        _format_fits_card("GCOUNT", 1, "one data group"),
        _format_fits_card("TFIELDS", 4, "number of fields"),
        _format_fits_card("EXTNAME", "LIGHTCURVE", "extension name"),
        _format_fits_card("TTYPE1", "TIME", "column 1"),
        _format_fits_card("TFORM1", "D", "double"),
        _format_fits_card("TTYPE2", "SAP_FLUX", "column 2"),
        _format_fits_card("TFORM2", "E", "float32"),
        _format_fits_card("TTYPE3", "PDCSAP_FLUX", "column 3"),
        _format_fits_card("TFORM3", "E", "float32"),
        _format_fits_card("TTYPE4", "QUALITY", "column 4"),
        _format_fits_card("TFORM4", "J", "int32"),
        _format_fits_card("TIMESYS", timesys, "time system"),
        _format_fits_card("TIMEREF", "SOLARSYSTEM", "barycentric correction"),
        _format_fits_card("BJDREFI", bjdrefi, "integer BJD offset"),
        _format_fits_card("BJDREFF", 0.0, "fractional BJD offset"),
        _format_fits_card("TIMEUNIT", "d", "time unit"),
        _format_fits_card("CROWDSAP", 0.87, "ratio of target flux to total flux in aperture"),
        _format_fits_card("FLFRCSAP", 0.92, "fraction of target flux inside aperture"),
    ]
    lc_hdu = _finalize_hdu_with_checksums(lc_cards, table_bytes, add_checksums=add_checksums)
    if corrupt_data_byte:
        buf = bytearray(lc_hdu)
        # Flip one bit in the binary table data block (after the 2880-byte header)
        buf[FITS_BLOCK_BYTES + 10] ^= 0xFF
        lc_hdu = bytes(buf)

    parts = [primary_hdu, lc_hdu]
    if include_aperture:
        ap_data = struct.pack(">4i", 1, 3, 3, 1)
        ap_cards = [
            _format_fits_card("XTENSION", "IMAGE", "image extension"),
            _format_fits_card("BITPIX", 32, "32-bit int"),
            _format_fits_card("NAXIS", 2, "2D aperture mask"),
            _format_fits_card("NAXIS1", 2, "width"),
            _format_fits_card("NAXIS2", 2, "height"),
            _format_fits_card("PCOUNT", 0, "pcount"),
            _format_fits_card("GCOUNT", 1, "gcount"),
            _format_fits_card("EXTNAME", "APERTURE", "aperture mask"),
        ]
        parts.append(_finalize_hdu_with_checksums(ap_cards, ap_data, add_checksums=add_checksums))

    return b"".join(parts)


def test_votable_valid_and_overflow_and_count_mismatch(tmp_path: Path) -> None:
    valid_vot = tmp_path / "valid.vot"
    valid_vot.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
  <RESOURCE type="results">
    <INFO name="QUERY_STATUS" value="OK"/>
    <TABLE>
      <FIELD name="pl_name" datatype="char" arraysize="*"/>
      <FIELD name="default_flag" datatype="int"/>
      <DATA>
        <TABLEDATA>
          <TR><TD>HD 209458 b</TD><TD>1</TD></TR>
          <TR><TD>WASP-12 b</TD><TD>1</TD></TR>
        </TABLEDATA>
      </DATA>
    </TABLE>
  </RESOURCE>
</VOTABLE>
""",
        encoding="utf-8",
    )
    ok_report = validate_file(
        valid_vot,
        archive_id="nasa-exoplanet-archive",
        expected_count=2,
        table="ps",
    )
    assert ok_report.ok is True
    assert ok_report.row_count == 2
    assert any(c.id == "votable_query_status_ok" for c in ok_report.checks)
    assert any(c.id == "row_count_match" for c in ok_report.checks)

    mismatch_report = validate_file(
        valid_vot,
        archive_id="nasa-exoplanet-archive",
        expected_count=10,
    )
    assert mismatch_report.ok is False
    assert any(c.id == "row_count_mismatch" and c.status == "error" for c in mismatch_report.checks)

    overflow_vot = tmp_path / "overflow.vot"
    overflow_vot.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
  <RESOURCE type="results">
    <TABLE>
      <FIELD name="source_id" datatype="long"/>
      <DATA>
        <TABLEDATA>
          <TR><TD>1001</TD></TR>
        </TABLEDATA>
      </DATA>
    </TABLE>
    <INFO name="QUERY_STATUS" value="OVERFLOW">Truncated at 50000 rows</INFO>
  </RESOURCE>
</VOTABLE>
""",
        encoding="utf-8",
    )
    overflow_report = validate_file(overflow_vot, archive_id="gaia-tap")
    assert overflow_report.ok is False
    assert any(c.id == "votable_query_overflow" and c.status == "error" for c in overflow_report.checks)


def test_html_error_disguised_as_csv_and_fits(tmp_path: Path) -> None:
    html_csv = tmp_path / "result.csv"
    html_csv.write_text(
        "<!DOCTYPE html><html><head><title>502 Bad Gateway</title></head>"
        "<body><h1>502 Bad Gateway</h1></body></html>",
        encoding="utf-8",
    )
    rep_csv = validate_file(html_csv, archive_id="nasa-exoplanet-archive")
    assert rep_csv.ok is False
    assert any(c.id == "html_error_disguised_as_data" for c in rep_csv.checks)

    html_fits = tmp_path / "cutout.fits"
    html_fits.write_text(
        "<html><body><h1>504 Gateway Timeout</h1></body></html>",
        encoding="utf-8",
    )
    rep_fits = validate_file(html_fits, archive_id="mast-tess", file_format="fits")
    assert rep_fits.ok is False
    assert any(c.id == "html_error_disguised_as_data" for c in rep_fits.checks)


def test_nea_ps_duplicate_planet_trap_and_pscomppars_warning(tmp_path: Path) -> None:
    dup_csv = tmp_path / "nea_ps_bad.csv"
    dup_csv.write_text(
        "# NASA Exoplanet Archive export\n"
        "pl_name,hostname,default_flag,pl_orbper\n"
        "HD 209458 b,HD 209458,1,3.52474859\n"
        "HD 209458 b,HD 209458,0,3.52475\n"
        "WASP-12 b,WASP-12,1,1.09142\n",
        encoding="utf-8",
    )
    bad_rep = validate_file(dup_csv, archive_id="nasa-exoplanet-archive", table="ps")
    assert bad_rep.ok is False
    assert any(c.id == "nea_ps_duplicate_planets" and c.status == "error" for c in bad_rep.checks)

    comp_csv = tmp_path / "nea_comp.csv"
    comp_csv.write_text(
        "pl_name,hostname,pl_rade,pl_bmasse\n"
        "HD 209458 b,HD 209458,15.2,220.0\n",
        encoding="utf-8",
    )
    comp_rep = validate_file(comp_csv, archive_id="nasa-exoplanet-archive", table="pscomppars", expected_count=1)
    assert comp_rep.ok is True
    assert any(c.id == "nea_pscomppars_mixed_references" and c.status == "warn" for c in comp_rep.checks)


def test_vizier_silent_50_row_cap_and_exofop_pipe(tmp_path: Path) -> None:
    viz_csv = tmp_path / "vizier50.csv"
    lines = ["TIC,Tmag"] + [f"{1000 + i},10.1" for i in range(50)]
    viz_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    viz_rep = validate_file(viz_csv, archive_id="cds-vizier")
    assert viz_rep.ok is True
    assert any(c.id == "silent_50_row_cap_suspect" and c.status == "warn" for c in viz_rep.checks)

    exofop_psv = tmp_path / "tois.psv"
    exofop_psv.write_text(
        "TIC ID|TOI|TFOPWG Disposition|Comments\n"
        "261136679|101.01|CP|Confirmed, bright host, SG1 cleared\n",
        encoding="utf-8",
    )
    exo_rep = validate_file(exofop_psv, archive_id="exofop-tess", expected_count=1)
    assert exo_rep.ok is True
    assert exo_rep.metadata["delimiter"] == "|"


def test_fits_valid_spoc_with_nan_flux_and_quality_and_checksums(tmp_path: Path) -> None:
    fits_bytes = _build_synthetic_tess_fits(timesys="TDB", bjdrefi=2457000)
    fits_path = tmp_path / "tess_spoc_lc.fits"
    fits_path.write_bytes(fits_bytes)

    report = validate_file(
        fits_path,
        archive_id="mast-tess",
        expected_bytes=len(fits_bytes),
        expected_count=5,
    )
    assert report.ok is True
    assert report.row_count == 5
    check_ids = {c.id for c in report.checks}
    assert "fits_byte_size_match" in check_ids
    assert "fits_block_alignment_ok" in check_ids
    assert "fits_expected_extensions_ok" in check_ids
    assert "fits_checksums_verified" in check_ids
    assert "fits_timesys_tdb_ok" in check_ids
    assert "fits_btjd_offset" in check_ids
    assert "fits_crowdsap_note" in check_ids
    assert "spoc_nan_flux_normal" in check_ids
    assert "spoc_quality_summary" in check_ids

    q_summary = report.metadata["quality_summary"]
    assert q_summary["total_cadences"] == 5
    assert q_summary["clean_cadences_quality_zero"] == 3
    assert q_summary["flagged_cadences"] == 2
    assert q_summary["flag_breakdown"]["bit_32_Desaturation Event (Momentum Dump)"] == 1
    assert q_summary["flag_breakdown"]["bit_2048_Straylight"] == 1
    assert report.metadata["flux_nan_summary"]["PDCSAP_FLUX"]["nan"] == 1


def test_fits_utc_warning_bkjd_corrupt_checksum_and_truncation(tmp_path: Path) -> None:
    utc_fits = tmp_path / "kepler_utc.fits"
    utc_fits.write_bytes(_build_synthetic_tess_fits(timesys="UTC", bjdrefi=2454833, add_checksums=False))
    utc_rep = validate_file(utc_fits, archive_id="mast-tess")
    assert utc_rep.ok is True
    check_ids = {c.id for c in utc_rep.checks}
    assert "fits_time_utc_tdb_gap" in check_ids
    assert "fits_bkjd_offset" in check_ids
    assert "fits_missing_checksum_headers" in check_ids

    corrupt_fits = tmp_path / "corrupt.fits"
    corrupt_fits.write_bytes(_build_synthetic_tess_fits(corrupt_data_byte=True))
    corrupt_rep = validate_file(corrupt_fits, archive_id="mast-tess")
    assert corrupt_rep.ok is False
    corrupt_ids = {c.id for c in corrupt_rep.checks}
    assert "fits_datasum_mismatch" in corrupt_ids
    assert "fits_checksum_mismatch" in corrupt_ids

    truncated_fits = tmp_path / "truncated.fits"
    full = _build_synthetic_tess_fits()
    truncated_fits.write_bytes(full[:-123])
    trunc_rep = validate_file(truncated_fits, archive_id="mast-tess", expected_bytes=len(full))
    assert trunc_rep.ok is False
    trunc_ids = {c.id for c in trunc_rep.checks}
    assert "fits_byte_size_mismatch" in trunc_ids
    assert "fits_block_alignment_error" in trunc_ids
    assert "fits_parse_error" in trunc_ids


def test_seaman_fits_checksum_roundtrip_fuzz() -> None:
    """Verify Seaman 16-char CHECKSUM yields exact 0xFFFFFFFF 1's-complement HDU sum."""
    import random

    rng = random.Random(2026)
    for _ in range(100):
        payload = rng.randbytes(64)
        cards = [
            _format_fits_card("SIMPLE", True),
            _format_fits_card("BITPIX", 8),
            _format_fits_card("NAXIS", 1),
            _format_fits_card("NAXIS1", len(payload)),
        ]
        hdu = _finalize_hdu_with_checksums(cards, payload, add_checksums=True)
        assert compute_fits_datasum(hdu) == 0xFFFFFFFF


def test_additional_protocol_edge_cases(tmp_path: Path) -> None:
    # VOTable QUERY_STATUS=ERROR
    err_vot = tmp_path / "error.vot"
    err_vot.write_text(
        '<VOTABLE version="1.3"><RESOURCE type="results">'
        '<INFO name="QUERY_STATUS" value="ERROR">Syntax error near FORM</INFO>'
        "</RESOURCE></VOTABLE>",
        encoding="utf-8",
    )
    err_rep = validate_file(err_vot, archive_id="nasa-exoplanet-archive")
    assert err_rep.ok is False
    assert any(c.id == "votable_query_error" for c in err_rep.checks)

    # Truncated XML VOTable
    trunc_vot = tmp_path / "trunc.vot"
    trunc_vot.write_text('<VOTABLE version="1.3"><RESOURCE><TABLE><DATA><TABLEDATA><TR><TD>1', encoding="utf-8")
    trunc_vot_rep = validate_file(trunc_vot, archive_id="cds-simbad")
    assert trunc_vot_rep.ok is False
    assert any(c.id == "votable_xml_parse_error" for c in trunc_vot_rep.checks)

    # Ragged ExoFOP CSV with unescaped comma in Comments
    ragged_csv = tmp_path / "exofop_bad.csv"
    ragged_csv.write_text(
        "TIC ID,TOI,Comments\n"
        "261136679,101.01,Confirmed, extra unquoted comma\n",
        encoding="utf-8",
    )
    rag_rep = validate_file(ragged_csv, archive_id="exofop-tess")
    assert rag_rep.ok is False
    assert any(c.id == "ragged_row_columns" for c in rag_rep.checks)

    # NASA Exoplanet Archive ps with pl_tranmid missing pl_tranmid_systemref
    time_csv = tmp_path / "nea_time.csv"
    time_csv.write_text(
        "pl_name,default_flag,pl_tranmid\n"
        "HD 209458 b,1,2452826.62928\n",
        encoding="utf-8",
    )
    time_rep = validate_file(time_csv, archive_id="nasa-exoplanet-archive", table="ps")
    assert time_rep.ok is True
    assert any(c.id == "nea_mixed_time_systemref" and c.status == "warn" for c in time_rep.checks)

    # Padova TRILEGAL normal vs missing termination sentinel
    tri_ok = tmp_path / "trilegal_ok.dat"
    tri_ok.write_text(
        "#Gc logAge [M/H] m_ini\n"
        "Gc logAge MH m_ini\n"
        "1 9.5 -0.1 0.85\n"
        "#TRILEGAL normally terminated\n",
        encoding="utf-8",
    )
    tri_ok_rep = validate_file(tri_ok, archive_id="padova-trilegal", expected_count=1)
    assert tri_ok_rep.ok is True
    assert any(c.id == "trilegal_normal_termination" for c in tri_ok_rep.checks)

    tri_warn = tmp_path / "trilegal_trunc.dat"
    tri_warn.write_text("Gc logAge MH m_ini\n1 9.5 -0.1 0.85\n", encoding="utf-8")
    tri_warn_rep = validate_file(tri_warn, archive_id="padova-trilegal")
    assert tri_warn_rep.ok is True
    assert any(c.id == "trilegal_missing_termination_marker" and c.status == "warn" for c in tri_warn_rep.checks)

    # Missing APERTURE extension in TESS FITS
    no_ap = tmp_path / "no_aperture.fits"
    no_ap.write_bytes(_build_synthetic_tess_fits(include_aperture=False))
    no_ap_rep = validate_file(no_ap, archive_id="mast-tess")
    assert no_ap_rep.ok is True
    assert any(c.id == "fits_missing_extensions" and c.status == "warn" for c in no_ap_rep.checks)

    # Missing file
    missing_rep = validate_file(tmp_path / "does_not_exist.csv", archive_id="gaia-tap")
    assert missing_rep.ok is False
    assert any(c.id == "file_not_found" for c in missing_rep.checks)

