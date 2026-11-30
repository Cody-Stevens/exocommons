"""Tests for client-side pacing, backoff, pagination, provenance receipts, and CLI."""

from __future__ import annotations

import json
import random
import urllib.error
from email.message import Message
from pathlib import Path

import pytest

from exocommons_archive import cli
from exocommons_archive.pacing import (
    ArchivePacer,
    TokenBucket,
    build_count_query,
    build_keyrange_query,
    compute_backoff_delay,
)
from exocommons_archive.provenance import generate_receipt


class _FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, dt: float) -> None:
        self.sleeps.append(dt)
        self.now += dt


def test_token_bucket_paces_burst_and_sustained_calls() -> None:
    clock = _FakeClock()
    bucket = TokenBucket(rate_per_second=2.0, capacity=2, clock=clock.time, sleep_fn=clock.sleep)
    assert bucket.acquire() == 0.0
    assert bucket.acquire() == 0.0
    waited = bucket.acquire()
    assert pytest.approx(waited, abs=1e-6) == 0.5
    assert clock.sleeps == [pytest.approx(0.5, abs=1e-6)]


def test_backoff_exponential_growth_and_retry_with_failover() -> None:
    rng = random.Random(42)
    d0 = compute_backoff_delay(0, base_seconds=2.0, max_seconds=30.0, jitter_ratio=0.2, rng=rng)
    d1 = compute_backoff_delay(1, base_seconds=2.0, max_seconds=30.0, jitter_ratio=0.2, rng=rng)
    d5 = compute_backoff_delay(5, base_seconds=2.0, max_seconds=30.0, jitter_ratio=0.0)
    assert 1.6 <= d0 <= 2.4
    assert 3.2 <= d1 <= 4.8
    assert d5 == 30.0

    clock = _FakeClock()
    pacer = ArchivePacer(
        "cds-simbad",
        clock=clock.time,
        sleep_fn=clock.sleep,
        rng=random.Random(7),
    )

    attempts = {"n": 0}

    def flaky_call() -> str:
        attempts["n"] += 1
        if attempts["n"] == 1:
            hdrs = Message()
            hdrs["Retry-After"] = "5"
            raise urllib.error.HTTPError("https://simbad.cds.unistra.fr", 429, "Too Many Requests", hdrs, None)
        if attempts["n"] == 2:
            raise urllib.error.HTTPError("https://simbad.cds.unistra.fr", 503, "Service Unavailable", Message(), None)
        return "ok"

    result = pacer.execute_with_retry(flaky_call, max_retries=3)
    assert result == "ok"
    assert attempts["n"] == 3
    # First retry must honor Retry-After >= 5.0 seconds
    assert clock.sleeps[0] >= 5.0

    # Mirror failover from primary Strasbourg endpoint to CfA Harvard mirror
    seen_urls: list[str] = []

    def mirror_only(base_url: str) -> str:
        seen_urls.append(base_url)
        if "unistra.fr" in base_url:
            raise TimeoutError("Strasbourg timed out")
        return f"served_by:{base_url}"

    used_url, payload = pacer.execute_with_failover(mirror_only, max_retries_per_endpoint=1)
    assert "harvard.edu" in used_url
    assert payload.startswith("served_by:https://simbad.cfa.harvard.edu")
    assert any("unistra.fr" in u for u in seen_urls)

    # AWS S3 cloud hint on mast-tess
    mast_pacer = ArchivePacer("mast-tess")
    hint = mast_pacer.cloud_dataset_hint()
    assert hint is not None
    assert hint["provider"] == "AWS"
    assert any("Tesscut.enable_cloud_dataset(provider='AWS')" in line for line in hint["astroquery_setup"])


def test_keyrange_and_count_query_builders() -> None:
    count_sql = build_count_query("ps", where="default_flag = 1")
    assert count_sql == "SELECT COUNT(*) AS expected_count FROM ps WHERE default_flag = 1"

    page1 = build_keyrange_query(
        table="ps",
        columns=["pl_name", "pl_orbper"],
        key_column="pl_name",
        last_key=None,
        page_size=1000,
        where="default_flag = 1",
    )
    assert page1 == "SELECT TOP 1000 pl_name, pl_orbper FROM ps WHERE (default_flag = 1) ORDER BY pl_name ASC"

    page2 = build_keyrange_query(
        table="ps",
        columns=["pl_orbper"],
        key_column="pl_name",
        last_key="Barnard's Star b",
        page_size=1000,
        where="default_flag = 1",
        quote_key=True,
    )
    assert "pl_name > 'Barnard''s Star b'" in page2
    assert page2.startswith("SELECT TOP 1000 pl_name, pl_orbper FROM ps")

    with pytest.raises(ValueError):
        build_count_query("ps; DROP TABLE ps")


def test_provenance_receipt_separates_aas_and_spd41a(tmp_path: Path) -> None:
    sample_csv = tmp_path / "nea_ps.csv"
    sample_csv.write_text(
        "pl_name,default_flag,pl_orbper\n"
        "HD 209458 b,1,3.5247\n"
        "TOI-700 d,1,37.426\n",
        encoding="utf-8",
    )
    receipt = generate_receipt(
        archive_id="nasa-exoplanet-archive",
        endpoint_url="https://exoplanetarchive.ipac.caltech.edu/TAP/sync",
        query="SELECT pl_name, default_flag, pl_orbper FROM ps WHERE default_flag = 1 ORDER BY pl_name",
        file_path=sample_csv,
        expected_count=2,
        table="ps",
    )
    assert receipt.archive_doi == "10.26133/NEA12"
    assert receipt.actual_count == 2
    assert receipt.count_verified is True
    assert receipt.validation_ok is True
    assert receipt.sha256 is not None and len(receipt.sha256) == 64

    as_dict = json.loads(receipt.to_json())
    assert "aas_journal_data_guidelines" in as_dict
    assert "nasa_smd_spd41a" in as_dict
    assert "journals.aas.org" in as_dict["aas_journal_data_guidelines"]["reference_url"]
    assert "SPD-41a" in as_dict["nasa_smd_spd41a"]["policy_pdf_url"]

    md = receipt.to_markdown()
    assert "## AAS Journal Data Guidelines" in md
    assert "## NASA SMD Policy SPD-41a" in md
    assert "\u2014" not in md

    # pscomppars selects NEA13 DOI
    comp_receipt = generate_receipt(
        archive_id="nasa-exoplanet-archive",
        table="pscomppars",
    )
    assert comp_receipt.archive_doi == "10.26133/NEA13"


def test_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["archives", "--json"]) == 0
    archives_out = json.loads(capsys.readouterr().out)
    assert len(archives_out) == 7

    assert cli.main(["recipe", "nea-ps-default-confirmed"]) == 0
    rec_out = capsys.readouterr().out
    assert "default_flag = 1" in rec_out

    assert cli.main(["pace", "mast-tess", "--json"]) == 0
    pace_out = json.loads(capsys.readouterr().out)
    assert pace_out["cloud_dataset"]["provider"] == "AWS"

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("<!DOCTYPE html><html>503 Service Unavailable</html>", encoding="utf-8")
    assert cli.main(["validate", str(bad_csv), "--archive", "gaia-tap", "--json"]) == 1
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["ok"] is False

    out_json = tmp_path / "receipt.json"
    out_md = tmp_path / "receipt.md"
    assert (
        cli.main(
            [
                "receipt",
                "--archive",
                "exofop-tess",
                "--endpoint",
                "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=pipe",
                "--out-json",
                str(out_json),
                "--out-md",
                str(out_md),
            ]
        )
        == 0
    )
    assert out_json.is_file() and out_md.is_file()

    export_dir = tmp_path / "exported"
    assert cli.main(["export", "--out-dir", str(export_dir)]) == 0
    assert (export_dir / "llms.txt").is_file()
    assert (export_dir / "api" / "v1" / "openapi.json").is_file()
