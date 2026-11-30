"""Command-line interface for exocommons-archive."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .exporter import export_static_api, render_llms_txt
from .pacing import ArchivePacer, get_pacing_config
from .provenance import generate_receipt
from .registry import get_archive, get_recipe, list_archives, list_recipes
from .validator import validate_file


def _cmd_archives(args: argparse.Namespace) -> int:
    if args.id:
        arch = get_archive(args.id)
        if args.json:
            print(json.dumps(arch, indent=2))
            return 0
        print(f"{arch['id']}: {arch['name']}")
        print(f"  Operator: {arch['operator']}")
        print(f"  Protocol: {arch['protocol']}")
        print(f"  Base URL: {arch['base_url']}")
        print(f"  VOSI Availability: {arch.get('vosi_availability_url') or 'none'}")
        print(f"  Time System: {arch['time_system']}")
        print(f"  DOI / Citation: {arch['doi_citation']}")
        print("  Rate Limits:")
        for rl in arch["rate_limits"]:
            print(f"    - [{rl['verification_status']}] {rl['rule']}: {rl['value']}")
        print("  Truncation Traps:")
        for trap in arch["truncation_traps"]:
            print(f"    - {trap['id']}: {trap['title']} -> {trap['fix']}")
        print("  Semantic Traps:")
        for trap in arch["semantic_traps"]:
            print(f"    - {trap['id']}: {trap['title']} -> {trap['fix']}")
        return 0

    archives = list_archives()
    if args.json:
        print(json.dumps(archives, indent=2))
        return 0
    for arch in archives:
        vosi = arch.get("vosi_availability_url") or "no VOSI"
        print(f"{arch['id']:24s}  {arch['name']}  ({arch['base_url']} | {vosi})")
    return 0


def _cmd_recipe(args: argparse.Namespace) -> int:
    if args.list or not args.recipe_id:
        recipes = list_recipes(archive_id=args.archive, track=args.track)
        if args.json:
            print(json.dumps(recipes, indent=2))
            return 0
        if not recipes:
            print("No matching recipes found.")
            return 0
        for rec in recipes:
            print(f"{rec['id']:30s} [{rec['track']:12s}] ({rec['archive_id']}, {rec['language']}) {rec['title']}")
        return 0

    rec = get_recipe(args.recipe_id)
    if args.json:
        print(json.dumps(rec, indent=2))
        return 0
    print(f"# {rec['title']} ({rec['id']})")
    print(f"Archive: {rec['archive_id']} | Track: {rec['track']} | Language: {rec['language']}")
    print(f"\n{rec['summary']}\n")
    print(f"```{rec['language']}")
    print(rec["code"])
    print("```")
    print(f"\nPacing Notes: {rec['pacing_notes']}")
    print(f"Validate: {rec['validation_command']}")
    return 0


def _cmd_pace(args: argparse.Namespace) -> int:
    config = get_pacing_config(args.archive)
    pacer = ArchivePacer(args.archive)
    payload = config.to_dict()
    payload["cloud_dataset"] = pacer.cloud_dataset_hint()
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    print(f"Archive: {config.archive_id}")
    print(f"  Primary URL: {config.base_url}")
    print(f"  Mirrors: {', '.join(config.mirror_urls) if config.mirror_urls else 'none'}")
    print(f"  Token Bucket: {config.requests_per_second} req/s (burst={config.burst}, max_concurrency={config.max_concurrency})")
    print(f"  Backoff: base={config.backoff_base_seconds}s, max={config.backoff_max_seconds}s, timeout={config.timeout_seconds}s")
    if payload["cloud_dataset"]:
        print(f"  Cloud Option: {payload['cloud_dataset']['provider']} ({payload['cloud_dataset']['s3_mirror']})")
        for line in payload["cloud_dataset"]["astroquery_setup"]:
            print(f"    {line}")
    return 0


def _cmd_docs(args: argparse.Namespace) -> int:
    if args.archive:
        ns = argparse.Namespace(id=args.archive, json=args.json)
        return _cmd_archives(ns)
    print(render_llms_txt())
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    report = validate_file(
        args.file,
        archive_id=args.archive,
        expected_count=args.expected_count,
        expected_bytes=args.expected_bytes,
        table=args.table,
        file_format=args.format,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        verdict = "PASS" if report.ok else "FAIL"
        print(
            f"[{verdict}] {report.file_path} "
            f"(format={report.detected_format}, bytes={report.byte_size}, "
            f"rows={report.row_count if report.row_count is not None else 'n/a'}, "
            f"errors={report.error_count}, warnings={report.warning_count})"
        )
        for check in report.checks:
            print(f"  [{check.status.upper():5s}] {check.id}: {check.message}")
    return 0 if report.ok else 1


def _cmd_receipt(args: argparse.Namespace) -> int:
    params = {}
    if args.param:
        for item in args.param:
            if "=" not in item:
                raise ValueError(f"--param expects KEY=VALUE, got {item!r}")
            k, v = item.split("=", 1)
            params[k] = v

    receipt = generate_receipt(
        archive_id=args.archive,
        endpoint_url=args.endpoint,
        query=args.query,
        params=params,
        file_path=args.file,
        expected_count=args.expected_count,
        actual_count=args.actual_count,
        table=args.table,
        notes=args.note or [],
    )
    if args.out_json:
        Path(args.out_json).write_text(receipt.to_json(), encoding="utf-8")
    if args.out_md:
        Path(args.out_md).write_text(receipt.to_markdown(), encoding="utf-8")

    if not args.out_json and not args.out_md:
        if args.format == "markdown":
            print(receipt.to_markdown())
        else:
            print(receipt.to_json())
    else:
        written = [p for p in (args.out_json, args.out_md) if p]
        print(f"Wrote provenance receipt: {', '.join(written)}")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    written = export_static_api(args.out_dir)
    if args.json:
        print(json.dumps({k: str(v) for k, v in written.items()}, indent=2))
        return 0
    for rel, path in sorted(written.items()):
        print(f"Exported {rel:30s} -> {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="exocommons",
        description="ExoCommons vetted archive registry, pacing helper, provenance receipts, and data-integrity validator.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_arch = sub.add_parser("archives", help="List vetted archives or inspect one archive")
    p_arch.add_argument("--id", help="Archive ID to inspect in detail")
    p_arch.add_argument("--json", action="store_true", help="Emit JSON output")
    p_arch.set_defaults(func=_cmd_archives)

    p_rec = sub.add_parser("recipe", help="Show a vetted recipe or list available recipes")
    p_rec.add_argument("recipe_id", nargs="?", help="Recipe ID to display")
    p_rec.add_argument("--list", action="store_true", help="List matching recipes")
    p_rec.add_argument("--archive", help="Filter list by archive ID")
    p_rec.add_argument("--track", choices=["beginner", "intermediate", "expert"], help="Filter list by track")
    p_rec.add_argument("--json", action="store_true", help="Emit JSON output")
    p_rec.set_defaults(func=_cmd_recipe)

    for cmd_name in ("pace", "pace-config"):
        p_pace = sub.add_parser(cmd_name, help="Show local client pacing config and mirrors for an archive")
        p_pace.add_argument("archive", help="Archive ID")
        p_pace.add_argument("--json", action="store_true", help="Emit JSON output")
        p_pace.set_defaults(func=_cmd_pace)

    p_docs = sub.add_parser("docs", help="Print agent-readable llms.txt or one archive's reference")
    p_docs.add_argument("archive", nargs="?", help="Optional archive ID")
    p_docs.add_argument("--json", action="store_true", help="Emit JSON when archive ID is given")
    p_docs.set_defaults(func=_cmd_docs)

    p_val = sub.add_parser("validate", help="Validate a downloaded VOTable, CSV/TSV, or FITS file")
    p_val.add_argument("file", help="Path to downloaded file")
    p_val.add_argument("--archive", required=True, help="Archive ID (for example nasa-exoplanet-archive, mast-tess)")
    p_val.add_argument("--expected-count", type=int, help="Expected row count from a COUNT(*) preflight query")
    p_val.add_argument("--expected-bytes", type=int, help="Expected file byte size (FITS integrity check)")
    p_val.add_argument("--table", choices=["ps", "pscomppars"], help="NASA Exoplanet Archive table name")
    p_val.add_argument("--format", default="auto", choices=["auto", "votable", "csv", "tsv", "fits"], help="File format")
    p_val.add_argument("--json", action="store_true", help="Emit machine-readable JSON report")
    p_val.set_defaults(func=_cmd_validate)

    p_rcpt = sub.add_parser("receipt", help="Generate reproducible JSON and Markdown provenance receipts")
    p_rcpt.add_argument("--archive", required=True, help="Archive ID")
    p_rcpt.add_argument("--endpoint", help="Exact endpoint URL queried (defaults to archive base_url)")
    p_rcpt.add_argument("--query", help="Exact ADQL or query string")
    p_rcpt.add_argument("--param", action="append", help="Request parameter as KEY=VALUE (repeatable)")
    p_rcpt.add_argument("--file", help="Downloaded local file to hash and inspect")
    p_rcpt.add_argument("--expected-count", type=int, help="Expected row count from COUNT(*) preflight")
    p_rcpt.add_argument("--actual-count", type=int, help="Actual row count (auto-detected from --file if omitted)")
    p_rcpt.add_argument("--table", choices=["ps", "pscomppars"], help="Optional NASA Exoplanet Archive table")
    p_rcpt.add_argument("--note", action="append", help="Additional provenance note (repeatable)")
    p_rcpt.add_argument("--out-json", help="Write JSON receipt to this path")
    p_rcpt.add_argument("--out-md", help="Write Markdown receipt to this path")
    p_rcpt.add_argument("--format", default="json", choices=["json", "markdown"], help="Stdout format when no --out-* flags are given")
    p_rcpt.set_defaults(func=_cmd_receipt)

    p_exp = sub.add_parser("export", help="Export static llms.txt and api/v1/*.json files")
    p_exp.add_argument("--out-dir", required=True, help="Target directory (for example ../../shared-data)")
    p_exp.add_argument("--json", action="store_true", help="Emit JSON map of exported paths")
    p_exp.set_defaults(func=_cmd_export)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (KeyError, ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
