"""Source-location and repository provenance helpers for benchmark outputs."""

from __future__ import annotations

import inspect
import subprocess
from pathlib import Path
from typing import Any

REPO_URL = "https://github.com/Cody-Stevens/exocommons"


def _find_repo_root(start: Path) -> Path | None:
    """Locate the enclosing exocommons repository root if running from a checkout."""
    for candidate in (start, *start.parents):
        if (candidate / "packages" / "harness").is_dir() and (
            (candidate / ".git").exists() or (candidate / "shared-data").is_dir()
        ):
            return candidate
    return None


def resolve_source_location(obj: Any) -> dict[str, Any]:
    """Return repo-relative path, symbol name, and verified 1-based line number."""
    unwrapped = inspect.unwrap(obj)
    raw_file = inspect.getsourcefile(unwrapped) or inspect.getfile(unwrapped)
    source_path = Path(raw_file).resolve()
    _, start_line = inspect.getsourcelines(unwrapped)

    repo_root = _find_repo_root(source_path.parent)
    if repo_root is not None:
        rel_path = source_path.relative_to(repo_root).as_posix()
    else:
        rel_path = f"packages/harness/src/exocommons_harness/{source_path.name}"

    return {
        "path": rel_path,
        "symbol": str(unwrapped.__name__),
        "line": int(start_line),
    }


def make_implementation_meta(
    obj: Any,
    *,
    kind: str,
    upstream_node: str,
) -> dict[str, Any]:
    """Build the implementation disclosure block for a benchmarked model."""
    loc = resolve_source_location(obj)
    return {
        "kind": kind,
        "path": loc["path"],
        "symbol": loc["symbol"],
        "line": loc["line"],
        "upstream_node": upstream_node,
    }


def resolve_repo_metadata() -> dict[str, str]:
    """Return repository URL and current 40-char git HEAD SHA (falling back to 'main')."""
    commit = "main"
    repo_root = _find_repo_root(Path(__file__).resolve().parent)
    if repo_root is not None and (repo_root / ".git").exists():
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            )
            sha = proc.stdout.strip()
            if len(sha) == 40 and all(ch in "0123456789abcdefABCDEF" for ch in sha):
                commit = sha
        except (OSError, subprocess.SubprocessError):
            commit = "main"
    return {
        "url": REPO_URL,
        "commit": commit,
    }
