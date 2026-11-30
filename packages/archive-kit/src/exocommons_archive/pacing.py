"""Client-side pacing, retry with jitter, mirror failover, and ADQL pagination."""

from __future__ import annotations

import random
import re
import threading
import time
import urllib.error
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence, TypeVar

from .registry import get_archive

T = TypeVar("T")

RETRYABLE_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
_IDENT_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_.\-"]*$|^[A-Za-z0-9_./"\-]+$')


@dataclass(frozen=True)
class PacingConfig:
    """Client-side rate-limiting and resilience configuration for one archive."""

    archive_id: str
    base_url: str
    mirror_urls: tuple[str, ...]
    requests_per_second: float
    burst: int
    max_concurrency: int
    backoff_base_seconds: float
    backoff_max_seconds: float
    timeout_seconds: float
    cloud_provider_option: str | None = None
    rate_limits: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        data = asdict(self)
        data["mirror_urls"] = list(self.mirror_urls)
        data["rate_limits"] = list(self.rate_limits)
        return data


def get_pacing_config(archive_id: str) -> PacingConfig:
    """Build a PacingConfig directly from the canonical archive registry."""
    archive = get_archive(archive_id)
    defaults = archive.get("pacing_defaults", {})
    return PacingConfig(
        archive_id=archive["id"],
        base_url=archive["base_url"],
        mirror_urls=tuple(archive.get("mirror_urls", [])),
        requests_per_second=float(defaults.get("requests_per_second", 1.0)),
        burst=int(defaults.get("burst", 2)),
        max_concurrency=int(defaults.get("max_concurrency", 1)),
        backoff_base_seconds=float(defaults.get("backoff_base_seconds", 2.0)),
        backoff_max_seconds=float(defaults.get("backoff_max_seconds", 60.0)),
        timeout_seconds=float(defaults.get("timeout_seconds", 60.0)),
        cloud_provider_option=defaults.get("cloud_provider_option"),
        rate_limits=tuple(archive.get("rate_limits", [])),
    )


class TokenBucket:
    """Thread-safe local token-bucket rate limiter."""

    def __init__(
        self,
        rate_per_second: float,
        capacity: int = 1,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if rate_per_second <= 0:
            raise ValueError("rate_per_second must be positive")
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.rate_per_second = float(rate_per_second)
        self.capacity = float(capacity)
        self._clock = clock
        self._sleep = sleep_fn
        self._tokens = float(capacity)
        self._last_refill = clock()
        self._lock = threading.Lock()

    def _refill(self, now: float) -> None:
        elapsed = max(0.0, now - self._last_refill)
        if elapsed > 0:
            self._tokens = min(
                self.capacity,
                self._tokens + elapsed * self.rate_per_second,
            )
            self._last_refill = now

    def acquire(self, tokens: float = 1.0) -> float:
        """Acquire tokens, sleeping locally if needed. Returns total wait seconds."""
        if tokens <= 0:
            raise ValueError("tokens must be positive")
        if tokens > self.capacity:
            raise ValueError("requested tokens exceed bucket capacity")

        waited = 0.0
        while True:
            with self._lock:
                now = self._clock()
                self._refill(now)
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return waited
                deficit = tokens - self._tokens
                wait_seconds = deficit / self.rate_per_second
            self._sleep(wait_seconds)
            waited += wait_seconds


def compute_backoff_delay(
    attempt: int,
    *,
    base_seconds: float = 1.5,
    max_seconds: float = 60.0,
    jitter_ratio: float = 0.25,
    rng: random.Random | None = None,
) -> float:
    """Compute bounded exponential backoff delay with multiplicative jitter."""
    if attempt < 0:
        raise ValueError("attempt must be >= 0")
    raw = min(max_seconds, base_seconds * (2 ** attempt))
    if jitter_ratio <= 0:
        return raw
    generator = rng if rng is not None else random
    low = max(0.0, 1.0 - jitter_ratio)
    high = 1.0 + jitter_ratio
    return min(max_seconds, raw * generator.uniform(low, high))


def is_retryable_error(exc: BaseException) -> bool:
    """Return True when an exception represents a transient archive/network error."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in RETRYABLE_HTTP_CODES
    if isinstance(exc, (urllib.error.URLError, TimeoutError, ConnectionError)):
        return True
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status, int) and status in RETRYABLE_HTTP_CODES:
        return True
    return False


def _extract_retry_after(exc: BaseException) -> float | None:
    headers = getattr(exc, "headers", None)
    if headers is None:
        return None
    raw = headers.get("Retry-After") if hasattr(headers, "get") else None
    if raw is None:
        return None
    try:
        parsed = float(str(raw).strip())
        return max(0.0, parsed)
    except ValueError:
        return None


class ArchivePacer:
    """Per-archive client pacer with exponential backoff, jitter, and mirror failover."""

    def __init__(
        self,
        archive_id: str,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self.config = get_pacing_config(archive_id)
        self._sleep = sleep_fn
        self._rng = rng
        self.bucket = TokenBucket(
            rate_per_second=self.config.requests_per_second,
            capacity=self.config.burst,
            clock=clock,
            sleep_fn=sleep_fn,
        )
        self.sleep_history: list[float] = []

    def candidate_endpoints(self, include_mirrors: bool = True) -> list[str]:
        """Return ordered endpoint list starting with primary base_url."""
        urls = [self.config.base_url]
        if include_mirrors:
            for mirror in self.config.mirror_urls:
                if mirror.startswith(("http://", "https://")) and mirror not in urls:
                    urls.append(mirror)
        return urls

    def cloud_dataset_hint(self) -> dict[str, Any] | None:
        """Return cloud-dataset offload instructions when supported by the archive."""
        if self.config.cloud_provider_option == "AWS":
            return {
                "provider": "AWS",
                "s3_mirror": next(
                    (m for m in self.config.mirror_urls if m.startswith("s3://")),
                    None,
                ),
                "astroquery_setup": [
                    "from astroquery.mast import Observations, Tesscut",
                    "Observations.enable_cloud_dataset(provider='AWS')",
                    "Tesscut.enable_cloud_dataset(provider='AWS')",
                ],
                "note": "Requires boto3 and s3fs; still back off with jitter on S3 HTTP 503 SlowDown.",
            }
        return None

    def execute_with_retry(
        self,
        fn: Callable[[], T],
        *,
        max_retries: int = 3,
        retry_predicate: Callable[[BaseException], bool] = is_retryable_error,
    ) -> T:
        """Execute a callable under local pacing with bounded exponential backoff."""
        last_exc: BaseException | None = None
        for attempt in range(max_retries + 1):
            wait_bucket = self.bucket.acquire(1.0)
            if wait_bucket > 0:
                self.sleep_history.append(wait_bucket)
            try:
                return fn()
            except Exception as exc:
                last_exc = exc
                if attempt >= max_retries or not retry_predicate(exc):
                    raise
                retry_after = _extract_retry_after(exc)
                delay = compute_backoff_delay(
                    attempt,
                    base_seconds=self.config.backoff_base_seconds,
                    max_seconds=self.config.backoff_max_seconds,
                    rng=self._rng,
                )
                if retry_after is not None:
                    delay = min(self.config.backoff_max_seconds, max(delay, retry_after))
                self.sleep_history.append(delay)
                self._sleep(delay)
        assert last_exc is not None
        raise last_exc

    def execute_with_failover(
        self,
        fn: Callable[[str], T],
        *,
        endpoints: Sequence[str] | None = None,
        max_retries_per_endpoint: int = 2,
        retry_predicate: Callable[[BaseException], bool] = is_retryable_error,
    ) -> tuple[str, T]:
        """Try primary endpoint then configured HTTP mirrors with per-endpoint retries."""
        targets = list(endpoints) if endpoints is not None else self.candidate_endpoints()
        if not targets:
            raise ValueError(f"No HTTP endpoints configured for {self.config.archive_id}")

        errors: list[tuple[str, BaseException]] = []
        for endpoint in targets:
            try:
                result = self.execute_with_retry(
                    lambda ep=endpoint: fn(ep),
                    max_retries=max_retries_per_endpoint,
                    retry_predicate=retry_predicate,
                )
                return endpoint, result
            except Exception as exc:
                if not retry_predicate(exc):
                    raise
                errors.append((endpoint, exc))

        summary = "; ".join(f"{ep}: {err}" for ep, err in errors)
        raise RuntimeError(
            f"All endpoints failed for archive {self.config.archive_id}: {summary}"
        ) from errors[-1][1]


def _validate_adql_identifier(name: str, label: str) -> str:
    cleaned = name.strip()
    if not cleaned or not _IDENT_RE.match(cleaned):
        raise ValueError(f"Unsafe or invalid ADQL {label}: {name!r}")
    return cleaned


def _format_adql_literal(value: Any, *, quote: bool) -> str:
    if quote:
        escaped = str(value).replace("'", "''")
        return f"'{escaped}'"
    if isinstance(value, bool):
        raise ValueError("Boolean value is not valid as a numeric key-range bound")
    if isinstance(value, (int, float)):
        return str(value)
    # Allow integer/float numeric strings safely
    text = str(value).strip()
    float(text)
    return text


def build_count_query(table: str, *, where: str | None = None) -> str:
    """Build a preflight ADQL COUNT(*) query to verify row completeness."""
    safe_table = _validate_adql_identifier(table, "table")
    sql = f"SELECT COUNT(*) AS expected_count FROM {safe_table}"
    if where and where.strip():
        sql += f" WHERE {where.strip()}"
    return sql


def build_keyrange_query(
    *,
    table: str,
    columns: Sequence[str],
    key_column: str,
    last_key: Any = None,
    page_size: int = 2000,
    where: str | None = None,
    quote_key: bool = True,
    ascending: bool = True,
) -> str:
    """Build a deterministic ADQL key-range paginated query using ORDER BY."""
    if page_size < 1:
        raise ValueError("page_size must be >= 1")
    if not columns:
        raise ValueError("columns must be non-empty")

    safe_table = _validate_adql_identifier(table, "table")
    safe_cols = [_validate_adql_identifier(col, "column") for col in columns]
    safe_key = _validate_adql_identifier(key_column, "key_column")
    if safe_key not in safe_cols:
        safe_cols.insert(0, safe_key)

    clauses: list[str] = []
    if where and where.strip():
        clauses.append(f"({where.strip()})")
    if last_key is not None:
        op = ">" if ascending else "<"
        literal = _format_adql_literal(last_key, quote=quote_key)
        clauses.append(f"{safe_key} {op} {literal}")

    direction = "ASC" if ascending else "DESC"
    query = f"SELECT TOP {int(page_size)} {', '.join(safe_cols)} FROM {safe_table}"
    if clauses:
        query += f" WHERE {' AND '.join(clauses)}"
    query += f" ORDER BY {safe_key} {direction}"
    return query
