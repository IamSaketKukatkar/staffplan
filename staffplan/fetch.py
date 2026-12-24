"""Download a slice of the public NYC 311 service-request data.

Only one host is allowed, only over https, with a timeout, a size cap, a
bounded number of retries, and paging so that no single response is large.
"""

from __future__ import annotations

import datetime as dt
import os
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable

from staffplan import __version__
from staffplan.errors import StaffplanError

ALLOWED_HOSTS = frozenset({"data.cityofnewyork.us"})
DATASET_URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.csv"
USER_AGENT = f"staffplan/{__version__}"
COLUMNS = "unique_key,created_date,closed_date,agency,complaint_type,open_data_channel_type"
TIMEOUT_S = 90
MAX_RESPONSE_BYTES = 64 * 1024 * 1024
MAX_RETRIES = 4
MAX_RETRY_AFTER_S = 60.0
MAX_ROWS = 5_000_000
_AGENCY_RE = re.compile(r"^[A-Z0-9]{2,12}$")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects, so the allowlist cannot be side-stepped."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102
        raise urllib.error.HTTPError(req.full_url, code, "redirect refused", headers, fp)


def check_url(url: str) -> None:
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https":
        raise StaffplanError(f"refusing to fetch a non-https address: {url}")
    if parts.hostname not in ALLOWED_HOSTS:
        raise StaffplanError(f"host is not on the allowlist: {parts.hostname}")


_SYSTEM_CA_BUNDLES = ("/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt")


def _tls_context() -> ssl.SSLContext:
    """Normal certificate checking. Some Python installs ship without a CA
    list; when that happens, use the operating system's own bundle."""
    context = ssl.create_default_context()
    if context.cert_store_stats().get("x509_ca", 0) == 0:
        for bundle in _SYSTEM_CA_BUNDLES:
            if os.path.isfile(bundle):
                context.load_verify_locations(cafile=bundle)
                break
    return context


def _open(url: str):
    check_url(url)
    opener = urllib.request.build_opener(
        _NoRedirect, urllib.request.HTTPSHandler(context=_tls_context())
    )
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    # The scheme and host were checked just above (https, allowlisted host).
    return opener.open(request, timeout=TIMEOUT_S)  # nosec B310


def _retry_after(headers) -> float | None:
    value = headers.get("Retry-After") if headers is not None else None
    if value is None:
        return None
    try:
        return max(0.0, min(float(value), MAX_RETRY_AFTER_S))
    except ValueError:
        return None


def get_bytes(
    url: str,
    *,
    opener: Callable = _open,
    sleep: Callable[[float], None] = time.sleep,
    max_bytes: int = MAX_RESPONSE_BYTES,
) -> bytes:
    """GET one URL with bounded retries. Retries 429 and 5xx and network errors."""
    check_url(url)
    last = "no attempt made"
    for attempt in range(MAX_RETRIES + 1):
        wait = min(2.0**attempt, 30.0)
        try:
            with opener(url) as response:
                body = response.read(max_bytes + 1)
            if len(body) > max_bytes:
                raise StaffplanError(f"response is larger than the {max_bytes} byte cap")
            return body
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code}"
            if exc.code != 429 and exc.code < 500:
                raise StaffplanError(f"download failed: HTTP {exc.code} from the server") from exc
            wait = _retry_after(exc.headers) or wait
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = f"network error ({getattr(exc, 'reason', exc)})"
        if attempt < MAX_RETRIES:
            sleep(wait)
    raise StaffplanError(f"download failed after {MAX_RETRIES + 1} attempts: {last}")


def build_url(agency: str, start: dt.date, end: dt.date, limit: int, offset: int) -> str:
    """The query for one page: rows created in [start, end) for one agency."""
    if not _AGENCY_RE.match(agency):
        raise StaffplanError("agency must be 2 to 12 capital letters or digits, such as NYPD")
    if end <= start:
        raise StaffplanError("the end date must be after the start date")
    where = (
        f"agency = '{agency}' and created_date >= '{start.isoformat()}T00:00:00' "
        f"and created_date < '{end.isoformat()}T00:00:00'"
    )
    query = urllib.parse.urlencode(
        {
            "$select": COLUMNS,
            "$where": where,
            "$order": "created_date, unique_key",
            "$limit": str(limit),
            "$offset": str(offset),
        }
    )
    return f"{DATASET_URL}?{query}"


def fetch_311(
    agency: str,
    start: dt.date,
    end: dt.date,
    out_path: str,
    *,
    page_size: int = 50_000,
    opener: Callable = _open,
    sleep: Callable[[float], None] = time.sleep,
    progress: Callable[[str], None] | None = None,
) -> int:
    """Download the slice page by page into ``out_path``. Returns the row count."""
    if page_size < 1 or page_size > 50_000:
        raise StaffplanError("page size must be between 1 and 50000")
    tmp_path = f"{out_path}.part"
    rows = 0
    offset = 0
    try:
        with open(tmp_path, "wb") as out:
            while True:
                url = build_url(agency, start, end, page_size, offset)
                body = get_bytes(url, opener=opener, sleep=sleep)
                lines = body.splitlines(keepends=True)
                if not lines:
                    break
                if offset == 0:
                    out.write(lines[0])
                page_rows = len(lines) - 1
                out.writelines(lines[1:])
                if lines[-1][-1:] not in (b"\n", b"\r"):
                    out.write(b"\n")
                rows += page_rows
                if progress is not None:
                    progress(f"downloaded {rows} rows")
                if page_rows < page_size:
                    break
                offset += page_size
                if rows >= MAX_ROWS:
                    raise StaffplanError(f"stopped at the {MAX_ROWS} row cap; use a shorter period")
        os.replace(tmp_path, out_path)
    except OSError as exc:
        raise StaffplanError(f"cannot write {out_path}: {exc.strerror or exc}") from exc
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return rows
