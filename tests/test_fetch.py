import datetime as dt
import io
import os
import urllib.error

import pytest

from staffplan import fetch
from staffplan.errors import StaffplanError

START, END = dt.date(2026, 8, 3), dt.date(2026, 8, 10)
HEADER = b'"unique_key","created_date"\n'


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def http_error(code, headers=None):
    return urllib.error.HTTPError("https://x", code, "err", headers or {}, None)


def scripted(steps):
    """An opener that plays back a list of responses or exceptions."""
    calls = []

    def opener(url):
        calls.append(url)
        step = steps[min(len(calls), len(steps)) - 1]
        if isinstance(step, Exception):
            raise step
        return FakeResponse(step)

    opener.calls = calls
    return opener


def test_only_https_on_the_allowed_host():
    fetch.check_url(fetch.DATASET_URL)
    for url in (
        "http://data.cityofnewyork.us/resource/erm2-nwe9.csv",
        "https://example.com/data.csv",
        "https://data.cityofnewyork.us.evil.example/x",
        "file:///etc/passwd",
        "ftp://data.cityofnewyork.us/x",
    ):
        with pytest.raises(StaffplanError):
            fetch.check_url(url)
        with pytest.raises(StaffplanError):
            fetch.get_bytes(url, opener=scripted([b""]), sleep=lambda s: None)


def test_query_is_built_safely():
    url = fetch.build_url("NYPD", START, END, 100, 200)
    assert url.startswith(fetch.DATASET_URL + "?")
    assert "%24limit=100" in url and "%24offset=200" in url
    assert "agency+%3D+%27NYPD%27" in url and "2026-08-03T00%3A00%3A00" in url
    for agency in ("NYPD' OR '1'='1", "", "nypd", "A" * 13, "NY PD"):
        with pytest.raises(StaffplanError, match="agency"):
            fetch.build_url(agency, START, END, 10, 0)
    with pytest.raises(StaffplanError, match="end date"):
        fetch.build_url("NYPD", END, START, 10, 0)


def test_rate_limit_is_retried_and_retry_after_is_honoured():
    opener = scripted([http_error(429, {"Retry-After": "7"}), http_error(503), b"ok"])
    sleeps = []
    assert fetch.get_bytes(fetch.DATASET_URL, opener=opener, sleep=sleeps.append) == b"ok"
    assert sleeps == [7.0, 2.0]  # the server's wish first, then exponential backoff
    assert len(opener.calls) == 3


def test_huge_retry_after_is_capped():
    opener = scripted([http_error(429, {"Retry-After": "86400"}), b"ok"])
    sleeps = []
    fetch.get_bytes(fetch.DATASET_URL, opener=opener, sleep=sleeps.append)
    assert sleeps == [fetch.MAX_RETRY_AFTER_S]


def test_gives_up_after_bounded_retries():
    opener = scripted([http_error(500)])
    sleeps = []
    with pytest.raises(StaffplanError, match="after 5 attempts: HTTP 500"):
        fetch.get_bytes(fetch.DATASET_URL, opener=opener, sleep=sleeps.append)
    assert len(opener.calls) == 5 and sleeps == [1.0, 2.0, 4.0, 8.0]


def test_timeouts_and_network_errors_are_retried():
    opener = scripted([TimeoutError("slow"), urllib.error.URLError("no route"), b"ok"])
    assert fetch.get_bytes(fetch.DATASET_URL, opener=opener, sleep=lambda s: None) == b"ok"
    always = scripted([urllib.error.URLError("no route")])
    with pytest.raises(StaffplanError, match="network error"):
        fetch.get_bytes(fetch.DATASET_URL, opener=always, sleep=lambda s: None)


def test_client_errors_are_not_retried():
    opener = scripted([http_error(404)])
    with pytest.raises(StaffplanError, match="HTTP 404"):
        fetch.get_bytes(fetch.DATASET_URL, opener=opener, sleep=lambda s: None)
    assert len(opener.calls) == 1


def test_oversized_response_is_refused():
    opener = scripted([b"x" * 101])
    with pytest.raises(StaffplanError, match="byte cap"):
        fetch.get_bytes(fetch.DATASET_URL, opener=opener, sleep=lambda s: None, max_bytes=100)


def test_pages_are_joined_with_one_header(tmp_path):
    page1 = HEADER + b'"1","2026-08-03T00:00:01.000"\n"2","2026-08-03T00:00:05.000"\n'
    page2 = HEADER + b'"3","2026-08-03T00:01:00.000"'  # short last page, no final newline
    opener = scripted([page1, page2])
    out = tmp_path / "out.csv"
    messages = []
    rows = fetch.fetch_311(
        "NYPD", START, END, str(out), page_size=2, opener=opener, progress=messages.append
    )
    assert rows == 3 and messages[-1] == "downloaded 3 rows"
    assert out.read_bytes().splitlines() == [
        HEADER.strip(),
        b'"1","2026-08-03T00:00:01.000"',
        b'"2","2026-08-03T00:00:05.000"',
        b'"3","2026-08-03T00:01:00.000"',
    ]
    assert "%24offset=0" in opener.calls[0] and "%24offset=2" in opener.calls[1]
    assert os.listdir(tmp_path) == ["out.csv"]


def test_failed_download_leaves_no_partial_file(tmp_path):
    page1 = HEADER + b'"1","2026-08-03T00:00:01.000"\n'
    opener = scripted([page1, http_error(404)])
    with pytest.raises(StaffplanError):
        fetch.fetch_311("NYPD", START, END, str(tmp_path / "out.csv"), page_size=1, opener=opener)
    assert os.listdir(tmp_path) == []


def test_bad_page_size_and_unwritable_destination(tmp_path):
    with pytest.raises(StaffplanError, match="page size"):
        fetch.fetch_311("NYPD", START, END, str(tmp_path / "o.csv"), page_size=0)
    with pytest.raises(StaffplanError, match="cannot write"):
        fetch.fetch_311(
            "NYPD", START, END, str(tmp_path / "missing" / "o.csv"), opener=scripted([HEADER])
        )


def test_redirects_are_refused():
    handler = fetch._NoRedirect()
    request = fetch.urllib.request.Request(fetch.DATASET_URL)
    with pytest.raises(urllib.error.HTTPError):
        handler.redirect_request(request, None, 302, "Found", {}, "https://example.com/")


def test_user_agent_carries_no_personal_details():
    assert fetch.USER_AGENT.startswith("staffplan/") and "@" not in fetch.USER_AGENT
