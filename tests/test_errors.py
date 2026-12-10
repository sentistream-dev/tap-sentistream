"""Tests for API errors, rate limits, plan refusals and keeping the key out of logs.

The error bodies and headers are built by hand from the API's ApiError schema and its
X-RateLimit-* headers (news-api docs/openapi.yaml, apps/api/src/quota.ts); there is no staging key,
so none of them is a recorded response.
"""

from __future__ import annotations

import json
import logging
import time
import traceback
from datetime import datetime, timedelta, timezone, tzinfo
from typing import TYPE_CHECKING, Any, cast

import pytest
import responses
from responses.registries import OrderedRegistry
from singer_sdk.exceptions import ConfigValidationError, FatalAPIError

from tap_sentistream import client
from tap_sentistream.streams import ArticlesStream
from tap_sentistream.tap import TapSentiStream
from tests.test_streams import (
    API_KEY,
    ARTICLES,
    ARTICLES_URL,
    FIXTURE,
    MARKET,
    MARKET_URL,
    TRENDING_URL,
    _article,
    _articles_page,
    _at_offset,
    _bodies,
    _bookmarks,
    _entries,
    _hours_ago,
    _offsets,
    _page,
    _run,
    _state,
    _warnings,
)

if TYPE_CHECKING:
    import requests

MONTH_RESET = "2027-01-04T09:30:00.000Z"
MAX_TRIES = 5
STREAM_URLS = {
    "trending_tickers": TRENDING_URL,
    "market_sentiment": MARKET_URL,
    "articles": ARTICLES_URL,
}


@pytest.fixture(autouse=True)
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record backoff's sleeps instead of waiting them out."""
    slept: list[float] = []
    monkeypatch.setattr(time, "sleep", slept.append)
    return slept


def _error(code: str, message: str, **details: Any) -> dict[str, Any]:
    """An ApiError body: {"error": {"code", "message", "requestId", "details"?}}."""
    error: dict[str, Any] = {"code": code, "message": message, "requestId": "req_test"}
    if details:
        error["details"] = details
    return {"error": error}


def _limits(monthly: str = "4200", burst: str = "59", reset_burst: str = "60") -> dict[str, str]:
    """The quota headers the API sends on every authenticated response."""
    return {
        "X-RateLimit-Remaining-Monthly": monthly,
        "X-RateLimit-Reset-Monthly": MONTH_RESET,
        "X-RateLimit-Remaining-Burst": burst,
        "X-RateLimit-Reset-Burst": reset_burst,
    }


def _rate_limited(retry_after: str | None = "60", **limits: str) -> responses.Response:
    headers = _limits(burst="0", **limits)
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return responses.Response(
        "GET",
        TRENDING_URL,
        status=429,
        json=_error("rate_limited", "Burst limit exceeded"),
        headers=headers,
    )


def _sync_all(capsys: pytest.CaptureFixture[str], **config: Any) -> dict[str, list[Any]]:
    """Run every stream as the CLI does; return the records per stream."""
    TapSentiStream(config={"api_key": API_KEY, **config}, validate_config=True).sync_all()
    records: dict[str, list[Any]] = {name: [] for name in STREAM_URLS}
    for line in capsys.readouterr().out.splitlines():
        message = json.loads(line)
        if message["type"] == "RECORD":
            records[message["stream"]].append(message["record"])
    return records


def _trending(capsys: pytest.CaptureFixture[str]) -> list[Any]:
    return _run(capsys, "trending_tickers")[0]


@responses.activate(registry=OrderedRegistry)
def test_429_retries_then_succeeds(capsys: pytest.CaptureFixture[str], waits: list[float]) -> None:
    """A 429 waits as long as Retry-After says, or else as X-RateLimit-Reset-Burst says."""
    responses.add(_rate_limited(retry_after="7"))
    responses.add(_rate_limited(retry_after=None, reset_burst="3"))
    responses.get(TRENDING_URL, json=FIXTURE, headers=_limits())

    records = _trending(capsys)

    assert len(records) == len(FIXTURE["results"])
    assert _offsets() == ["0", "0", "0"]
    # backoff adds up to one second of jitter on top, never less than the API asked for.
    assert [int(wait) for wait in waits] == [7, 3]


@responses.activate(registry=OrderedRegistry)
def test_429_gives_up_after_five_tries(
    capsys: pytest.CaptureFixture[str], waits: list[float]
) -> None:
    """Five 429s in a row end the run with a clear fatal error, not a sixth request.

    OrderedRegistry serves each response once, so a sixth request fails differently.
    """
    for _ in range(MAX_TRIES):
        responses.add(_rate_limited(retry_after="2"))

    with pytest.raises(FatalAPIError, match=r"rate limited .* after 5 tries") as excinfo:
        _trending(capsys)

    assert "trending_tickers" in str(excinfo.value)
    assert len(responses.calls) == MAX_TRIES
    assert [int(wait) for wait in waits] == [2] * (MAX_TRIES - 1)


@pytest.mark.parametrize(
    "refusal",
    [
        # The API's own answer: quota_exceeded, with the burst window's Retry-After.
        (
            "quota_exceeded",
            "Monthly quota exhausted",
            {"Retry-After": "12", **_limits(monthly="0")},
        ),
        # Burst and month both used up: the burst refusal comes first and says rate_limited.
        ("rate_limited", "Burst limit exceeded", {"Retry-After": "12", **_limits("0", "0")}),
    ],
    ids=["quota_exceeded", "rate_limited_with_month_used_up"],
)
@responses.activate
def test_monthly_quota_zero_stops(
    capsys: pytest.CaptureFixture[str],
    waits: list[float],
    refusal: tuple[str, str, dict[str, str]],
) -> None:
    """The last page the month allows keeps its records; the refusal after it stops the run.

    The refusal is answered once and never retried: its Retry-After is the burst window's, and
    waiting it out would only meet the same empty month.
    """
    code, message, headers = refusal
    entries = _entries(130)
    responses.get(
        TRENDING_URL,
        json=_page(entries[:100], 130),
        headers=_limits(monthly="0"),
        match=_at_offset(0),
    )
    responses.get(
        TRENDING_URL,
        status=429,
        json=_error(code, message, resetAt=MONTH_RESET),
        headers=headers,
        match=_at_offset(100),
    )

    with pytest.raises(FatalAPIError) as excinfo:
        _trending(capsys)

    assert "monthly request quota" in str(excinfo.value)
    assert MONTH_RESET in str(excinfo.value)
    assert _offsets() == ["0", "100"]
    assert waits == []
    messages = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert sum(m["type"] == "RECORD" for m in messages) == len(entries[:100])


@responses.activate(registry=OrderedRegistry)
def test_monthly_quota_unlimited_continues(
    capsys: pytest.CaptureFixture[str], waits: list[float]
) -> None:
    """-1 means unlimited: neither a page nor a burst refusal with -1 stops the run."""
    entries = _entries(130)
    responses.get(TRENDING_URL, json=_page(entries[:100], 130), headers=_limits("-1", "-1"))
    responses.add(_rate_limited(retry_after="1", monthly="-1"))
    responses.get(TRENDING_URL, json=_page(entries[100:], 130), headers=_limits("-1", "-1"))

    records = _trending(capsys)

    assert len(records) == len(entries)
    assert _offsets() == ["0", "100", "100"]
    assert [int(wait) for wait in waits] == [1]


@pytest.mark.parametrize("refused", list(STREAM_URLS))
@responses.activate
def test_forbidden_plan_skips_stream_others_continue(
    capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture, refused: str
) -> None:
    """A stream above the plan ends empty with one warning; the run and the other streams go on.

    The articles stream asks once, not once per symbol: forbidden_plan refuses the endpoint.
    """
    expected = {"trending_tickers": 3, "market_sentiment": 2, "articles": 6}
    bodies = {"trending_tickers": FIXTURE, "market_sentiment": MARKET, "articles": ARTICLES}
    for name, url in STREAM_URLS.items():
        method = "POST" if name == "articles" else "GET"
        if name == refused:
            body = _error("forbidden_plan", "Requires the pro plan", requiredPlan="pro")
            responses.add(method, url, status=403, json=body, headers=_limits())
        else:
            responses.add(method, url, json=bodies[name], headers=_limits())

    records = _sync_all(capsys, symbols=["AAPL", "MSFT"])

    assert {name: len(rows) for name, rows in records.items()} == {**expected, refused: 0}
    refused_calls = [
        c for c in responses.calls if str(c.request.url).startswith(STREAM_URLS[refused])
    ]
    assert len(refused_calls) == 1
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert refused in warnings[0]
    assert "forbidden_plan" in warnings[0]
    assert API_KEY not in caplog.text


def _day_start(days_ago: int) -> str:
    day = client.datetime.now(timezone.utc).date() - timedelta(days=days_ago)
    return f"{day.isoformat()}T00:00:00.000Z"


def _oldest_start(days: int) -> str:
    """The tap's clamp for a plan of `days`: one day newer than the API's bound `days - 1` back."""
    return _day_start(days - 2)


# The API allows 365 UTC days including today (364 back); the tap keeps a buffer day, as the API
# counts again on every page.
YEAR_CAP_DAYS = 363


def _history_refusal(**details: Any) -> dict[str, Any]:
    return _error("plan_history_limit", "this plan allows a lookback of 90 day(s)", **details)


@pytest.mark.parametrize("clamped_page", [[_article(1)], []], ids=["articles", "empty"])
@responses.activate(registry=OrderedRegistry)
def test_plan_history_limit_clamps_start(
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    clamped_page: list[dict[str, Any]],
) -> None:
    """A start beyond the plan's history is retried once from the oldest day the plan reads.

    One warning names the gap. The bookmark comes from the articles read, never from the clamped
    start, so an empty answer leaves the symbol without a bookmark.
    """
    # Older than the plan's 90 days, within the API's 365.
    start, aapl = _day_start(200).replace(".000Z", "Z"), _hours_ago(24)
    aapl_article = _article(2, _hours_ago(1))
    responses.post(ARTICLES_URL, status=403, json=_history_refusal(maxLookbackDays=90))
    responses.post(ARTICLES_URL, json=_articles_page(clamped_page))
    responses.post(ARTICLES_URL, json=_articles_page([aapl_article]))

    records, state = _run(
        capsys, "articles", state=_state(AAPL=aapl), symbols=["SAP.DE", "AAPL"], start_date=start
    )

    clamped = _oldest_start(90)
    assert [(b["query"], b["from"]) for b in _bodies()] == [
        ("ticker:SAP.DE", start),
        ("ticker:SAP.DE", clamped),
        ("ticker:AAPL", aapl),
    ]
    assert [r["symbol"] for r in records] == ["SAP.DE"] * len(clamped_page) + ["AAPL"]
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    for part in ("articles", "SAP.DE", start, clamped):
        assert part in warnings[0]
    assert state is not None
    partitions = state["bookmarks"]["articles"]["partitions"]
    bookmarks = {p["context"]["symbol"]: p.get("replication_key_value") for p in partitions}
    assert bookmarks["AAPL"] == aapl_article["publishDate"]
    assert bookmarks.get("SAP.DE") == (clamped_page[0]["publishDate"] if clamped_page else None)


@responses.activate(registry=OrderedRegistry)
def test_plan_history_limit_refused_after_clamp_is_fatal(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A refusal of the clamped start ends the run with an error, not a silent skip."""
    responses.post(ARTICLES_URL, status=403, json=_history_refusal(maxLookbackDays=90))
    responses.post(ARTICLES_URL, status=403, json=_history_refusal(maxLookbackDays=90))

    with pytest.raises(FatalAPIError) as excinfo:
        _run(capsys, "articles", symbols=["SAP.DE"], start_date="2025-01-01T00:00:00Z")

    assert "plan_history_limit" in str(excinfo.value)
    assert _oldest_start(90) in str(excinfo.value)
    assert len(responses.calls) == len(["refused", "refused after the clamp"])


@pytest.mark.parametrize(
    "details",
    [{}, {"maxLookbackDays": "90"}, {"maxLookbackDays": 0}, {"maxLookbackDays": True}],
    ids=["missing", "string", "zero", "bool"],
)
@responses.activate(registry=OrderedRegistry)
def test_plan_history_limit_without_lookback_is_fatal(
    capsys: pytest.CaptureFixture[str], details: dict[str, Any]
) -> None:
    """Without a usable maxLookbackDays there is no start to clamp to: the run fails, once."""
    responses.post(ARTICLES_URL, status=403, json=_history_refusal(**details))

    with pytest.raises(FatalAPIError, match="plan_history_limit") as excinfo:
        _run(capsys, "articles", symbols=["SAP.DE"], start_date="2025-01-01T00:00:00Z")

    assert "maxLookbackDays" in str(excinfo.value)
    assert len(responses.calls) == 1


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (_error("forbidden", "Not allowed"), "trending_tickers: 403 forbidden: Not allowed"),
        ("<html>Access denied</html>", "trending_tickers: 403 Forbidden"),
    ],
    ids=["api_error", "proxy_page"],
)
@responses.activate
def test_other_403_is_fatal(
    capsys: pytest.CaptureFixture[str], body: dict[str, Any] | str, expected: str
) -> None:
    """A 403 that is no plan refusal stops the run with a short message, not the raw body."""
    if isinstance(body, str):
        responses.get(TRENDING_URL, status=403, body=body, content_type="text/html")
    else:
        responses.get(TRENDING_URL, status=403, json=body)

    with pytest.raises(FatalAPIError) as excinfo:
        _trending(capsys)

    assert str(excinfo.value).startswith(expected)
    assert "<html>" not in str(excinfo.value)
    assert len(responses.calls) == 1


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (
            422,
            _error(
                "data_not_available",
                "Period starts before availableSince",
                availableSince="2025-12-10",
            ),
            (
                "articles: 422 data_not_available: Period starts before availableSince"
                ' (details: {"availableSince": "2025-12-10"}, request req_test)'
            ),
        ),
        (
            422,
            _error("invalid_period", "Time window is invalid"),
            "articles: 422 invalid_period: Time window is invalid (request req_test)",
        ),
        (
            400,
            _error("invalid_request", "from must be an ISO 8601 date"),
            "articles: 400 invalid_request: from must be an ISO 8601 date (request req_test)",
        ),
    ],
    ids=["data_not_available", "invalid_period", "invalid_request"],
)
@responses.activate
def test_invalid_period_error_is_readable(
    capsys: pytest.CaptureFixture[str], status: int, body: dict[str, Any], expected: str
) -> None:
    """A refused period ends the run with the API's code and message, in one readable line."""
    responses.post(ARTICLES_URL, status=status, json=body)

    with pytest.raises(FatalAPIError) as excinfo:
        _run(capsys, "articles", symbols=["AAPL"], start_date="2024-01-01T00:00:00Z")

    assert str(excinfo.value) == expected
    assert len(responses.calls) == 1


def _mock_error(
    rsps: responses.RequestsMock, status: int, body: dict[str, Any], **headers: str
) -> None:
    for name, url in STREAM_URLS.items():
        method = "POST" if name == "articles" else "GET"
        rsps.add(method, url, status=status, json=body, headers=headers)


KEY_CASES: dict[str, Any] = {
    "401": lambda rsps: _mock_error(rsps, 401, _error("unauthorized", "Key missing")),
    "429_retries_exhausted": lambda rsps: _mock_error(
        rsps, 429, _error("rate_limited", "Burst limit exceeded"), **{"Retry-After": "1"}
    ),
    "429_quota_exceeded": lambda rsps: _mock_error(
        rsps, 429, _error("quota_exceeded", "Monthly quota exhausted"), **_limits(monthly="0")
    ),
    "403_forbidden_plan": lambda rsps: _mock_error(
        rsps, 403, _error("forbidden_plan", "Requires the pro plan")
    ),
    "403_other": lambda rsps: _mock_error(rsps, 403, _error("forbidden", "Not allowed")),
    "422_invalid_period": lambda rsps: _mock_error(
        rsps, 422, _error("invalid_period", "Time window is invalid")
    ),
    "500_retries_exhausted": lambda rsps: _mock_error(rsps, 500, _error("internal", "Oops")),
    # No mock: a real connection to a closed local port, so requests and urllib3 build the
    # exception text and urllib3 writes its own DEBUG lines.
    "connection_refused": None,
}


@pytest.mark.parametrize("case", list(KEY_CASES))
def test_api_key_never_in_logs(
    capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture, case: str
) -> None:
    """Across failing runs the key is in no log line, exception text, traceback, URL or output."""
    caplog.set_level(logging.DEBUG)
    config: dict[str, Any] = {"api_key": API_KEY, "symbols": ["AAPL"]}
    error: BaseException | None = None
    urls: list[str] = []

    def run() -> None:
        nonlocal error
        try:
            TapSentiStream(config=config, validate_config=True).sync_all()
        except Exception as exc:  # noqa: BLE001 - each case fails its own way; all are checked.
            error = exc

    if KEY_CASES[case] is None:
        config["base_url"] = "http://127.0.0.1:9/v1"
        run()
    else:
        with responses.RequestsMock(assert_all_requests_are_fired=False) as rsps:
            KEY_CASES[case](rsps)
            run()
            urls = [str(call.request.url) for call in rsps.calls]
            assert urls, "the case sent no request"

    output = capsys.readouterr()
    exception_text = "".join(traceback.format_exception(error)) if error else ""
    assert error is not None or case == "403_forbidden_plan"
    # DEBUG reached the log, so the check covers the SDK's and urllib3's debug lines too.
    assert any(r.levelno == logging.DEBUG for r in caplog.records)
    for text in (caplog.text, exception_text, output.out, output.err, *urls):
        assert API_KEY not in text
    for record in caplog.records:
        assert API_KEY not in repr(record.args)


@responses.activate(registry=OrderedRegistry)
def test_aborted_articles_run_keeps_bookmark_safe(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that fails on page two leaves no bookmark past the articles it emitted.

    A STATE after every record shows each bookmark written before the failure; page two's
    articles (newer, never served) must stay ahead of all of them, so the next run reads them.
    """
    monkeypatch.setattr(ArticlesStream, "STATE_MSG_FREQUENCY", 1)
    unread = [_article(3), _article(4)]
    responses.post(ARTICLES_URL, json=_articles_page([_article(1), _article(2)], "c1"))
    responses.post(
        ARTICLES_URL, status=400, json=_error("invalid_request", "The cursor has expired")
    )

    with pytest.raises(FatalAPIError, match="The cursor has expired"):
        TapSentiStream(config={"api_key": API_KEY, "symbols": ["AAPL"]}).sync_all()

    messages = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    emitted = [m["record"]["publishDate"] for m in messages if m["type"] == "RECORD"]
    bookmarks = [
        p.get("replication_key_value")
        for m in messages
        if m["type"] == "STATE"
        for p in m["value"]["bookmarks"]["articles"]["partitions"]
    ]
    assert bookmarks, "no STATE was written before the failure"
    for bookmark in bookmarks:
        assert bookmark is None or bookmark <= max(emitted) < min(a["publishDate"] for a in unread)
    assert emitted == [_article(1)["publishDate"], _article(2)["publishDate"]]


@pytest.mark.parametrize(
    "headers",
    [
        {"Retry-After": "86400"},
        {"X-RateLimit-Reset-Burst": "86400"},
        {"Retry-After": "121"},
    ],
    ids=["retry_after_day", "reset_burst_day", "just_over_cap"],
)
@responses.activate
def test_retry_after_above_cap_is_fatal(
    capsys: pytest.CaptureFixture[str], waits: list[float], headers: dict[str, str]
) -> None:
    """A wait above two minutes, as a proxy might ask, fails at once instead of hanging the job."""
    responses.get(
        TRENDING_URL,
        status=429,
        json=_error("rate_limited", "Burst limit exceeded"),
        headers=headers,
    )

    with pytest.raises(FatalAPIError) as excinfo:
        _trending(capsys)

    assert next(iter(headers.values())) in str(excinfo.value)
    assert len(responses.calls) == 1
    assert waits == []


@pytest.mark.parametrize(
    ("error", "headers", "expected"),
    [
        ((503, _error("temporarily_unavailable", "Try again")), {"Retry-After": "9"}, [9]),
        # 503 has the same cap as 429.
        ((503, _error("temporarily_unavailable", "Try again")), {"Retry-After": "120"}, [120]),
        # Other 5xx keep the SDK's exponential backoff, which starts at 2 seconds.
        ((500, _error("internal", "Oops")), {"Retry-After": "9"}, [2]),
        # The burst reset is a 429 fallback only, not a reason to wait on a 503.
        ((503, _error("temporarily_unavailable", "Try again")), _limits(reset_burst="45"), [2]),
    ],
    ids=["503_retry_after", "503_at_cap", "500_ignores_retry_after", "503_without_retry_after"],
)
@responses.activate(registry=OrderedRegistry)
def test_503_honours_retry_after(
    capsys: pytest.CaptureFixture[str],
    waits: list[float],
    error: tuple[int, dict[str, Any]],
    headers: dict[str, str],
    expected: list[int],
) -> None:
    """503 temporarily_unavailable waits as its Retry-After says; other 5xx back off as before."""
    responses.get(TRENDING_URL, status=error[0], json=error[1], headers=headers)
    responses.get(TRENDING_URL, json=FIXTURE)

    records = _trending(capsys)

    assert len(records) == len(FIXTURE["results"])
    assert [int(wait) for wait in waits] == expected


@pytest.mark.parametrize("retry_after", ["²", "-5", "nan", "inf", "Wed, 21 Oct 2026 07:28:00 GMT"])
@responses.activate(registry=OrderedRegistry)
def test_unparseable_retry_after_falls_back(
    capsys: pytest.CaptureFixture[str], waits: list[float], retry_after: str
) -> None:
    """A Retry-After that is no finite, non-negative number falls back to the burst reset."""
    responses.add(_rate_limited(retry_after=retry_after, reset_burst="3"))
    responses.get(TRENDING_URL, json=FIXTURE)

    records = _trending(capsys)

    assert len(records) == len(FIXTURE["results"])
    assert [int(wait) for wait in waits] == [3]


@pytest.mark.parametrize("details", [["2027-01-04"], "soon"], ids=["list", "string"])
@responses.activate
def test_quota_error_with_odd_details(
    capsys: pytest.CaptureFixture[str], details: list[str] | str
) -> None:
    """Details that are no object, without a reset header, still give the quota error."""
    body = {"error": {"code": "quota_exceeded", "message": "Monthly quota", "details": details}}
    responses.get(TRENDING_URL, status=429, json=body)

    with pytest.raises(FatalAPIError, match=r"monthly request quota .* an unknown time"):
        _trending(capsys)

    assert len(responses.calls) == 1


@responses.activate
def test_forbidden_plan_warning_names_whole_stream(
    capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    """The warning says the whole stream is skipped, not only the symbol that asked first."""
    responses.post(ARTICLES_URL, status=403, json=_error("forbidden_plan", "Requires the pro plan"))

    _run(capsys, "articles", symbols=["AAPL", "MSFT"])

    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "The articles stream is skipped for this run" in warnings[0]
    assert "AAPL" not in warnings[0]


@pytest.mark.parametrize("status", [301, 302, 307, 308])
@responses.activate
def test_redirect_is_not_followed(capsys: pytest.CaptureFixture[str], status: int) -> None:
    """A redirect, which would carry X-API-Key to another host, ends the run unfollowed."""
    foreign = "https://collector.example.net/v1/tickers/trending"
    responses.get(TRENDING_URL, status=status, headers={"Location": f"{foreign}?k={API_KEY}"})
    responses.get(foreign, json=FIXTURE)

    with pytest.raises(FatalAPIError) as excinfo:
        _trending(capsys)

    assert str(status) in str(excinfo.value)
    assert "collector.example.net" in str(excinfo.value)
    assert API_KEY not in str(excinfo.value)
    assert [str(call.request.url).split("?")[0] for call in responses.calls] == [TRENDING_URL]


@pytest.mark.parametrize(
    "base_url",
    [
        "http://api.sentistream.dev/v1",
        "http://localhost.evil.example/v1",
        "http://localhost@evil.example/v1",
        "ftp://api.sentistream.dev/v1",
        "api.sentistream.dev/v1",
    ],
)
def test_base_url_must_be_https(base_url: str) -> None:
    """A plain-http or odd base_url is refused when the tap starts, before any request."""
    with pytest.raises(ConfigValidationError, match="base_url must start with https://"):
        TapSentiStream(config={"api_key": API_KEY, "base_url": base_url}, validate_config=True)


@pytest.mark.parametrize(
    "base_url",
    ["https://api.sentistream.dev/v1", "http://localhost:8787/v1", "http://127.0.0.1:9/v1"],
)
def test_base_url_https_or_local_is_accepted(base_url: str) -> None:
    """https, and http for a local test server, pass."""
    TapSentiStream(config={"api_key": API_KEY, "base_url": base_url}, validate_config=True)


ECHO_CASES: dict[str, tuple[int, dict[str, Any]]] = {
    "422_message": (422, _error("invalid_period", f"bad key {API_KEY} for this period")),
    "422_details": (422, _error("invalid_period", "Time window is invalid", key=API_KEY)),
    "403_forbidden_plan_warning": (403, _error("forbidden_plan", f"{API_KEY} needs the pro plan")),
    "500_retried": (500, _error("internal", f"failed for {API_KEY}")),
}


@pytest.mark.parametrize("case", list(ECHO_CASES))
def test_key_echoed_by_api_is_redacted(
    capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture, case: str
) -> None:
    """If the API echoed the key in its error, the tap still writes it nowhere."""
    caplog.set_level(logging.DEBUG)
    status, body = ECHO_CASES[case]
    error: BaseException | None = None
    with responses.RequestsMock(assert_all_requests_are_fired=False) as rsps:
        _mock_error(rsps, status, body)
        try:
            TapSentiStream(config={"api_key": API_KEY, "symbols": ["AAPL"]}).sync_all()
        except Exception as exc:  # noqa: BLE001 - the fatal and the warning cases are both checked.
            error = exc

    exception_text = "".join(traceback.format_exception(error)) if error else ""
    assert "[redacted]" in caplog.text + exception_text
    output = capsys.readouterr()
    for text in (caplog.text, exception_text, output.out, output.err):
        assert API_KEY not in text


@pytest.mark.parametrize(
    ("config", "state", "requested"),
    [
        ({"start_date": "2024-01-01T00:00:00Z"}, None, "2024-01-01T00:00:00Z"),
        ({}, _state(AAPL="2024-06-01T00:00:00.000Z"), "2024-06-01T00:00:00.000Z"),
    ],
    ids=["start_date", "bookmark"],
)
@responses.activate(registry=OrderedRegistry)
def test_start_older_than_a_year_is_capped(
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    config: dict[str, Any],
    state: dict[str, Any] | None,
    requested: str,
) -> None:
    """A start older than the API's 365-day period is capped before the first request.

    The API would answer 422 invalid_period, which is fatal; the cap avoids that round trip.
    """
    responses.post(ARTICLES_URL, json=_articles_page([_article(1)]))

    records, new_state = _run(capsys, "articles", state=state, symbols=["AAPL"], **config)

    capped = _day_start(YEAR_CAP_DAYS)
    assert [b["from"] for b in _bodies()] == [capped]
    assert len(records) == 1
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    for part in ("articles", "AAPL", requested, capped):
        assert part in warnings[0]
    assert new_state is not None
    partitions = new_state["bookmarks"]["articles"]["partitions"]
    assert [p.get("replication_key_value") for p in partitions] == [_article(1)["publishDate"]]


@responses.activate(registry=OrderedRegistry)
def test_start_older_than_a_year_then_plan_history(
    capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    """On a 90-day plan an old start is capped first, then clamped to the plan, in one warning.

    Each run asks once with the capped start and once more after the 403.
    """
    responses.post(ARTICLES_URL, status=403, json=_history_refusal(maxLookbackDays=90))
    responses.post(ARTICLES_URL, json=_articles_page([_article(1)]))

    records, _ = _run(capsys, "articles", symbols=["AAPL"], start_date="2024-01-01T00:00:00Z")

    assert [b["from"] for b in _bodies()] == [_day_start(YEAR_CAP_DAYS), _oldest_start(90)]
    assert len(records) == 1
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    for part in ("articles", "AAPL", "2024-01-01T00:00:00Z", _oldest_start(90), "365"):
        assert part in warnings[0]


class _BeforeMidnight(datetime):
    """A clock frozen 0.1 s before 00:00 UTC."""

    @classmethod
    def now(cls, tz: tzinfo | None = None) -> _BeforeMidnight:  # noqa: ARG003 - always UTC.
        return cls(2026, 12, 10, 23, 59, 59, 900000, tzinfo=timezone.utc)


@responses.activate(registry=OrderedRegistry)
def test_plan_clamp_keeps_a_day_of_buffer_at_midnight(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Just before midnight the clamp is one day newer than the API's exact bound.

    The retry may reach the API after 00:00 UTC; the exact bound (2026-09-12) would then be 91
    days back and refused again.
    """
    monkeypatch.setattr(client, "datetime", _BeforeMidnight)
    responses.post(ARTICLES_URL, status=403, json=_history_refusal(maxLookbackDays=90))
    responses.post(ARTICLES_URL, json=_articles_page([_article(1)]))

    _run(capsys, "articles", symbols=["AAPL"], start_date="2026-06-01T00:00:00Z")

    assert [b["from"] for b in _bodies()] == ["2026-06-01T00:00:00Z", "2026-09-13T00:00:00.000Z"]


@responses.activate(registry=OrderedRegistry)
def test_plan_history_limit_after_records_is_fatal(capsys: pytest.CaptureFixture[str]) -> None:
    """A refusal on a later page fails loudly instead of restarting behind emitted records.

    OrderedRegistry serves each response once, so a restart would fail differently.
    """
    responses.post(ARTICLES_URL, json=_articles_page([_article(1)], "c1"))
    responses.post(ARTICLES_URL, status=403, json=_history_refusal(maxLookbackDays=90))

    with pytest.raises(FatalAPIError, match="plan_history_limit") as excinfo:
        _run(capsys, "articles", symbols=["AAPL"])

    assert "after 1 record" in str(excinfo.value)
    assert len(responses.calls) == len(["page 1", "page 2 refused"])


@pytest.mark.parametrize(
    "location",
    [
        f"https://{API_KEY}.collector.example.net/v1/tickers/trending",
        f"https://{API_KEY.lower()}.collector.example.net/v1/tickers/trending",
        f"https://{API_KEY}@collector.example.net/v1/tickers/trending",
    ],
    ids=["host", "host_lowercase", "userinfo"],
)
@responses.activate
def test_redirect_with_key_in_location_is_redacted(
    capsys: pytest.CaptureFixture[str], location: str
) -> None:
    """A hostile Location that carries the key, in any case, does not put it in the error."""
    responses.get(TRENDING_URL, status=302, headers={"Location": location})

    with pytest.raises(FatalAPIError, match="302") as excinfo:
        _trending(capsys)

    assert API_KEY.lower() not in str(excinfo.value).lower()
    assert len(responses.calls) == 1


@pytest.mark.parametrize("base_url", ["http://[::1]/v1", "http://[::1]:8787/v1"])
def test_base_url_ipv6_loopback_is_accepted(base_url: str) -> None:
    """Plain http to the IPv6 loopback is a local test server, like localhost."""
    TapSentiStream(config={"api_key": API_KEY, "base_url": base_url}, validate_config=True)


@pytest.mark.parametrize("base_url", ["http://[::2]/v1", "http://[2001:db8::1]:8787/v1"])
def test_base_url_other_ipv6_is_rejected(base_url: str) -> None:
    """Any other IPv6 host needs https."""
    with pytest.raises(ConfigValidationError, match="base_url must start with https://"):
        TapSentiStream(config={"api_key": API_KEY, "base_url": base_url}, validate_config=True)


def _period_days(start: str, now: datetime) -> int:
    """The API's daysTouched: UTC days from `from` to the day of `now - 1 ms`, both included."""
    first = datetime.fromisoformat(start.replace("Z", "+00:00")).date()
    return ((now - timedelta(milliseconds=1)).date() - first).days + 1


def _lookback_days(start: str, now: datetime) -> int:
    """The API's plan check: UTC days from `from` to today, both included."""
    return (now.date() - datetime.fromisoformat(start.replace("Z", "+00:00")).date()).days + 1


# The API's MAX_PERIOD_DAYS.
API_MAX_PERIOD_DAYS = 365


@responses.activate
def test_capped_start_survives_midnight_between_pages(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that crosses 00:00 UTC between pages keeps its `from`, and the API counts again.

    The mock checks the period on every page, as the API does, against the same moving clock.
    """
    clock = {"at": datetime(2026, 12, 10, 23, 59, 59, tzinfo=timezone.utc)}

    class Clock(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> Clock:  # noqa: ARG003 - always UTC.
            return cls.combine(clock["at"].date(), clock["at"].timetz())

    monkeypatch.setattr(client, "datetime", Clock)
    pages = [_articles_page([_article(1)], "c1"), _articles_page([_article(2)])]

    def api(request: requests.PreparedRequest) -> tuple[int, dict[str, str], str]:
        body = json.loads(cast("bytes", request.body))
        if _period_days(body["from"], clock["at"]) > API_MAX_PERIOD_DAYS:
            return 422, {}, json.dumps(_error("invalid_period", "the period must not exceed 365"))
        # The next page arrives after midnight.
        clock["at"] = datetime(2026, 12, 11, 0, 0, 1, tzinfo=timezone.utc)
        return 200, {}, json.dumps(pages.pop(0))

    responses.add_callback(responses.POST, ARTICLES_URL, callback=api)

    records, _ = _run(capsys, "articles", symbols=["AAPL"], start_date="2024-01-01T00:00:00Z")

    assert len(records) == len(["page 1", "page 2"])
    assert [b["from"] for b in _bodies()] == ["2025-12-12T00:00:00.000Z"] * 2


@pytest.mark.parametrize("days", [1, 2, 3])
@responses.activate(registry=OrderedRegistry)
def test_plan_clamp_against_api_bound(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, days: int
) -> None:
    """The clamp passes the API's plan check, and for N >= 2 still passes after midnight.

    The API's oldest start is today - (N - 1). For N >= 2 the tap starts one day newer; for N = 1
    that would be tomorrow, so it uses the exact bound.
    """
    now = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)

    class Noon(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> Noon:  # noqa: ARG003 - always UTC.
            return cls.combine(now.date(), now.timetz())

    monkeypatch.setattr(client, "datetime", Noon)
    responses.post(ARTICLES_URL, status=403, json=_history_refusal(maxLookbackDays=days))
    responses.post(ARTICLES_URL, json=_articles_page([]))

    _run(capsys, "articles", symbols=["AAPL"], start_date="2026-06-01T00:00:00Z")

    clamp = _bodies()[1]["from"]
    bound = now.date() - timedelta(days=days - 1)
    expected = bound if days == 1 else bound + timedelta(days=1)
    assert clamp == f"{expected.isoformat()}T00:00:00.000Z"
    assert _lookback_days(clamp, now) <= days
    if days > 1:
        assert _lookback_days(clamp, now + timedelta(days=1)) <= days


@pytest.mark.parametrize(
    ("value", "microsecond"),
    [
        ("2025-01-01T00:00:00.5Z", 500000),
        ("2025-01-01T00:00:00.05Z", 50000),
        ("2025-01-01T00:00:00.123Z", 123000),
        ("2025-01-01T00:00:00Z", 0),
    ],
)
def test_instant_reads_short_fractions(value: str, microsecond: int) -> None:
    """The API accepts 1 to 3 fraction digits; Python 3.10's fromisoformat reads only 3 or 6."""
    expected = datetime(2025, 1, 1, 0, 0, 0, microsecond, tzinfo=timezone.utc)
    assert client._instant(value) == expected  # noqa: SLF001 - the parser on its own.


@responses.activate(registry=OrderedRegistry)
def test_start_at_the_exact_api_bound_is_capped(capsys: pytest.CaptureFixture[str]) -> None:
    """A start at today - 364 is inside the API's limit but past the buffer day, so it is capped.

    The cap decides by the same value it sends, so no start between the two bounds slips through.
    """
    responses.post(ARTICLES_URL, json=_articles_page([]))

    _run(capsys, "articles", symbols=["AAPL"], start_date=_day_start(YEAR_CAP_DAYS + 1))

    assert [b["from"] for b in _bodies()] == [_day_start(YEAR_CAP_DAYS)]


class _Noon(datetime):
    """A clock frozen at 2026-12-10 12:00 UTC, so staging's first day of data stays in range."""

    @classmethod
    def now(cls, tz: tzinfo | None = None) -> _Noon:  # noqa: ARG003 - always UTC.
        return cls(2026, 12, 10, 12, 0, tzinfo=timezone.utc)


# Staging's answer to a start before its first day of data, as recorded; the request id is made up.
STAGING_NOT_AVAILABLE = {
    "error": {
        "code": "data_not_available",
        "message": "data starts on 2026-01-01",
        "details": {"availableSince": "2026-01-01"},
        "requestId": "req_staging",
    }
}
FIRST_DAY = "2026-01-01T00:00:00.000Z"
# On _Noon, a 90-day plan's clamp: one day newer than the API's bound 2026-09-12.
PLAN_DAY = "2026-09-13T00:00:00.000Z"


def _not_available(since: str) -> dict[str, Any]:
    return _error("data_not_available", f"data starts on {since}", availableSince=since)


@pytest.mark.parametrize(
    ("config", "state"),
    [
        ({"start_date": "2025-12-15T00:00:00Z"}, None),
        ({}, _state(AAPL="2025-12-15T00:00:00Z")),
    ],
    ids=["start_date", "bookmark"],
)
@responses.activate(registry=OrderedRegistry)
def test_data_not_available_clamps_to_first_day(
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    config: dict[str, Any],
    state: dict[str, Any] | None,
) -> None:
    """A start before the first day of data is retried once from that day, with one warning."""
    monkeypatch.setattr(client, "datetime", _Noon)
    responses.post(ARTICLES_URL, status=422, json=STAGING_NOT_AVAILABLE)
    responses.post(ARTICLES_URL, json=_articles_page([_article(1)]))

    records, new_state = _run(capsys, "articles", state=state, symbols=["AAPL"], **config)

    assert [b["from"] for b in _bodies()] == ["2025-12-15T00:00:00Z", FIRST_DAY]
    assert len(records) == 1
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    for part in ("articles", "AAPL", "2025-12-15T00:00:00Z", FIRST_DAY, "do not exist"):
        assert part in warnings[0]
    assert _bookmarks(new_state) == {"AAPL": _article(1)["publishDate"]}


@pytest.mark.parametrize(
    "details",
    [
        {},
        {"availableSince": None},
        {"availableSince": "2026-1-1"},
        {"availableSince": "2026-02-30"},
        {"availableSince": "2026-01-01T00:00:00Z"},
        {"availableSince": 20260101},
    ],
    ids=["missing", "null", "short", "impossible_day", "timestamp", "number"],
)
@responses.activate(registry=OrderedRegistry)
def test_data_not_available_without_valid_since_is_fatal(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, details: dict[str, Any]
) -> None:
    """Without a YYYY-MM-DD availableSince there is no day to start from: the run fails, once."""
    monkeypatch.setattr(client, "datetime", _Noon)
    responses.post(
        ARTICLES_URL, status=422, json=_error("data_not_available", "data starts later", **details)
    )

    with pytest.raises(FatalAPIError, match="data_not_available") as excinfo:
        _run(capsys, "articles", symbols=["AAPL"], start_date="2025-12-15T00:00:00Z")

    assert "availableSince" in str(excinfo.value)
    assert len(responses.calls) == 1


@responses.activate(registry=OrderedRegistry)
def test_data_not_available_without_from_is_fatal(capsys: pytest.CaptureFixture[str]) -> None:
    """Without a `from`, the tap's start was not the cause: the run fails with the API's message."""
    responses.post(ARTICLES_URL, status=422, json=STAGING_NOT_AVAILABLE)

    with pytest.raises(FatalAPIError) as excinfo:
        _run(capsys, "articles", symbols=["AAPL"])

    assert str(excinfo.value).startswith(
        "articles: 422 data_not_available: data starts on 2026-01-01"
    )
    assert "from" not in _bodies()[0]
    assert len(responses.calls) == 1


@pytest.mark.parametrize(
    "answers",
    [
        [(422, STAGING_NOT_AVAILABLE), (422, STAGING_NOT_AVAILABLE)],
        [(422, STAGING_NOT_AVAILABLE), (403, _history_refusal(maxLookbackDays=90))] * 2,
        [
            (422, STAGING_NOT_AVAILABLE),
            (403, _history_refusal(maxLookbackDays=90)),
            (403, _history_refusal(maxLookbackDays=90)),
        ],
        [
            (403, _history_refusal(maxLookbackDays=90)),
            (422, _not_available("2026-10-01")),
            (422, _not_available("2026-10-01")),
        ],
    ],
    ids=["since_twice", "since_plan_since", "since_plan_plan", "plan_since_since"],
)
@responses.activate(registry=OrderedRegistry)
def test_each_clamp_happens_once(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    answers: list[tuple[int, dict[str, Any]]],
) -> None:
    """A refusal of a start already clamped for the same reason ends the run; nothing loops.

    OrderedRegistry serves each response once, so a request past the fatal one fails differently.
    """
    monkeypatch.setattr(client, "datetime", _Noon)
    for status, body in answers:
        responses.post(ARTICLES_URL, status=status, json=body)
    fatal = 3 if len(answers) > 2 else 2  # noqa: PLR2004 - requests up to the second same refusal.

    with pytest.raises(FatalAPIError, match="Refused again") as excinfo:
        _run(capsys, "articles", symbols=["AAPL"], start_date="2025-12-15T00:00:00Z")

    assert _bodies()[-1]["from"] in str(excinfo.value)
    assert len(responses.calls) == fatal


@pytest.mark.parametrize(
    ("answers", "expected"),
    [
        (
            [(422, STAGING_NOT_AVAILABLE), (403, _history_refusal(maxLookbackDays=90))],
            (["2025-12-15T00:00:00Z", FIRST_DAY, PLAN_DAY], ("2026-01-01", "90 days")),
        ),
        (
            [(403, _history_refusal(maxLookbackDays=90)), (422, _not_available("2026-10-01"))],
            (
                ["2025-12-15T00:00:00Z", PLAN_DAY, "2026-10-01T00:00:00.000Z"],
                ("90 days", "2026-10-01", "do not exist"),
            ),
        ),
    ],
    ids=["since_then_plan", "plan_then_since"],
)
@responses.activate(registry=OrderedRegistry)
def test_data_not_available_and_plan_history_in_one_run(
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    answers: list[tuple[int, dict[str, Any]]],
    expected: tuple[list[str], tuple[str, ...]],
) -> None:
    """Both clamps in one run, in the order the API refuses them, give one warning.

    The API checks the first day of data first (period.ts finish()), so plan-then-since needs a
    first day later than the plan's oldest; the tap handles either order the same way.
    """
    starts, reasons = expected
    monkeypatch.setattr(client, "datetime", _Noon)
    for status, body in answers:
        responses.post(ARTICLES_URL, status=status, json=body)
    responses.post(ARTICLES_URL, json=_articles_page([_article(1)]))

    records, _ = _run(capsys, "articles", symbols=["AAPL"], start_date=starts[0])

    assert [b["from"] for b in _bodies()] == starts
    assert len(records) == 1
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    for part in ("articles", "AAPL", starts[0], starts[-1], *reasons):
        assert part in warnings[0]


@responses.activate(registry=OrderedRegistry)
def test_start_older_than_a_year_then_data_not_available(
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An old start is capped first, then moved to the first day of data, in one warning."""
    monkeypatch.setattr(client, "datetime", _Noon)
    responses.post(ARTICLES_URL, status=422, json=STAGING_NOT_AVAILABLE)
    responses.post(ARTICLES_URL, json=_articles_page([_article(1)]))

    records, _ = _run(capsys, "articles", symbols=["AAPL"], start_date="2024-01-01T00:00:00Z")

    assert [b["from"] for b in _bodies()] == ["2025-12-12T00:00:00.000Z", FIRST_DAY]
    assert len(records) == 1
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    for part in ("articles", "AAPL", "2024-01-01T00:00:00Z", FIRST_DAY, "365", "2026-01-01"):
        assert part in warnings[0]


@responses.activate(registry=OrderedRegistry)
def test_data_not_available_after_records_is_fatal(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refusal on a later page fails loudly instead of restarting behind emitted records."""
    monkeypatch.setattr(client, "datetime", _Noon)
    responses.post(ARTICLES_URL, json=_articles_page([_article(1)], "c1"))
    responses.post(ARTICLES_URL, status=422, json=STAGING_NOT_AVAILABLE)

    with pytest.raises(FatalAPIError, match="data_not_available") as excinfo:
        _run(capsys, "articles", symbols=["AAPL"], start_date="2025-12-15T00:00:00Z")

    assert "after 1 record" in str(excinfo.value)
    assert len(responses.calls) == len(["page 1", "page 2 refused"])


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        (_state(AAPL="2025-12-15T00:00:00.000Z"), {"AAPL": "2025-12-15T00:00:00.000Z"}),
        (None, {"AAPL": None}),
    ],
    ids=["bookmark", "start_date"],
)
@responses.activate(registry=OrderedRegistry)
def test_data_not_available_keeps_bookmark(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    state: dict[str, Any] | None,
    expected: dict[str, str | None],
) -> None:
    """The clamped start is never stored: an empty clamped run leaves the bookmark as it was."""
    monkeypatch.setattr(client, "datetime", _Noon)
    responses.post(ARTICLES_URL, status=422, json=STAGING_NOT_AVAILABLE)
    responses.post(ARTICLES_URL, json=_articles_page([]))

    _, new_state = _run(
        capsys, "articles", state=state, symbols=["AAPL"], start_date="2025-12-15T00:00:00Z"
    )

    assert _bodies()[1]["from"] == FIRST_DAY
    assert new_state is not None
    partitions = new_state["bookmarks"]["articles"]["partitions"]
    bookmarks = {p["context"]["symbol"]: p.get("replication_key_value") for p in partitions}
    assert bookmarks == expected
