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
from typing import Any

import pytest
import responses
from responses.registries import OrderedRegistry
from singer_sdk.exceptions import FatalAPIError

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
    _entries,
    _offsets,
    _page,
    _run,
    _state,
    _warnings,
)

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


@responses.activate(registry=OrderedRegistry)
def test_plan_history_limit_skips_stream(
    capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    """A start date beyond the plan's history skips that symbol with a warning, not the run.

    plan_history_limit depends on the symbol's own start, so a symbol with a recent bookmark still
    syncs; skipping the whole stream would starve it on every run.
    """
    aapl = "2026-12-09T00:00:00.000Z"
    responses.post(
        ARTICLES_URL,
        status=403,
        json=_error("plan_history_limit", "Period exceeds the plan history", maxLookbackDays=90),
    )
    responses.post(ARTICLES_URL, json=_articles_page([_article(1)]))

    records, state = _run(
        capsys,
        "articles",
        state=_state(AAPL=aapl),
        symbols=["SAP.DE", "AAPL"],
        start_date="2025-01-01T00:00:00Z",
    )

    assert [r["symbol"] for r in records] == ["AAPL"]
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "articles" in warnings[0]
    assert "plan_history_limit" in warnings[0]
    assert "SAP.DE" in warnings[0]
    assert state is not None
    partitions = state["bookmarks"]["articles"]["partitions"]
    bookmarks = {p["context"]["symbol"]: p.get("replication_key_value") for p in partitions}
    assert bookmarks["AAPL"] == _article(1)["publishDate"]
    assert bookmarks.get("SAP.DE") is None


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
