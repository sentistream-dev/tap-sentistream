"""Tests for the trending_tickers, market_sentiment and articles streams.

The fixtures are built by hand from the OpenAPI schemas TrendingEntry, MarketResponse and
ArticleSearchResponse; no response of a live API.
"""

from __future__ import annotations

import copy
import json
import logging
from datetime import timedelta, timezone
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, urlsplit

import pytest
import responses
from responses import matchers
from responses.registries import OrderedRegistry

from tap_sentistream import client, streams
from tap_sentistream.client import SentiStreamStream
from tap_sentistream.tap import TapSentiStream

API_KEY = "LSP-TEST"
TRENDING_URL = "https://api.sentistream.dev/v1/tickers/trending"
MARKET_URL = "https://api.sentistream.dev/v1/market/sentiment"
ARTICLES_URL = "https://api.sentistream.dev/v1/articles/search"
FIXTURES = Path(__file__).parent / "fixtures"
FIXTURE = json.loads((FIXTURES / "trending.json").read_text())
MARKET = json.loads((FIXTURES / "market.json").read_text())
ARTICLES = json.loads((FIXTURES / "articles.json").read_text())


@pytest.fixture(autouse=True)
def _no_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unexpected request fails at once instead of backing off for half a minute."""
    monkeypatch.setattr(SentiStreamStream, "backoff_max_tries", lambda _self: 1)


def _run(
    capsys: pytest.CaptureFixture[str],
    stream: str,
    state: dict[str, Any] | None = None,
    **config: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Sync one stream; return its records and its last state, as a target would read them."""
    tap = TapSentiStream(config={"api_key": API_KEY, **config}, state=state, validate_config=True)
    tap.streams[stream].sync()
    messages = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    states = [m["value"] for m in messages if m["type"] == "STATE"]
    return [m["record"] for m in messages if m["type"] == "RECORD"], (
        states[-1] if states else None
    )


def _sync(
    capsys: pytest.CaptureFixture[str], stream: str = "trending_tickers", **config: Any
) -> list[dict[str, Any]]:
    """Sync one stream and return the records it writes."""
    return _run(capsys, stream, **config)[0]


def _entries(count: int) -> list[dict[str, Any]]:
    """`count` company entries with distinct ids, copied from the fixture's first entry."""
    entries = []
    for i in range(count):
        entry = copy.deepcopy(FIXTURE["results"][0])
        entry["entity"]["companyId"] = f"cmp_{i:04d}"
        entries.append(entry)
    return entries


def _page(results: list[dict[str, Any]], total: int | None) -> dict[str, Any]:
    body = {key: value for key, value in FIXTURE.items() if key != "total"}
    body["results"] = results
    if total is not None:
        body["total"] = total
    return body


def _at_offset(offset: int) -> list[Any]:
    return [matchers.query_param_matcher({"offset": str(offset)}, strict_match=False)]


def _offsets() -> list[str]:
    return [
        parse_qs(urlsplit(str(call.request.url)).query)["offset"][0] for call in responses.calls
    ]


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


@responses.activate
def test_trending_record_fields(capsys: pytest.CaptureFixture[str]) -> None:
    """Each record keeps the entry, nested objects included, and adds the run fields."""
    responses.get(TRENDING_URL, json=FIXTURE)

    records = _sync(capsys, platform="reddit")

    assert [r["entity_id"] for r in records] == ["cmp_0001", "cry_0001", "com_0001"]
    assert records[0]["entity"] == FIXTURE["results"][0]["entity"]
    assert records[0]["spikeEvent"] == FIXTURE["results"][0]["spikeEvent"]
    assert records[1]["trendHistory"] == FIXTURE["results"][1]["trendHistory"]
    assert records[1]["signal"] is None
    assert {r["platform"] for r in records} == {"reddit"}
    assert {r["window"] for r in records} == {"24h"}
    # One fetchedAt per run, in UTC.
    assert len({r["fetchedAt"] for r in records}) == 1
    assert records[0]["fetchedAt"].endswith("+00:00")


@responses.activate
def test_trending_paginates_by_offset(capsys: pytest.CaptureFixture[str]) -> None:
    """100 + 30 entries with total=130 give 130 records over two offset pages."""
    entries = _entries(130)
    responses.get(TRENDING_URL, json=_page(entries[:100], 130), match=_at_offset(0))
    responses.get(TRENDING_URL, json=_page(entries[100:], 130), match=_at_offset(100))

    records = _sync(capsys)

    assert [r["entity_id"] for r in records] == [e["entity"]["companyId"] for e in entries]
    assert _offsets() == ["0", "100"]


@responses.activate
def test_trending_empty_results(
    capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    """An empty ranking ends the stream without records, error or warning."""
    responses.get(TRENDING_URL, json=_page([], 0))

    records = _sync(capsys)

    assert records == []
    assert len(responses.calls) == 1
    assert _warnings(caplog) == []


@responses.activate
def test_trending_sends_platform_and_window(capsys: pytest.CaptureFixture[str]) -> None:
    """The query carries the settings under the API's parameter names."""
    responses.get(TRENDING_URL, json=_page([], 0))

    _sync(capsys, platform="reddit", window="24h")

    query = parse_qs(urlsplit(str(responses.calls[0].request.url)).query)
    assert query == {
        "platform": ["reddit"],
        "window": ["24h"],
        "assetType": ["stock,etf"],
        "limit": ["100"],
        "offset": ["0"],
    }


@responses.activate
def test_trending_stops_after_short_page_without_total(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Without `total`, a page shorter than the page size is the last one."""
    entries = _entries(130)
    responses.get(TRENDING_URL, json=_page(entries[:100], None), match=_at_offset(0))
    responses.get(TRENDING_URL, json=_page(entries[100:], None), match=_at_offset(100))

    records = _sync(capsys)

    assert len(records) == len(entries)
    assert _offsets() == ["0", "100"]


@responses.activate(registry=OrderedRegistry)
def test_trending_stops_when_server_repeats_page(
    capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    """A server that ignores offset and grows total must not loop or duplicate records.

    OrderedRegistry serves each response once, so a third request fails the test.
    """
    page = _entries(100)
    responses.get(TRENDING_URL, json=_page(page, 200))
    responses.get(TRENDING_URL, json=_page(page, 300))

    records = _sync(capsys)

    assert len(records) == len(page)
    assert _offsets() == ["0", "100"]
    assert any("repeated" in message for message in _warnings(caplog))


def _infos(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]


# The warning the API puts on a page its top 100 cuts (tickers.ts rankingPage).
RANKING_CUT = {"code": "plan_feature_omitted", "value": "rankingLimit:100"}


@pytest.mark.parametrize("warnings", [[RANKING_CUT], []], ids=["stated", "not_stated"])
@responses.activate
def test_trending_end_of_ranking_is_info(
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    warnings: list[dict[str, str]],
) -> None:
    """The empty page at position 100, where every plan's ranking ends, is logged at INFO.

    The first page does not state the cap (its limit is not cut), so the tap still asks once more;
    the total stays true past the cap (R6-F13).
    """
    caplog.set_level(logging.INFO)
    page = _entries(100)
    responses.get(TRENDING_URL, json=_page(page, 4293), match=_at_offset(0))
    responses.get(
        TRENDING_URL, json={**_page([], 4293), "warnings": warnings}, match=_at_offset(100)
    )

    records = _sync(capsys)

    assert len(records) == len(page)
    assert _offsets() == ["0", "100"]
    assert _warnings(caplog) == []
    assert any("The ranking ends at position 100" in message for message in _infos(caplog))


@responses.activate
def test_trending_warns_on_empty_page_before_cap(
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty page before position 100 while total says more is still a warning.

    A page size of 40 puts the second request at offset 40.
    """
    monkeypatch.setattr(streams, "PAGE_SIZE", 40)
    responses.get(TRENDING_URL, json=_page(_entries(40), 200), match=_at_offset(0))
    responses.get(TRENDING_URL, json=_page([], 200), match=_at_offset(40))

    records = _sync(capsys)

    assert len(records) == len(["entry"] * 40)
    assert _offsets() == ["0", "40"]
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "offset 40" in warnings[0]
    assert "total=200" in warnings[0]


@responses.activate
def test_trending_warns_on_cap_below_documented(
    capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    """A cap below the documented top 100, as the API's warning states it, is still a warning."""
    cut = {"code": "plan_feature_omitted", "value": "rankingLimit:20"}
    responses.get(
        TRENDING_URL, json={**_page(_entries(20), 4293), "warnings": [cut]}, match=_at_offset(0)
    )
    responses.get(TRENDING_URL, json={**_page([], 4293), "warnings": [cut]}, match=_at_offset(100))

    records = _sync(capsys)

    assert len(records) == len(["entry"] * 20)
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    for part in ("offset 100", "total=4293", "rankingLimit:20"):
        assert part in warnings[0]


@responses.activate
def test_market_one_record_per_platform(capsys: pytest.CaptureFixture[str]) -> None:
    """Each market is one record, keyed by its platform and its own period."""
    responses.get(MARKET_URL, json=MARKET)

    records = _sync(capsys, "market_sentiment")

    assert [r["platform"] for r in records] == ["reddit", "news"]
    for record, market in zip(records, MARKET["markets"], strict=True):
        assert record["period_from"] == market["period"]["from"]
        assert record["period_to"] == market["period"]["to"]
        assert record["period"] == market["period"]
    assert records[0]["history"] == MARKET["markets"][0]["history"]
    assert records[0]["drivers"] == MARKET["markets"][0]["drivers"]
    assert records[1]["dataQuality"] == MARKET["markets"][1]["dataQuality"]
    assert records[1]["marketBuzz"] is None


@responses.activate
def test_market_sends_clamp(capsys: pytest.CaptureFixture[str]) -> None:
    """The query carries clamp=true (lowercase, the API refuses True) and the settings."""
    responses.get(MARKET_URL, json={**MARKET, "markets": []})

    _sync(capsys, "market_sentiment", platform="reddit")

    query = parse_qs(urlsplit(str(responses.calls[0].request.url)).query)
    assert query == {
        "platform": ["reddit"],
        "window": ["24h"],
        "assetType": ["stock,etf"],
        "clamp": ["true"],
    }


@responses.activate
def test_market_empty_markets(
    capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    """`markets: []` ends the stream without records, error or warning."""
    responses.get(MARKET_URL, json={**MARKET, "markets": []})

    records = _sync(capsys, "market_sentiment")

    assert records == []
    assert len(responses.calls) == 1
    assert _warnings(caplog) == []


def _hours_ago(hours: int) -> str:
    """A whole hour before the tap's clock, so a bookmark or start never ages past the API's cap."""
    at = client.datetime.now(timezone.utc) - timedelta(hours=hours)
    return at.strftime("%Y-%m-%dT%H:00:00.000Z")


def _article(i: int, publish_date: str | None = None) -> dict[str, Any]:
    """The fixture's first article with its own id and, oldest first, its own publishDate."""
    article = copy.deepcopy(ARTICLES["articles"][0])
    article["id"] = f"3f1c2a4e-8b7d-4c1a-9e2f-{i:012d}"
    article["publishDate"] = publish_date or f"2026-12-09T{i:02d}:00:00.000Z"
    return article


def _articles_page(
    articles: list[dict[str, Any]], next_cursor: str | None = None
) -> dict[str, Any]:
    body = {**ARTICLES, "articles": articles}
    if next_cursor is not None:
        body["nextCursor"] = next_cursor
    return body


def _bodies() -> list[dict[str, Any]]:
    return [json.loads(cast("bytes", call.request.body)) for call in responses.calls]


def _bookmarks(state: dict[str, Any] | None) -> dict[str, str]:
    assert state is not None
    partitions = state["bookmarks"]["articles"]["partitions"]
    return {p["context"]["symbol"]: p["replication_key_value"] for p in partitions}


def _state(**bookmarks: str) -> dict[str, Any]:
    partitions = [
        {
            "context": {"symbol": symbol},
            "replication_key": "publishDate",
            "replication_key_value": v,
        }
        for symbol, v in bookmarks.items()
    ]
    return {"bookmarks": {"articles": {"partitions": partitions}}}


@responses.activate(registry=OrderedRegistry)
def test_articles_follow_next_cursor(capsys: pytest.CaptureFixture[str]) -> None:
    """Two pages joined by nextCursor give every article once, tagged with its symbol.

    OrderedRegistry serves each response once, so a third request fails the test.
    """
    responses.post(ARTICLES_URL, json=_articles_page(ARTICLES["articles"][:2], "c1"))
    responses.post(ARTICLES_URL, json=_articles_page(ARTICLES["articles"][2:]))

    records = _sync(capsys, "articles", symbols=["AAPL"])

    assert [r["id"] for r in records] == [a["id"] for a in ARTICLES["articles"]]
    assert {r["symbol"] for r in records} == {"AAPL"}
    assert records[0]["companies"] == ARTICLES["articles"][0]["companies"]
    assert records[0]["publishDate"] == ARTICLES["articles"][0]["publishDate"]
    assert records[1]["events"] == ARTICLES["articles"][1]["events"]
    assert records[1]["filingItems"] == ["8.01", "9.01"]
    assert records[1]["summary"] is None
    # Oldest first, so the bookmark only moves forward; the cursor is bound to this order.
    page = {"query": "ticker:AAPL", "pageSize": 100, "orderBy": "publishDate", "order": "ASC"}
    assert _bodies() == [page, {**page, "cursor": "c1"}]
    # The route takes no query parameter (D-332): everything goes in the body.
    assert [urlsplit(str(call.request.url)).query for call in responses.calls] == ["", ""]


@pytest.mark.parametrize("cursors", [["c1", "c1"], ["c1", "c2", "c1"]])
@responses.activate(registry=OrderedRegistry)
def test_articles_stop_on_repeated_cursor(
    capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture, cursors: list[str]
) -> None:
    """A cursor the server gave before ends the loop with a warning, not with another request.

    OrderedRegistry serves each response once, so one more request fails the test.
    """
    for i, cursor in enumerate(cursors):
        responses.post(ARTICLES_URL, json=_articles_page([_article(i)], cursor))

    records = _sync(capsys, "articles", symbols=["AAPL"])

    assert len(records) == len(cursors)
    assert [body.get("cursor") for body in _bodies()] == [None, *cursors[:-1]]
    assert any("repeated" in message for message in _warnings(caplog))


@pytest.mark.parametrize("config", [{}, {"symbols": []}])
@responses.activate
def test_articles_skipped_without_symbols(
    capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture, config: dict[str, Any]
) -> None:
    """Without symbols the stream sends no request and says so once."""
    records = _sync(capsys, "articles", **config)

    assert records == []
    assert len(responses.calls) == 0
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "symbols" in warnings[0]


@responses.activate(registry=OrderedRegistry)
def test_articles_incremental_state(capsys: pytest.CaptureFixture[str]) -> None:
    """Run 1 starts at start_date and bookmarks the newest article; run 2 starts at that bookmark.

    Run 2 gets no article, and its bookmark stays put instead of falling back to start_date.
    """
    start = _hours_ago(48)
    page = copy.deepcopy(ARTICLES)
    for hours, article in zip([3, 2, 1], page["articles"], strict=True):
        article["publishDate"] = _hours_ago(hours)
    newest = page["articles"][-1]["publishDate"]
    responses.post(ARTICLES_URL, json=page)
    responses.post(ARTICLES_URL, json=_articles_page([]))

    _, first = _run(capsys, "articles", symbols=["AAPL"], start_date=start)
    _, second = _run(capsys, "articles", state=first, symbols=["AAPL"], start_date=start)

    assert [body["from"] for body in _bodies()] == [start, newest]
    assert _bookmarks(first) == {"AAPL": newest}
    assert _bookmarks(second) == {"AAPL": newest}


@responses.activate
def test_articles_empty_results(
    capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    """`articles: []` ends the stream without records, error or warning."""
    responses.post(ARTICLES_URL, json=_articles_page([]))

    records = _sync(capsys, "articles", symbols=["AAPL"])

    assert records == []
    assert len(responses.calls) == 1
    assert _warnings(caplog) == []


@responses.activate(registry=OrderedRegistry)
def test_articles_symbols_keep_separate_state(capsys: pytest.CaptureFixture[str]) -> None:
    """Each symbol starts at its own bookmark and moves only its own."""
    aapl, sap, newer = _hours_ago(4), _hours_ago(28), _hours_ago(2)
    responses.post(ARTICLES_URL, json=_articles_page([_article(0, newer)]))
    responses.post(ARTICLES_URL, json=_articles_page([]))

    records, state = _run(
        capsys, "articles", state=_state(AAPL=aapl, **{"SAP.DE": sap}), symbols=["AAPL", "SAP.DE"]
    )

    assert [(b["query"], b["from"]) for b in _bodies()] == [
        ("ticker:AAPL", aapl),
        ("ticker:SAP.DE", sap),
    ]
    assert [r["symbol"] for r in records] == ["AAPL"]
    assert _bookmarks(state) == {"AAPL": newer, "SAP.DE": sap}
