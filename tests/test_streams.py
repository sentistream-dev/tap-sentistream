"""Tests for the trending_tickers and market_sentiment streams.

The fixtures are built by hand from the OpenAPI schemas TrendingEntry and MarketResponse; no
response of a live API.
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
import responses
from responses import matchers
from responses.registries import OrderedRegistry

from tap_sentistream.client import SentiStreamStream
from tap_sentistream.tap import TapSentiStream

API_KEY = "LSP-TEST"
TRENDING_URL = "https://api.sentistream.dev/v1/tickers/trending"
MARKET_URL = "https://api.sentistream.dev/v1/market/sentiment"
FIXTURES = Path(__file__).parent / "fixtures"
FIXTURE = json.loads((FIXTURES / "trending.json").read_text())
MARKET = json.loads((FIXTURES / "market.json").read_text())


@pytest.fixture(autouse=True)
def _no_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unexpected request fails at once instead of backing off for half a minute."""
    monkeypatch.setattr(SentiStreamStream, "backoff_max_tries", lambda _self: 1)


def _sync(
    capsys: pytest.CaptureFixture[str], stream: str = "trending_tickers", **config: Any
) -> list[dict[str, Any]]:
    """Sync one stream and return the records it writes, as a target would read them."""
    tap = TapSentiStream(config={"api_key": API_KEY, **config}, validate_config=True)
    tap.streams[stream].sync()
    messages = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    return [m["record"] for m in messages if m["type"] == "RECORD"]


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


@responses.activate
def test_trending_warns_on_empty_page_before_total(
    capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    """An empty page while total says more ends the stream with a warning, not silently.

    The live API does this past the plan's top N: offset 100 returns no rows, total stays true.
    """
    page = _entries(100)
    responses.get(TRENDING_URL, json=_page(page, 2000), match=_at_offset(0))
    responses.get(TRENDING_URL, json=_page([], 2000), match=_at_offset(100))

    records = _sync(capsys)

    assert len(records) == len(page)
    assert _offsets() == ["0", "100"]
    assert any("total=2000" in message for message in _warnings(caplog))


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
