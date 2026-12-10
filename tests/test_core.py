"""Tests for the tap configuration and the shared REST client."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import responses
from responses import matchers
from singer_sdk import typing as th
from singer_sdk.exceptions import FatalAPIError
from singer_sdk.testing import get_tap_test_class

from tap_sentistream.client import SentiStreamStream
from tap_sentistream.tap import TapSentiStream
from tests.test_streams import (
    ARTICLES,
    ARTICLES_URL,
    FIXTURE,
    MARKET,
    MARKET_URL,
    TRENDING_URL,
    _articles_page,
    _at_offset,
    _entries,
    _page,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

API_KEY = "LSP-TEST"
HEALTH_URL = "https://api.sentistream.dev/v1/health"
FIRST_ARTICLES_PAGE = {
    "query": "ticker:AAPL",
    "pageSize": 100,
    "orderBy": "publishDate",
    "order": "ASC",
}

_StandardTests = get_tap_test_class(
    TapSentiStream, config={"api_key": API_KEY, "symbols": ["AAPL"]}
)


class TestTapSentiStream(_StandardTests):  # type: ignore[misc,valid-type]
    """The SDK's standard tests (catalog, schema, primary keys, records, state) on all streams."""

    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def _api(cls) -> Iterator[None]:
        """Answer every request of the class-wide sync and the per-test runs, over two pages each.

        Class scope and its own mock, because the SDK syncs once per class before the tests.
        """
        with responses.RequestsMock(assert_all_requests_are_fired=False) as api:
            # Ids cmp_0003..cmp_0102, so the second page's cmp_0001 stays unique.
            api.get(TRENDING_URL, json=_page(_entries(103)[3:], 103), match=_at_offset(0))
            api.get(TRENDING_URL, json=_page(FIXTURE["results"], 103), match=_at_offset(100))
            api.get(MARKET_URL, json=MARKET)
            api.post(
                ARTICLES_URL,
                json=_articles_page(ARTICLES["articles"][:2], "c1"),
                match=[matchers.json_params_matcher(FIRST_ARTICLES_PAGE)],
            )
            api.post(
                ARTICLES_URL,
                json=_articles_page(ARTICLES["articles"][2:]),
                match=[matchers.json_params_matcher({"cursor": "c1"}, strict_match=False)],
            )
            yield


class HealthStream(SentiStreamStream):
    """Test-only stream against GET /health."""

    name = "health"
    path = "/health"
    records_jsonpath = "$"
    schema = th.PropertiesList(th.Property("status", th.StringType)).to_dict()


def _health_stream() -> HealthStream:
    return HealthStream(TapSentiStream(config={"api_key": API_KEY}, validate_config=True))


@responses.activate
def test_api_key_goes_into_header_not_url() -> None:
    """The key travels in the X-API-Key header and never in the URL."""
    responses.get(HEALTH_URL, json={"status": "ok"})

    records = list(_health_stream().get_records(context=None))

    assert records == [{"status": "ok"}]
    request = responses.calls[0].request
    assert request.headers["X-API-Key"] == API_KEY
    assert API_KEY not in str(request.url)


@responses.activate
def test_invalid_key_raises_without_printing_key() -> None:
    """A 401 stops the tap with a message that does not contain the key."""
    responses.get(HEALTH_URL, status=401, json={"error": "unauthorized"})

    with pytest.raises(FatalAPIError, match="Invalid API key") as excinfo:
        list(_health_stream().get_records(context=None))

    assert API_KEY not in str(excinfo.value)
