"""Stream type classes for tap-sentistream."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from functools import cached_property
from typing import TYPE_CHECKING, Any

from singer_sdk import typing as th
from singer_sdk.pagination import OffsetPaginator

from tap_sentistream.client import SentiStreamStream

if sys.version_info >= (3, 12):
    from typing import override
else:
    from typing_extensions import override

if TYPE_CHECKING:
    import logging
    from collections.abc import Iterable

    import requests
    from singer_sdk.helpers.types import Context, Record

# The API's largest `limit`; it refuses unknown query parameters, so this is not `pageSize`.
PAGE_SIZE = 100
# Each entity type names its identifier differently.
ENTITY_ID_KEYS = ("companyId", "cryptoId", "commodityId")


class TotalOffsetPaginator(OffsetPaginator):
    """Offset pages until the response's `total` is reached."""

    def __init__(self, logger: logging.Logger) -> None:
        """Start at offset 0 with the API's largest page."""
        super().__init__(start_value=0, page_size=PAGE_SIZE)
        self._logger = logger

    @override
    def has_more(self, response: requests.Response) -> bool:
        body = response.json()
        results = body.get("results") or []
        total = body.get("total")
        if total is None:
            # Without a total, a short page is the last one.
            return len(results) >= self.page_size
        return self.current_value + len(results) < total

    @override
    def continue_if_empty(self, response: requests.Response) -> bool:
        body = response.json()
        total = body.get("total")
        if not body.get("results") and total is not None and total > self.current_value:
            # The live API does this past the plan's top N; say so instead of ending silently.
            self._logger.warning(
                "Empty page at offset %d while total=%d; stopping. The plan may cap the ranking.",
                self.current_value,
                total,
            )
        return False


class TrendingTickersStream(SentiStreamStream):
    """Ranking of entities from GET /tickers/trending, a full snapshot per run."""

    name = "trending_tickers"
    path = "/tickers/trending"
    records_jsonpath = "$.results[*]"
    primary_keys = ("fetchedAt", "platform", "entity_id")
    replication_key = None

    schema = th.PropertiesList(
        th.Property("fetchedAt", th.DateTimeType, required=True),
        th.Property("platform", th.StringType, required=True),
        th.Property("window", th.StringType),
        th.Property("entity_id", th.StringType, required=True),
        th.Property("entity", th.ObjectType()),
        th.Property("buzzScore", th.NumberType),
        th.Property("signal", th.StringType),
        th.Property("signalConfidence", th.NumberType),
        th.Property("trend", th.StringType),
        th.Property("trendBasis", th.StringType),
        th.Property("mentions", th.IntegerType),
        th.Property("sentimentScore", th.NumberType),
        th.Property("trendHistory", th.ArrayType(th.NumberType)),
        th.Property("socialDominance", th.NumberType),
        th.Property("sentimentRelative", th.NumberType),
        th.Property("attentionZ", th.NumberType),
        th.Property("attentionSpike", th.BooleanType),
        th.Property("spikeEvent", th.ObjectType()),
        th.Property("divergence", th.NumberType),
        th.Property("bullishPct", th.NumberType),
        th.Property("bearishPct", th.NumberType),
        th.Property("uniquePosts", th.IntegerType),
        th.Property("uniqueSources", th.IntegerType),
        th.Property("totalUpvotes", th.IntegerType),
        th.Property("tradeCount", th.IntegerType),
        th.Property("marketCount", th.IntegerType),
        th.Property("currentMarketCount", th.IntegerType),
        th.Property("uniqueTraders", th.IntegerType),
        th.Property("totalLiquidity", th.NumberType),
        th.Property("sourceFigures", th.ObjectType()),
    ).to_dict()

    _previous_page: list[Any] | None = None

    @cached_property
    def fetched_at(self) -> str:
        """One UTC time for the whole run, so its records form one snapshot."""
        return datetime.now(timezone.utc).isoformat()

    @override
    def get_new_paginator(self) -> TotalOffsetPaginator:
        return TotalOffsetPaginator(self.logger)

    @override
    def get_url_params(
        self, context: Context | None, next_page_token: Any | None
    ) -> dict[str, Any]:
        return {
            "platform": self.config["platform"],
            "window": self.config["window"],
            "assetType": self.config["asset_type"],
            "limit": PAGE_SIZE,
            "offset": next_page_token,
        }

    @override
    def parse_response(self, response: requests.Response) -> Iterable[dict[str, Any]]:
        results = response.json().get("results")
        if results and results == self._previous_page:
            # The server ignored offset; an empty page ends the pagination without duplicates.
            self.logger.warning("Page repeated the previous one; the server ignored offset.")
            return
        self._previous_page = results
        yield from super().parse_response(response)

    @override
    def post_process(self, row: Record, context: Context | None = None) -> Record | None:
        entity = row.get("entity") or {}
        row["entity_id"] = next((entity[key] for key in ENTITY_ID_KEYS if key in entity), None)
        row["platform"] = self.config["platform"]
        row["window"] = self.config["window"]
        row["fetchedAt"] = self.fetched_at
        return row


class MarketSentimentStream(SentiStreamStream):
    """One market per platform from GET /market/sentiment, a full snapshot per run."""

    name = "market_sentiment"
    path = "/market/sentiment"
    records_jsonpath = "$.markets[*]"
    primary_keys = ("platform", "period_from", "period_to")
    replication_key = None

    schema = th.PropertiesList(
        th.Property("platform", th.StringType, required=True),
        th.Property("period_from", th.StringType, required=True),
        th.Property("period_to", th.StringType, required=True),
        th.Property("period", th.ObjectType()),
        th.Property("marketBuzz", th.NumberType),
        th.Property("trend", th.StringType),
        th.Property("activityIndex", th.NumberType),
        th.Property("activeEntities", th.IntegerType),
        th.Property("sentimentScore", th.NumberType),
        th.Property("bullishPct", th.NumberType),
        th.Property("bearishPct", th.NumberType),
        th.Property("history", th.ArrayType(th.ObjectType())),
        th.Property("drivers", th.ArrayType(th.ObjectType())),
        th.Property("dataQuality", th.ObjectType()),
        th.Property("mentions", th.IntegerType),
        th.Property("positiveCount", th.IntegerType),
        th.Property("negativeCount", th.IntegerType),
        th.Property("neutralCount", th.IntegerType),
        th.Property("marketCount", th.IntegerType),
        th.Property("openMarketCount", th.IntegerType),
        th.Property("totalLiquidity", th.NumberType),
        th.Property("tradeCount", th.IntegerType),
        th.Property("uniqueTraders", th.IntegerType),
        th.Property("uniquePosts", th.IntegerType),
        th.Property("uniqueSources", th.IntegerType),
        th.Property("uniqueAuthors", th.IntegerType),
        th.Property("totalUpvotes", th.IntegerType),
    ).to_dict()

    @override
    def get_url_params(
        self, context: Context | None, next_page_token: Any | None
    ) -> dict[str, Any]:
        return {
            "platform": self.config["platform"],
            "window": self.config["window"],
            "assetType": self.config["asset_type"],
            # A string: requests would send the bool as "True", which the API refuses.
            "clamp": "true",
        }

    @override
    def post_process(self, row: Record, context: Context | None = None) -> Record | None:
        period = row.get("period") or {}
        row["period_from"] = period.get("from")
        row["period_to"] = period.get("to")
        return row
