"""Stream type classes for tap-sentistream."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from functools import cached_property
from typing import TYPE_CHECKING, Any, cast

from singer_sdk import typing as th
from singer_sdk.pagination import JSONPathPaginator, OffsetPaginator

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

# The API's largest page: `limit` on rankings (which refuse `pageSize`), `pageSize` on searches.
PAGE_SIZE = 100
# The last position of the trending ranking on every plan (OpenAPI /tickers/trending: "top 100 on
# every plan"). The first page does not say so, so the tap learns the end from an empty page.
RANKING_CAP = 100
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
            # The API's plan_feature_omitted warning names the cap as rankingLimit:N.
            caps = {
                str(w.get("value"))
                for w in body.get("warnings") or []
                if isinstance(w, dict) and str(w.get("value")).startswith("rankingLimit:")
            }
            if self.current_value == RANKING_CAP and caps <= {f"rankingLimit:{RANKING_CAP}"}:
                self._logger.info(
                    "The ranking ends at position %d; the API serves no more (total=%d).",
                    RANKING_CAP,
                    total,
                )
            else:
                self._logger.warning(
                    "Empty page at offset %d while total=%d; stopping. The API documents a top "
                    "%d on every plan; this answer states %s.",
                    self.current_value,
                    total,
                    RANKING_CAP,
                    ", ".join(sorted(caps)) or "no cap",
                )
        return False


class UniqueCursorPaginator(JSONPathPaginator):
    """Follows `nextCursor` and stops, instead of looping, on a cursor it has seen before."""

    def __init__(self, logger: logging.Logger) -> None:
        """Read the cursor from the body's `nextCursor`."""
        super().__init__("$.nextCursor")
        self._logger = logger
        self._seen: set[str] = set()

    @override
    def has_more(self, response: requests.Response) -> bool:
        cursor = self.get_next(response)
        if cursor in self._seen:
            self._logger.warning("The server repeated cursor %s; stopping.", cursor)
            return False
        if cursor:
            self._seen.add(cursor)
        return True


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
        # OpenAPI TrendingEntry: null for a day without rows.
        th.Property("trendHistory", th.ArrayType(th.NumberType(nullable=True))),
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


class ArticlesStream(SentiStreamStream):
    """News articles per symbol from POST /articles/search, incremental by publishDate."""

    name = "articles"
    path = "/articles/search"
    http_method = "POST"
    records_jsonpath = "$.articles[*]"
    primary_keys = ("id", "symbol")
    replication_key = "publishDate"

    schema = th.PropertiesList(
        th.Property("id", th.StringType, required=True),
        th.Property("symbol", th.StringType, required=True),
        th.Property("publishDate", th.DateTimeType, required=True),
        th.Property("eventId", th.StringType),
        th.Property("link", th.StringType),
        th.Property("source", th.StringType),
        th.Property("sourceTier", th.StringType),
        th.Property("sourceType", th.StringType),
        th.Property("title", th.StringType),
        th.Property("summary", th.StringType),
        th.Property("createdAt", th.DateTimeType),
        th.Property("firstSeenAt", th.DateTimeType),
        th.Property("availableAt", th.DateTimeType),
        th.Property("revisedDate", th.DateTimeType),
        th.Property("isUpdate", th.BooleanType),
        th.Property("language", th.StringType),
        th.Property("categories", th.ArrayType(th.StringType)),
        th.Property("countries", th.ArrayType(th.StringType)),
        th.Property("sentiment", th.StringType),
        th.Property("sentimentScore", th.NumberType),
        th.Property("confidence", th.NumberType),
        th.Property("images", th.ArrayType(th.StringType)),
        th.Property("clusterId", th.StringType),
        th.Property("filingItems", th.ArrayType(th.StringType)),
        th.Property("filingEvent", th.StringType),
        th.Property("events", th.ArrayType(th.ObjectType())),
        th.Property("companies", th.ArrayType(th.ObjectType())),
    ).to_dict()

    @override
    @property
    def is_sorted(self) -> bool:
        """The requests ask for oldest first, so a cut run resumes from its bookmark."""
        return True

    @override
    @property
    def partitions(self) -> list[dict[str, Any]]:
        """One partition per symbol, so each keeps its own bookmark."""
        return [{"symbol": symbol} for symbol in self.config.get("symbols") or []]

    @override
    def get_new_paginator(self) -> UniqueCursorPaginator:
        return UniqueCursorPaginator(self.logger)

    @override
    def get_records(self, context: Context | None) -> Iterable[dict[str, Any]]:
        # Without partitions the SDK still calls once with no context.
        if not context:
            self.logger.warning("No symbols set; the articles stream reads nothing.")
            return
        yield from super().get_records(context)

    @override
    def prepare_request_payload(
        self, context: Context | None, next_page_token: Any | None
    ) -> dict[str, Any]:
        # The cursor is only valid under the same orderBy and order, so both are always sent.
        body: dict[str, Any] = {
            # get_records returns early without a context, so there is one here.
            "query": f"ticker:{cast('Context', context)['symbol']}",
            "pageSize": PAGE_SIZE,
            "orderBy": "publishDate",
            "order": "ASC",
        }
        # The bookmark or start_date, whichever is later; `from` is inclusive, so the article at
        # the bookmark comes again and the primary key folds it. A start the tap moved (cap, plan
        # history, first day of data) instead; the bookmark still moves only with the articles read.
        start = self.adjusted_start or self.get_starting_replication_key_value(context)
        if start:
            body["from"] = start
        if next_page_token:
            body["cursor"] = next_page_token
        return body

    @override
    def post_process(self, row: Record, context: Context | None = None) -> Record | None:
        row["symbol"] = cast("Context", context)["symbol"]
        return row
