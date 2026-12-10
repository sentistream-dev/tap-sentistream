"""SentiStream tap class."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from singer_sdk import Tap
from singer_sdk import typing as th  # JSON schema typing helpers
from singer_sdk.exceptions import ConfigValidationError

from tap_sentistream.client import DEFAULT_URL_BASE
from tap_sentistream.streams import ArticlesStream, MarketSentimentStream, TrendingTickersStream

if sys.version_info >= (3, 12):
    from typing import override
else:
    from typing_extensions import override

if TYPE_CHECKING:
    from tap_sentistream.client import SentiStreamStream

# StockTwits is deliberately absent: it was removed from the public schema.
PLATFORMS = ["reddit", "x", "bluesky", "news", "polymarket", "youtube", "all"]


class TapSentiStream(Tap):
    """Singer tap for SentiStream."""

    name = "tap-sentistream"

    config_jsonschema = th.PropertiesList(
        th.Property(
            "api_key",
            th.StringType(nullable=False),
            required=True,
            secret=True,
            title="API Key",
            description="SentiStream API key, sent in the X-API-Key header",
        ),
        th.Property(
            "base_url",
            th.StringType(nullable=False),
            default=DEFAULT_URL_BASE,
            title="Base URL",
            description="API root URL",
        ),
        th.Property(
            "platform",
            th.StringType(nullable=False),
            allowed_values=PLATFORMS,
            default="all",
            description="Source platform to read",
        ),
        th.Property(
            "window",
            th.StringType(nullable=False),
            allowed_values=["1h", "4h", "24h"],
            default="24h",
            description="Aggregation window",
        ),
        th.Property(
            "asset_type",
            th.StringType(nullable=False),
            default="stock,etf",
            title="Asset Type",
            description="Comma-separated asset types, as the API's assetType parameter",
        ),
        th.Property(
            "symbols",
            th.ArrayType(th.StringType(nullable=False)),
            description="Optional list of ticker symbols to limit the sync to",
        ),
        th.Property(
            "start_date",
            th.DateTimeType(nullable=False),
            description="Earliest record date to sync",
        ),
    ).to_dict()

    def __init__(self, **kwargs: Any) -> None:
        """Refuse a base_url that would send the key in clear text, before any request."""
        super().__init__(**kwargs)
        base_url = self.config.get("base_url", DEFAULT_URL_BASE)
        parts = urlsplit(base_url)
        local = parts.scheme == "http" and parts.hostname in {"localhost", "127.0.0.1", "::1"}
        if not (parts.scheme == "https" and parts.hostname) and not local:
            msg = (
                "base_url must start with https:// (http:// only for localhost, 127.0.0.1 or [::1])"
            )
            raise ConfigValidationError(msg, errors=[f"{msg}, got {base_url}"])

    @override
    def discover_streams(self) -> list[SentiStreamStream]:
        """Return a list of discovered streams."""
        return [TrendingTickersStream(self), MarketSentimentStream(self), ArticlesStream(self)]


if __name__ == "__main__":
    TapSentiStream.cli()
