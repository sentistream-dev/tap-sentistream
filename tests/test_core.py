"""Tests for the tap configuration and the shared REST client."""

from __future__ import annotations

import pytest
import responses
from singer_sdk import typing as th
from singer_sdk.exceptions import FatalAPIError

from tap_sentistream.client import SentiStreamStream
from tap_sentistream.tap import TapSentiStream

API_KEY = "LSP-TEST"
HEALTH_URL = "https://api.sentistream.dev/v1/health"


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
