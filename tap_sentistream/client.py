"""REST client handling, including SentiStreamStream base class."""

from __future__ import annotations

import sys
from http import HTTPStatus
from typing import TYPE_CHECKING

from singer_sdk.authenticators import APIKeyAuthenticator
from singer_sdk.exceptions import FatalAPIError
from singer_sdk.streams import RESTStream

if sys.version_info >= (3, 12):
    from typing import override
else:
    from typing_extensions import override

if TYPE_CHECKING:
    import requests

DEFAULT_URL_BASE = "https://api.sentistream.dev/v1"


class SentiStreamStream(RESTStream):
    """Base stream for the SentiStream API."""

    # Shown when the API rejects a stream for the account's plan.
    plan_note: str = ""

    @override
    @property
    def url_base(self) -> str:
        """The API URL root, overridable via the `base_url` setting."""
        return self.config.get("base_url", DEFAULT_URL_BASE).rstrip("/")

    @override
    @property
    def authenticator(self) -> APIKeyAuthenticator:
        """Send the key in the X-API-Key header; the API never accepts it in a URL."""
        return APIKeyAuthenticator(
            key="X-API-Key",
            value=self.config["api_key"],
            location="header",
        )

    @override
    def validate_response(self, response: requests.Response) -> None:
        """Map 401 to a fatal error that does not echo the key."""
        if response.status_code == HTTPStatus.UNAUTHORIZED:
            msg = "Invalid API key"
            raise FatalAPIError(msg)
        super().validate_response(response)
