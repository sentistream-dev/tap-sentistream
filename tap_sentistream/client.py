"""REST client handling, including SentiStreamStream base class."""

from __future__ import annotations

import json
import sys
from http import HTTPStatus
from typing import TYPE_CHECKING, Any

from singer_sdk.authenticators import APIKeyAuthenticator
from singer_sdk.exceptions import FatalAPIError, RetriableAPIError
from singer_sdk.streams import RESTStream

if sys.version_info >= (3, 12):
    from typing import override
else:
    from typing_extensions import override

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable

    import requests
    from singer_sdk.helpers.types import Context, RequestFunc

DEFAULT_URL_BASE = "https://api.sentistream.dev/v1"
# 403 codes that refuse a feature or a period of the account's plan, not the key.
PLAN_REFUSALS = ("forbidden_plan", "plan_history_limit")


class PlanRefusedError(FatalAPIError):
    """A 403 for the account's plan: the stream, or its partition, ends empty instead of the run."""

    def __init__(self, code: str, message: str) -> None:
        """Keep the API's error code next to the readable message."""
        super().__init__(message)
        self.code = code


def _api_error(response: requests.Response) -> dict[str, Any]:
    """The `error` object of the API's body, or {} for any other body, such as a proxy's page."""
    try:
        error = response.json()["error"]
    except (ValueError, KeyError, TypeError):
        return {}
    return error if isinstance(error, dict) else {}


def _retry_after(exception: BaseException) -> float | None:
    """Seconds a 429 asks to wait, or None for any other failure."""
    response = getattr(exception, "response", None)
    if response is None or response.status_code != HTTPStatus.TOO_MANY_REQUESTS:
        return None
    # The API sends Retry-After on every 429; the burst reset covers a proxy that drops it.
    for header in ("Retry-After", "X-RateLimit-Reset-Burst"):
        value = response.headers.get(header, "")
        if value.isdigit():
            return float(value)
    return None


class SentiStreamStream(RESTStream):
    """Base stream for the SentiStream API."""

    # Shown when the API rejects a stream for the account's plan.
    plan_note: str = ""

    # Set by a forbidden_plan refusal, which applies to every partition of the stream.
    _plan_refused = False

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
        """Map the API's errors to fatal, retriable or plan errors that never echo the key."""
        if response.status_code == HTTPStatus.UNAUTHORIZED:
            msg = "Invalid API key"
            raise FatalAPIError(msg)
        error = _api_error(response)
        code = error.get("code")
        if response.status_code == HTTPStatus.TOO_MANY_REQUESTS and (
            code == "quota_exceeded" or response.headers.get("X-RateLimit-Remaining-Monthly") == "0"
        ):
            # Retry-After on this 429 is the burst window's, so retrying would meet the same month.
            reset = response.headers.get("X-RateLimit-Reset-Monthly") or (
                error.get("details") or {}
            ).get("resetAt", "an unknown time")
            msg = (
                f"{self.name}: the monthly request quota of this API key is used up; it resets "
                f"at {reset}. Stopped without sending more requests."
            )
            raise FatalAPIError(msg)
        if response.status_code == HTTPStatus.FORBIDDEN and code in PLAN_REFUSALS:
            raise PlanRefusedError(code, self.response_error_message(response))
        super().validate_response(response)

    @override
    def response_error_message(self, response: requests.Response) -> str:
        """One line from the API's code and message, instead of the raw body and header names."""
        error = _api_error(response)
        msg = f"{self.name}: {response.status_code} {error.get('code') or response.reason}"
        if error.get("message"):
            msg += f": {error['message']}"
        extras = []
        if error.get("details"):
            extras.append(f"details: {json.dumps(error['details'])}")
        if error.get("requestId"):
            extras.append(f"request {error['requestId']}")
        return f"{msg} ({', '.join(extras)})" if extras else msg

    @override
    def backoff_wait_generator(self) -> Generator[float, Any, None]:
        """Wait as long as a 429 asks; other failures keep the SDK's exponential backoff."""
        expo = super().backoff_wait_generator()
        # Both generators first answer backoff's priming send.
        exception = yield next(expo)
        while True:
            wait = _retry_after(exception)
            exception = yield next(expo) if wait is None else wait

    @override
    def request_decorator(self, func: RequestFunc) -> RequestFunc:
        """Turn a 429 that outlasts every try into a clear fatal error."""
        decorated = super().request_decorator(func)

        def request(*args: Any, **kwargs: Any) -> requests.Response:
            try:
                return decorated(*args, **kwargs)
            except RetriableAPIError as error:
                if (
                    error.response is None
                    or error.response.status_code != HTTPStatus.TOO_MANY_REQUESTS
                ):
                    raise
                msg = (
                    f"{self.name}: still rate limited (429) after {self.backoff_max_tries()} "
                    "tries; run the tap again later or on a plan with a higher burst limit."
                )
                raise FatalAPIError(msg) from error

        return request

    @override
    def get_records(self, context: Context | None) -> Iterable[dict[str, Any]]:
        """End the stream, or the partition, empty when the plan refuses it."""
        if self._plan_refused:
            return
        try:
            yield from super().get_records(context)
        except PlanRefusedError as error:
            where = f" for {context}" if context else ""
            self.logger.warning("%s. Skipped%s; the run goes on.", error, where)
            # plan_history_limit depends on the partition's own start; forbidden_plan does not.
            self._plan_refused = error.code == "forbidden_plan"
