"""REST client handling, including SentiStreamStream base class."""

from __future__ import annotations

import json
import math
import re
import sys
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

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
# The longest wait the tap accepts from the API; a longer one would stall a scheduled job.
MAX_RETRY_WAIT = 120
# The API's longest period: 365 UTC days including today; a longer one is 422 invalid_period.
MAX_PERIOD_DAYS = 365


class PlanRefusedError(FatalAPIError):
    """A 403 for the account's plan, with the API's code and details."""

    def __init__(self, code: str, message: str, details: dict[str, Any]) -> None:
        """Keep the API's error code and details next to the readable message."""
        super().__init__(message)
        self.code = code
        self.details = details


def _api_error(response: requests.Response) -> dict[str, Any]:
    """The `error` object of the API's body, or {} for any other body, such as a proxy's page."""
    try:
        error = response.json()["error"]
    except (ValueError, KeyError, TypeError):
        return {}
    return error if isinstance(error, dict) else {}


def _day_start(days_ago: int) -> str:
    """00:00 UTC of the day `days_ago` days before today, in the form of the API's `from`."""
    day = datetime.now(timezone.utc).date() - timedelta(days=days_ago)
    return f"{day.isoformat()}T00:00:00.000Z"


def _instant(value: str) -> datetime:
    """An ISO 8601 date or time as an aware datetime.

    Python 3.10's fromisoformat reads no trailing Z and only 3 or 6 fraction digits; the API
    accepts 1 to 3, so the fraction is padded to 6.
    """
    text = re.sub(r"\.(\d{1,6})", lambda m: "." + m.group(1).ljust(6, "0"), value)
    parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _seconds(value: str) -> float | None:
    """A header's finite, non-negative number of seconds, or None."""
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _retry_after(response: requests.Response | None) -> float | None:
    """Seconds a 429 or 503 asks to wait, or None for any other response."""
    if response is None:
        return None
    if response.status_code == HTTPStatus.TOO_MANY_REQUESTS:
        # The API sends Retry-After on every 429; the burst reset covers a proxy that drops it.
        headers: tuple[str, ...] = ("Retry-After", "X-RateLimit-Reset-Burst")
    elif response.status_code == HTTPStatus.SERVICE_UNAVAILABLE:
        headers = ("Retry-After",)
    else:
        return None
    for header in headers:
        seconds = _seconds(response.headers.get(header, ""))
        if seconds is not None:
            return seconds
    return None


class SentiStreamStream(RESTStream):
    """Base stream for the SentiStream API."""

    # requests drops only Authorization on a redirect to another host, not X-API-Key.
    allow_redirects = False

    # Set by a forbidden_plan refusal, which applies to every partition of the stream.
    _plan_refused = False

    # While a partition retries after plan_history_limit: the oldest start the plan reads, for
    # streams that send `from`.
    history_start: str | None = None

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

    def _redact(self, text: str) -> str:
        """Remove the key from text built from a response, should the API ever echo it."""
        key = self.config.get("api_key")
        # Any case: a URL host comes back lowercased.
        return re.sub(re.escape(key), "[redacted]", text, flags=re.IGNORECASE) if key else text

    @override
    def validate_response(self, response: requests.Response) -> None:
        """Map the API's errors to fatal, retriable or plan errors that never echo the key."""
        status = response.status_code
        if status == HTTPStatus.UNAUTHORIZED:
            msg = "Invalid API key"
            raise FatalAPIError(msg)
        if HTTPStatus.MULTIPLE_CHOICES <= status < HTTPStatus.BAD_REQUEST:
            host = urlsplit(response.headers.get("Location", "")).hostname or "no host"
            msg = (
                f"{self.name}: the API answered {status} with a redirect to {host}; the tap does "
                "not follow redirects, so the key is not sent elsewhere. Check base_url."
            )
            raise FatalAPIError(self._redact(msg))
        error = _api_error(response)
        code = error.get("code")
        details = error.get("details")
        details = details if isinstance(details, dict) else {}
        if status == HTTPStatus.TOO_MANY_REQUESTS and (
            code == "quota_exceeded" or response.headers.get("X-RateLimit-Remaining-Monthly") == "0"
        ):
            # Retry-After on this 429 is the burst window's, so retrying would meet the same month.
            reset = response.headers.get("X-RateLimit-Reset-Monthly") or details.get(
                "resetAt", "an unknown time"
            )
            msg = (
                f"{self.name}: the monthly request quota of this API key is used up; it resets "
                f"at {reset}. Stopped without sending more requests."
            )
            raise FatalAPIError(self._redact(msg))
        if status == HTTPStatus.FORBIDDEN and code in PLAN_REFUSALS:
            raise PlanRefusedError(code, self.response_error_message(response), details)
        wait = _retry_after(response)
        if wait is not None and wait > MAX_RETRY_WAIT:
            msg = (
                f"{self.name}: the API answered {status} and asked to wait {wait:g} seconds; the "
                f"tap waits at most {MAX_RETRY_WAIT}. Run it again later."
            )
            raise FatalAPIError(msg)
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
        return self._redact(f"{msg} ({', '.join(extras)})" if extras else msg)

    @override
    def backoff_wait_generator(self) -> Generator[float, Any, None]:
        """Wait as long as a 429 or 503 asks; other failures keep the SDK's exponential backoff."""
        expo = super().backoff_wait_generator()
        # Both generators first answer backoff's priming send.
        exception = yield next(expo)
        while True:
            wait = _retry_after(getattr(exception, "response", None))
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
        """Cap an old start; skip the stream on forbidden_plan; retry on plan_history_limit."""
        if self._plan_refused:
            return
        requested = self.get_starting_replication_key_value(context)
        capped = self._year_capped_start(requested)
        self.history_start = capped
        emitted = 0
        clamped = False
        try:
            for record in super().get_records(context):
                emitted += 1
                yield record
        except PlanRefusedError as error:
            if error.code == "forbidden_plan":
                self.logger.warning(
                    "%s. The %s stream is skipped for this run; the other streams go on.",
                    error,
                    self.name,
                )
                self._plan_refused = True
                return
            if emitted:
                # A restart from a later start would emit records older than these.
                msg = (
                    f"{error}. It came after {emitted} record(s) of {context} were written, so "
                    "the run stops instead of restarting from a later start."
                )
                raise FatalAPIError(msg) from error
            # A start beyond the plan asks twice on every run (the 403, then the clamp); the
            # clamp's warning also names the cap, so each partition warns once per run.
            clamped = True
            yield from self._records_from_oldest_day(context, error, requested)
        finally:
            self.history_start = None
            if capped and not clamped:
                self._warn_start_moved(
                    context, requested, capped, f"the API serves at most {MAX_PERIOD_DAYS} days"
                )

    def _warn_start_moved(
        self, context: Context | None, requested: str | None, start: str, reason: str
    ) -> None:
        self.logger.warning(
            "%s %s: %s, so the start moves from %s to %s; records before it are not synced.",
            self.name,
            context,
            reason,
            requested,
            start,
        )

    @staticmethod
    def _year_capped_start(start: str | None) -> str | None:
        """The capped `from` when `start` is older than it, else None."""
        # The API counts the period again on every page, so a run that crosses 00:00 UTC would
        # reach 366 days at the exact bound (today - 364); the cap keeps a buffer day.
        # shortcut: loses one day of history at the edge, tighten if the API ever exposes its clock
        cap = _day_start(MAX_PERIOD_DAYS - 2)
        if not start or _instant(start) >= _instant(cap):
            return None
        return cap

    def _records_from_oldest_day(
        self, context: Context | None, error: PlanRefusedError, requested: str | None
    ) -> Iterable[dict[str, Any]]:
        """Retry once from the oldest day the plan reads; fail if that is unknown or refused."""
        days = error.details.get("maxLookbackDays")
        if type(days) is not int or days < 1:
            msg = (
                f"{error}. The API named no maxLookbackDays to start from; set start_date within "
                "the plan's history."
            )
            raise FatalAPIError(msg) from error
        # A day newer than the API's bound (today - (days - 1)), so a retry past 00:00 UTC passes;
        # for a 1-day plan that would be tomorrow, so it gets the exact bound (today) instead.
        # shortcut: loses one day of history at the edge, tighten if the API ever exposes its clock
        self.history_start = _day_start(days - 2 if days > 1 else 0)
        self._warn_start_moved(
            context,
            requested,
            self.history_start,
            f"the plan reads {days} days (the API at most {MAX_PERIOD_DAYS})",
        )
        try:
            yield from super().get_records(context)
        except PlanRefusedError as again:
            msg = f"{again}. Refused again from {self.history_start}, the plan's oldest day."
            raise FatalAPIError(msg) from again
        finally:
            self.history_start = None
