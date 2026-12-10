"""REST client handling, including SentiStreamStream base class."""

from __future__ import annotations

import json
import math
import re
import sys
from datetime import date, datetime, timedelta, timezone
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
# The 422 code for a start before the API's first day of data; details.availableSince names it.
DATA_NOT_AVAILABLE = "data_not_available"
# The refusals of a start that the tap moves once per partition and run.
CLAMPED_REFUSALS = (DATA_NOT_AVAILABLE, "plan_history_limit")
# The longest wait the tap accepts from the API; a longer one would stall a scheduled job.
MAX_RETRY_WAIT = 120
# The API's longest period: 365 UTC days including today; a longer one is 422 invalid_period.
MAX_PERIOD_DAYS = 365


class RefusedError(FatalAPIError):
    """A 403 for the account's plan or a 422 data_not_available, with the API's code and details."""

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


def _calendar_day(value: object) -> str | None:
    """`value` if it is a real YYYY-MM-DD day in ASCII digits, else None."""
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        return None
    try:
        date.fromisoformat(value)
    except ValueError:
        return None
    return value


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

    # While a partition reads from a start the tap moved (cap, plan history, first day of data):
    # that start, for streams that send `from`. Never a bookmark; those come from the records.
    adjusted_start: str | None = None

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
        if (status == HTTPStatus.FORBIDDEN and code in PLAN_REFUSALS) or (
            status == HTTPStatus.UNPROCESSABLE_ENTITY and code == DATA_NOT_AVAILABLE
        ):
            raise RefusedError(code, self.response_error_message(response), details)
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
        """Cap an old start, skip the stream on forbidden_plan, and move a refused start.

        A partition asks at most three times: once, then once more for each of the two clamps
        (data_not_available, plan_history_limit), in the order the API refuses them. The API checks
        the first day of data before the plan's history. One warning names every move.
        """
        if self._plan_refused:
            return
        requested = self.get_starting_replication_key_value(context)
        self.adjusted_start = self._year_capped_start(requested)
        reasons = [f"the API serves at most {MAX_PERIOD_DAYS} days"] if self.adjusted_start else []
        clamped: list[str] = []
        emitted = 0
        try:
            # Each pass returns, raises, or clamps for a code not clamped before; so it ends.
            for _ in range(len(CLAMPED_REFUSALS) + 1):
                try:
                    for record in super().get_records(context):
                        emitted += 1
                        yield record
                except RefusedError as error:  # noqa: PERF203 - at most three passes, each a request.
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
                            f"{error}. It came after {emitted} record(s) of {context} were "
                            "written, so the run stops instead of restarting from a later start."
                        )
                        raise FatalAPIError(msg) from error
                    sent = self.adjusted_start or requested
                    self.adjusted_start, reason = self._clamped_start(error, sent, clamped)
                    reasons.append(reason)
                    clamped.append(error.code)
                else:
                    return
        finally:
            if reasons:
                # Only a move to the first day of data leaves no records behind the new start.
                lost = "do not exist" if clamped[-1:] == [DATA_NOT_AVAILABLE] else "are not synced"
                self.logger.warning(
                    "%s %s: %s, so the start moves from %s to %s; records before it %s.",
                    self.name,
                    context,
                    " and ".join(reasons),
                    requested,
                    self.adjusted_start,
                    lost,
                )
            self.adjusted_start = None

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

    @staticmethod
    def _clamped_start(
        error: RefusedError, sent: str | None, clamped: list[str]
    ) -> tuple[str, str]:
        """The start to ask from after `error`, and why; fatal when there is none to try."""
        if error.code in clamped:
            what = (
                "the first day of data"
                if error.code == DATA_NOT_AVAILABLE
                else "the plan's oldest day"
            )
            msg = f"{error}. Refused again from {sent}, {what}."
            raise FatalAPIError(msg) from error
        if error.code == DATA_NOT_AVAILABLE:
            if not sent:
                # No `from` was sent, so the tap's start was not the cause.
                raise error
            since = _calendar_day(error.details.get("availableSince"))
            if since is None:
                msg = (
                    f"{error}. The API named no availableSince day (YYYY-MM-DD) to start from; "
                    "set start_date on or after the first day of data."
                )
                raise FatalAPIError(msg) from error
            start = f"{since}T00:00:00.000Z"
            if _instant(start) <= _instant(sent):
                # The start is already on or after the first day of data; a retry would not help.
                raise error
            return start, f"data starts on {since}"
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
        return _day_start(days - 2 if days > 1 else 0), f"the plan reads {days} days"
