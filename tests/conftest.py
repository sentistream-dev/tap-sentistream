"""Shared test options: `--clock` freezes the tap's clock, to prove the tests do not age."""

from __future__ import annotations

from datetime import datetime, timezone, tzinfo

import pytest

from tap_sentistream import client


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add `--clock`, e.g. `--clock 2028-06-01T00:00:00Z`."""
    parser.addoption("--clock", help="Freeze the tap's clock at this UTC instant.")


@pytest.fixture(autouse=True)
def _frozen_clock(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without `--clock` the tap reads the real time."""
    value = request.config.getoption("--clock")
    if not value:
        return
    at = datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)

    class Frozen(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> Frozen:  # noqa: ARG003 - always UTC.
            return cls.combine(at.date(), at.timetz())

    monkeypatch.setattr(client, "datetime", Frozen)
