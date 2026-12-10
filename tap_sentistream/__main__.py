"""SentiStream entry point."""

from __future__ import annotations

from tap_sentistream.tap import TapSentiStream

TapSentiStream.cli()
