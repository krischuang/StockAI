"""Logging formatter that always renders timestamps in Australia/Sydney time."""
from __future__ import annotations

import logging
from datetime import datetime

from .timeutils import SYDNEY_TZ


class SydneyFormatter(logging.Formatter):
    """logging.Formatter whose %(asctime)s is Sydney local time with UTC offset."""

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        dt = datetime.fromtimestamp(record.created, tz=SYDNEY_TZ)
        if datefmt:
            return dt.strftime(datefmt)
        return dt.isoformat(timespec="seconds")


def configure_sydney_logging(level: int = logging.INFO, fmt: str | None = None) -> None:
    """Install a root StreamHandler using SydneyFormatter, replacing any existing handlers."""
    handler = logging.StreamHandler()
    handler.setFormatter(
        SydneyFormatter(fmt or "%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers = [handler]
