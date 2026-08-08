"""Shared pytest fixtures for the quant_platform test suite.

Only the setup that several test modules were already repeating verbatim lives
here. Modules with deliberately self-contained fixtures (test_production_readiness
pins its own env vars; test_paper_trading uses an autouse fixture that yields the
path) keep their local definitions and override these.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_platform.core import database


@pytest.fixture()
def db(tmp_path):
    """Point the database module at a throwaway SQLite file for one test."""
    database.init(str(tmp_path / "test.db"))
    yield database
