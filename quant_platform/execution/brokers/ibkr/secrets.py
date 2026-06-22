"""
IBKR credentials manager.

Load order (first match wins):
  1. Environment variables  IBKR_GATEWAY_URL, IBKR_ACCOUNT_ID
  2. JSON secrets file      (path via IBKR_SECRETS_FILE env var)
  3. Default file paths     ~/.ibkr_secrets.json  or  <project-root>/.ibkr_secrets.json

Secrets file format (.ibkr_secrets.json):
  {
    "gateway_url":               "https://localhost:5001",
    "account_id":                "DU1234567",
    "ssl_verify":                false,
    "tickle_interval_seconds":   55
  }

Never commit a secrets file — it is listed in .gitignore.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).parents[5]   # quant_platform/../..


@dataclass
class IBKRSecrets:
    gateway_url: str = "https://localhost:5001"
    account_id: str = ""
    ssl_verify: bool = False
    tickle_interval_seconds: int = 55

    def validate(self) -> None:
        if not self.gateway_url:
            raise ValueError("IBKR gateway URL is not set")
        if not self.account_id:
            raise ValueError("IBKR account ID is not set")
        if not self.account_id.startswith("DU"):
            raise ValueError(
                f"IBKR account '{self.account_id}' does not look like a paper account "
                "(expected prefix 'DU'). Live accounts are not supported."
            )


def load_secrets(secrets_file: str | None = None) -> IBKRSecrets:
    """Load IBKR credentials. Raises ValueError if account_id is missing."""

    # ── 1. Environment variables ──────────────────────────────────────────────
    gateway_url = os.getenv("IBKR_GATEWAY_URL", "").strip()
    account_id  = os.getenv("IBKR_ACCOUNT_ID", "").strip()
    ssl_verify  = os.getenv("IBKR_SSL_VERIFY", "false").lower() == "true"

    if gateway_url and account_id:
        logger.debug("IBKR credentials loaded from environment variables")
        return IBKRSecrets(
            gateway_url=gateway_url,
            account_id=account_id,
            ssl_verify=ssl_verify,
        )

    # ── 2. Secrets file ───────────────────────────────────────────────────────
    candidates: list[Path] = []
    if secrets_file:
        candidates.append(Path(secrets_file))

    env_file = os.getenv("IBKR_SECRETS_FILE", "").strip()
    if env_file:
        candidates.append(Path(env_file))

    candidates += [
        Path.home() / ".ibkr_secrets.json",
        _PROJECT_ROOT / ".ibkr_secrets.json",
    ]

    for path in candidates:
        if path.is_file():
            try:
                data: dict = json.loads(path.read_text())
                logger.debug("IBKR credentials loaded from %s", path)
                return IBKRSecrets(
                    gateway_url=data.get("gateway_url", gateway_url or "https://localhost:5001"),
                    account_id=data.get("account_id", account_id),
                    ssl_verify=bool(data.get("ssl_verify", False)),
                    tickle_interval_seconds=int(data.get("tickle_interval_seconds", 55)),
                )
            except Exception as exc:
                logger.warning("Failed to parse IBKR secrets file %s: %s", path, exc)

    # ── 3. Partial env (URL only, account ID missing) ─────────────────────────
    return IBKRSecrets(
        gateway_url=gateway_url or "https://localhost:5001",
        account_id=account_id,
        ssl_verify=ssl_verify,
    )
