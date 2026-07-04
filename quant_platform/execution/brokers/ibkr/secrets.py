"""
IBKR connection configuration manager.

Two transports are supported (selected by IBKR_API_MODE):
  cpapi   IBKR Client Portal Gateway — REST over HTTPS (default, legacy)
  tws     IB Gateway / TWS socket API on the paper port (4002), managed by
          IBC inside the ib-gateway Docker service (see deploy/docker-compose.yml)

Load order (first match wins):
  1. Environment variables (IBKR_API_MODE, IBKR_TWS_HOST, IBKR_TWS_PORT,
     IBKR_CLIENT_ID, IBKR_ACCOUNT_TYPE, IBKR_ACCOUNT_ID, IBKR_GATEWAY_URL, …)
  2. AWS Secrets Manager   (secret name via IBKR_AWS_SECRET_NAME env var;
     the secret's JSON keys mirror the IBKRSecrets fields below)
  3. JSON secrets file     (path via IBKR_SECRETS_FILE env var)
  4. Default file paths    ~/.ibkr_secrets.json  or  <project-root>/.ibkr_secrets.json

Secrets file / AWS secret JSON format:
  {
    "api_mode":                  "tws",
    "tws_host":                  "127.0.0.1",
    "tws_port":                  4002,
    "client_id":                 11,
    "account_type":              "paper",
    "account_id":                "DU1234567",
    "gateway_url":               "https://localhost:5001",
    "ssl_verify":                false,
    "tickle_interval_seconds":   55
  }

IBKR *login* credentials (TWS_USERID / TWS_PASSWORD) are NEVER read by this
backend — they are consumed only by the ib-gateway container's IBC process.
Never commit a secrets file or deploy/.env — both are listed in .gitignore.

Order-submission master switch: no IBKR order can be placed unless the
environment variable IBKR_PAPER_TRADING_ENABLED=true (see
ibkr_paper_trading_enabled()). This is independent of the DB kill switch —
both must permit trading.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).parents[5]   # quant_platform/../..

VALID_API_MODES = ("cpapi", "tws")

# IB Gateway paper port. 4001 is the LIVE port — never a default here.
DEFAULT_TWS_PAPER_PORT = 4002


def ibkr_paper_trading_enabled() -> bool:
    """
    Master order-submission switch, read from the environment on every call.

    False (the default when unset) means: connection, health checks, account
    sync, and reconciliation all still run, but no order may reach IBKR.
    """
    return os.getenv("IBKR_PAPER_TRADING_ENABLED", "").strip().lower() == "true"


@dataclass
class IBKRSecrets:
    # ── Transport selection ────────────────────────────────────────────────
    api_mode: str = "cpapi"                     # "cpapi" | "tws"

    # ── Client Portal Gateway (api_mode="cpapi") ───────────────────────────
    gateway_url: str = "https://localhost:5001"
    ssl_verify: bool = False
    tickle_interval_seconds: int = 55

    # ── IB Gateway / TWS socket API (api_mode="tws") ───────────────────────
    tws_host: str = "127.0.0.1"
    tws_port: int = DEFAULT_TWS_PAPER_PORT
    client_id: int = 11                         # must be unique per connected process

    # ── Common ─────────────────────────────────────────────────────────────
    account_id: str = ""
    account_type: str = "paper"                 # only "paper" is accepted

    def validate(self) -> None:
        if self.api_mode not in VALID_API_MODES:
            raise ValueError(
                f"IBKR api_mode {self.api_mode!r} invalid — must be one of {VALID_API_MODES}"
            )
        if self.account_type != "paper":
            raise ValueError(
                f"IBKR account_type {self.account_type!r} is not supported — only 'paper'. "
                "Live trading is disabled at this stage."
            )
        if not self.account_id:
            raise ValueError("IBKR account ID is not set")
        if not self.account_id.startswith("DU"):
            raise ValueError(
                f"IBKR account '{self.account_id}' does not look like a paper account "
                "(expected prefix 'DU'). Live accounts are not supported."
            )
        if self.api_mode == "cpapi":
            if not self.gateway_url:
                raise ValueError("IBKR gateway URL is not set")
        else:
            if not self.tws_host:
                raise ValueError("IBKR TWS host is not set")
            if not (0 < int(self.tws_port) < 65536):
                raise ValueError(f"IBKR TWS port {self.tws_port!r} is invalid")
            if int(self.client_id) < 0:
                raise ValueError(f"IBKR client id {self.client_id!r} is invalid")


def _from_mapping(data: dict, base: IBKRSecrets) -> IBKRSecrets:
    """Build IBKRSecrets from a dict (secrets file / AWS secret), keeping
    `base` values for any missing key."""
    return IBKRSecrets(
        api_mode=str(data.get("api_mode", base.api_mode)).strip().lower(),
        gateway_url=data.get("gateway_url", base.gateway_url),
        ssl_verify=bool(data.get("ssl_verify", base.ssl_verify)),
        tickle_interval_seconds=int(data.get("tickle_interval_seconds", base.tickle_interval_seconds)),
        tws_host=data.get("tws_host", base.tws_host),
        tws_port=int(data.get("tws_port", base.tws_port)),
        client_id=int(data.get("client_id", base.client_id)),
        account_id=data.get("account_id", base.account_id),
        account_type=str(data.get("account_type", base.account_type)).strip().lower(),
    )


def _from_env() -> tuple[IBKRSecrets, bool]:
    """Read every IBKR_* env var. Second element: True when env alone is a
    complete configuration (an account id plus a transport endpoint)."""
    api_mode    = os.getenv("IBKR_API_MODE", "").strip().lower()
    gateway_url = os.getenv("IBKR_GATEWAY_URL", "").strip()
    account_id  = os.getenv("IBKR_ACCOUNT_ID", "").strip()
    ssl_verify  = os.getenv("IBKR_SSL_VERIFY", "false").lower() == "true"
    tws_host    = os.getenv("IBKR_TWS_HOST", "").strip()
    tws_port    = os.getenv("IBKR_TWS_PORT", "").strip()
    client_id   = os.getenv("IBKR_CLIENT_ID", "").strip()
    account_type = os.getenv("IBKR_ACCOUNT_TYPE", "").strip().lower()

    # Infer the transport when IBKR_API_MODE is not set explicitly:
    # a TWS host/port implies "tws"; otherwise the legacy default "cpapi".
    if not api_mode:
        api_mode = "tws" if (tws_host or tws_port) else "cpapi"

    secrets = IBKRSecrets(
        api_mode=api_mode,
        gateway_url=gateway_url or "https://localhost:5001",
        ssl_verify=ssl_verify,
        tws_host=tws_host or "127.0.0.1",
        tws_port=int(tws_port) if tws_port.isdigit() else DEFAULT_TWS_PAPER_PORT,
        client_id=int(client_id) if client_id.isdigit() else 11,
        account_id=account_id,
        account_type=account_type or "paper",
    )
    endpoint_set = bool(gateway_url) if api_mode == "cpapi" else bool(tws_host or tws_port)
    return secrets, bool(account_id and endpoint_set)


def _from_aws_secrets_manager(env_base: IBKRSecrets) -> IBKRSecrets | None:
    """Fetch IBKR config from AWS Secrets Manager when IBKR_AWS_SECRET_NAME is
    set. Returns None (fall through) when unset or on any failure — the
    platform must keep running analysis-only if AWS is unreachable."""
    secret_name = os.getenv("IBKR_AWS_SECRET_NAME", "").strip()
    if not secret_name:
        return None
    try:
        import boto3  # lazy — boto3 is optional and preinstalled on most EC2 AMIs
    except ImportError:
        logger.warning(
            "IBKR_AWS_SECRET_NAME is set but boto3 is not installed — "
            "falling back to env/file configuration"
        )
        return None
    try:
        region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or None
        client = boto3.client("secretsmanager", **({"region_name": region} if region else {}))
        payload = client.get_secret_value(SecretId=secret_name)
        data = json.loads(payload.get("SecretString") or "{}")
        logger.info("IBKR configuration loaded from AWS Secrets Manager (%s)", secret_name)
        return _from_mapping(data, env_base)
    except Exception as exc:
        logger.warning("AWS Secrets Manager fetch failed for %s: %s", secret_name, exc)
        return None


def load_secrets(secrets_file: str | None = None) -> IBKRSecrets:
    """Load IBKR connection config. Call .validate() before use."""

    env_secrets, env_complete = _from_env()

    # ── 1. Environment variables (complete configuration) ─────────────────
    if env_complete:
        logger.debug("IBKR configuration loaded from environment variables")
        return env_secrets

    # ── 2. AWS Secrets Manager ─────────────────────────────────────────────
    aws_secrets = _from_aws_secrets_manager(env_secrets)
    if aws_secrets is not None:
        return aws_secrets

    # ── 3. Secrets file ────────────────────────────────────────────────────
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
                logger.debug("IBKR configuration loaded from %s", path)
                return _from_mapping(data, env_secrets)
            except Exception as exc:
                logger.warning("Failed to parse IBKR secrets file %s: %s", path, exc)

    # ── 4. Partial env (endpoint or account id missing) ────────────────────
    return env_secrets
