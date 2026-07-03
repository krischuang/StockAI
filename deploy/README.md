# EC2 Deployment — Docker Compose

This runs the full autonomous pipeline (discovery → paper → shadow → IBKR
paper → live-readiness evaluation) unattended, every trading day, on a single
EC2 instance. **Real-money trading is not implemented anywhere in this stack —
`IBKRLiveBrokerAdapter` unconditionally rejects every order.** Everything here
places only simulated-fill orders into an IBKR **paper** account.

## Prerequisites on the EC2 instance

- Docker + Docker Compose plugin (`docker compose version`)
- An IBKR **paper** account (account id starting `DU`) with Client Portal
  Gateway access
- 2FA/login credentials for the gateway (see "Gateway authentication" below —
  this is manual and cannot be fully automated)

## First-time setup

This deploys the **core platform only** — `api`, `dashboard`, and
`autonomous-scheduler`. IBKR paper trading is opt-in (see "IBKR Gateway"
below) and does not need to be configured to run the core platform.

```bash
git clone <this repo> && cd "Stock System"
cp deploy/.env.example deploy/.env
$EDITOR deploy/.env          # core platform needs no vars filled in by default
docker compose -f deploy/docker-compose.yml --env-file deploy/.env up -d --build
```

This starts only `api`, `dashboard`, and `autonomous-scheduler`. The
`ibkr-gateway` and `ibkr-paper-sync` services are tagged with the Compose
`ibkr` profile, so they are skipped entirely by the command above — a plain
`up` never touches the `IBKR_GATEWAY_IMAGE` placeholder.

## Required environment variables (checklist)

| Variable | Required | Notes |
|---|---|---|
| `IBKR_GATEWAY_URL` | only with `--profile ibkr` | e.g. `https://ibkr-gateway:5001` |
| `IBKR_ACCOUNT_ID` | only with `--profile ibkr` | **must start with `DU`** — validated at 3 independent layers; the relevant request/pipeline step refuses to run otherwise |
| `IBKR_GATEWAY_IMAGE` | only if bringing your own gateway image | see "IBKR Gateway" below |
| `IBKR_SYNC_INTERVAL_SECONDS` | no (default 120) | sync-only, safe at 60-300s |

Without IBKR configured, `/api/ibkr/*` routes return `503 IBKR not configured`
and the autonomous pipeline's IBKR-dependent steps soft-fail (skipped, logged)
instead of crashing — the core platform is unaffected.

## IBKR Gateway (optional — enable the "ibkr" Compose profile)

IBKR's Client Portal Gateway is a proprietary Java process distributed by
IBKR — it is **not built or fabricated by this repo**, and is not required to
run the core platform. When you're ready to enable IBKR paper trading, two
options:

1. **Run it on the EC2 host directly** (outside Docker), following IBKR's own
   `clientportal.gw` distribution instructions, and point
   `IBKR_GATEWAY_URL=https://<host-ip>:5001` at it. Leave the `ibkr-gateway`
   compose service disabled (don't pass `--profile ibkr`) in this case, but
   still enable the profile for `ibkr-paper-sync` if you want the sync loop —
   see below.
2. **Supply your own Docker image** wrapping IBKR's gateway distribution
   (several community images do this) via `IBKR_GATEWAY_IMAGE` in `.env`.

Either way, fill in `IBKR_GATEWAY_URL`/`IBKR_ACCOUNT_ID` in `deploy/.env` and
start the IBKR services with:

```bash
docker compose -f deploy/docker-compose.yml --env-file deploy/.env --profile ibkr up -d --build
```

or set `COMPOSE_PROFILES=ibkr` in `deploy/.env` so a plain `up` includes them
going forward.

## Gateway authentication (manual — cannot be fully automated)

IBKR's Client Portal Gateway requires an interactive browser login roughly
every 24 hours (longer with `/tickle` keep-alives, never indefinitely).
The platform:
- checks `/iserver/auth/status` before every order submission
  (`ibkr_paper_pipeline.generate_decisions`/`submit_decision`) — an
  unauthenticated gateway blocks all new decisions/orders, it does not error
  the whole pipeline;
- calls `/tickle` regularly (`IBKRPaperBrokerAdapter`'s background thread);
- surfaces `authenticated: false` clearly on the dashboard's **IBKR Paper**
  tab ("Manual login required") and via `GET /api/ibkr/status`.

When you see "Manual login required": open `https://<gateway-host>:5001` in a
browser, log in, and the next scheduled pipeline run / sync pass will pick up
the authenticated session automatically — no restart needed.

## Services, restart policy, healthchecks

All services use `restart: unless-stopped` except the one-shot `backup` job.

| Service | Healthcheck |
|---|---|
| `api` | `GET /api/autonomous-os/status` |
| `autonomous-scheduler` | same as `api` (identical image; scheduler-only via `ENABLE_SCHEDULER=1`, no port exposed) |
| `dashboard` | `GET /` returns < 500 |
| `ibkr-gateway` | depends on the image you supply — check `GET /api/ibkr/health` (proxied through `api`) for auth/reachability, since the gateway's own TLS is self-signed |
| `ibkr-paper-sync` | no HTTP healthcheck (background loop) — check its heartbeat: `GET /api/autonomous-os/status` doesn't cover it; query `paper_runner_heartbeats` for `runner_id='ibkr_paper_sync'`, or `docker compose logs ibkr-paper-sync` |

`api` and `autonomous-scheduler` are the same image on purpose (`ENABLE_SCHEDULER`
toggle in `quant_platform/api/main.py`'s lifespan) — this guarantees exactly
one scheduler loop polls the database, never two.

## Log paths

Each container writes to stdout/stderr (`docker compose logs -f <service>`),
plus a bind-mounted volume at `/var/log/quant-platform` inside `api` and
`autonomous-scheduler` for anything that logs to a file. On the host, inspect
via:
```bash
docker compose -f deploy/docker-compose.yml logs -f api autonomous-scheduler ibkr-paper-sync
```

## Database backup

The SQLite DB lives in the `quant-state` named volume
(`/app/quant_platform/state/platform.db` inside the containers). Two options:

```bash
# One-shot, ad hoc:
docker compose -f deploy/docker-compose.yml run --rm backup

# Recurring: add the backup service to a host crontab, e.g. nightly at 02:00 UTC
0 2 * * *  docker compose -f /path/to/deploy/docker-compose.yml run --rm backup
```
Backups land in `deploy/backups/` on the host (bind-mounted, not in a Docker
volume, so they survive `docker compose down -v`).

## Kill switch — stop trading immediately

The kill switch is enforced inside `SafetyGuardrails.validate()` and blocks
**every** order submission path (paper, shadow, and IBKR paper) regardless of
mode — this is the fastest way to stop everything:

```bash
curl -X POST http://localhost:8000/api/safety/kill-switch/enable \
     -H 'Content-Type: application/json' -d '{"reason": "manual stop", "by": "operator"}'
```
Check status any time: `curl http://localhost:8000/api/safety/kill-switch` —
also shown on the dashboard's IBKR Paper tab.

To disable once the issue is resolved:
```bash
curl -X POST http://localhost:8000/api/safety/kill-switch/disable \
     -H 'Content-Type: application/json' -d '{"by": "operator"}'
```

### Stop *all* automation (not just new orders)

Kill switch alone stops order submission but the scheduler/sync loop keep
running (harmlessly — they'll just see every submission rejected). To fully
halt automation:
```bash
curl -X POST http://localhost:8000/api/safety/kill-switch/enable -d '{"reason":"stop"}'
docker compose -f deploy/docker-compose.yml stop autonomous-scheduler ibkr-paper-sync
# api, dashboard, and ibkr-gateway can stay up for visibility/investigation
```

## Known limitations (see also `autonomous/orchestrator.py` module docstring)

- IBKR positions are account-wide; this deployment assumes at most one
  `IB_PAPER_ELIGIBLE`/`IB_PAPER_ACTIVE` strategy trades a given symbol at a
  time (enforced at eligibility-check time, not just assumed).
- `has_safety_config` in live-readiness metrics is a global flag, not yet
  per-strategy — acceptable only because real live trading remains fully
  blocked regardless.
- The IBKR Client Portal Gateway's own container/image is not provided by
  this repo (see "IBKR Gateway" above).
