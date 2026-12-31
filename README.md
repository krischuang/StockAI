# Stock System

A professional quantitative investment platform built for systematic strategy research, validation, and live deployment. The system enforces institutional-grade risk controls, statistical validation, and a formal research-to-live pipeline at every stage.

---

## Verification Status

This is a large system built and extended over several months; not every subsystem has been run to completion, and an unexamined "it all works" claim is worse than an honest account of what's actually been proven — the same anti-overfitting discipline the trading logic itself enforces (see Design Principles, below) applied to the documentation. This is the honest breakdown as of 2027-01-01:

**Verified — real execution, real output on disk, checked directly against the database and filesystem:**
- **Backtesting engine + alpha factory**: `alpha_backtest_results` holds 83 real backtest runs with full equity-curve arrays and derived risk metrics (Sharpe 0.84–15.99, drawdowns computed, not placeholders); `strategy_candidates` (1,148 rows), `alpha_candidates` (145 rows), and `scanner_rankings` (446 rows) confirm repeated real use over time, not a one-off demo run.
- **Reproducibility / Monte Carlo**: a real audit (`docs/p2-reproducibility-fixes-2026-07-04.md`) found and fixed genuine non-determinism bugs — unseeded `np.random` inside the Monte Carlo ruin calculation, and a wall-clock-dependent fallback date affecting after-cost Sharpe — with 6 new regression tests added and the full suite verified green (527 passed).
- **Simulated (non-broker) paper trading**: `paper_trading_trades` has 5 real trades with real tickers, realistic prices, computed P&L, and cited signal reasoning.

**Partially verified — the mechanism genuinely runs, but a specific claim needs qualifying:**
- **Walk-forward optimization**: the logic executes and has real downstream effects (reflected in the backtest results above), but the dedicated `wfo_results`/`regime_wfo_results` tables meant to persist a final WFO report are both empty. Accurate framing: "walk-forward optimization runs and influences results," not "walk-forward results are logged to a dedicated report table."
- **IBKR Client Portal Gateway paper trading**: connected successfully at least once (2026-07-05, paper account `DUQ844775`, a real position snapshot recorded). A formal 30-day paper-trading pilot was declared (`state/paper_trading_pilot.json`, frozen config, explicit no-new-features rule), but by 2026-07-08 the gateway was unauthenticated, and `ibkr_paper_orders`/`ibkr_paper_decisions` are both empty — there is no evidence the 30-day pilot ran to completion. Accurate framing: "built a real IBKR paper-trading integration and connected it successfully," not "completed an ongoing paper-trading track record."

**Not yet verified — implemented in code, but no execution evidence found on disk:**
- **ML ensemble** (XGBoost/LightGBM/RF): `ml_model_versions` has 0 rows; no trained model artifact was found.
- **Strategy-level portfolio construction** (Risk Parity, Kelly, HRP, Black-Litterman): `portfolio_allocations`, `portfolio_snapshots`, and `rebalance_events` are all 0 rows.

If you're reading this before an interview: lead with the first section, qualify the second precisely if asked, and don't claim the third until it's actually been run.

---

## Architecture

```
┌───────────────────────────────────────────────────────────────────────┐
│                    backend/quant_platform/                            │
│                                                                       │
│  alpha_engine/ ──► factors/ ──► governance/ ──► execution/            │
│  (discovery)      (registry)    (lifecycle)     (orders + safety)     │
│        │               │               │               │              │
│   autonomous/      portfolio/       regime/          costs.py          │
│  (research loop)  (alloc+rebal)   (detection)    (tx cost model)      │
│        │               │               │               │              │
│   worker_ai/       research/        risk/           adapters.py        │
│  (AI delegate)    (backtest)      (VaR/CVaR)      (broker ABC)        │
│                                       │               │              │
│                                    api/          position_sizer.py    │
│                                  (FastAPI)       (6 sizing models)    │
└───────────────────────────────────────────────────────────────────────┘
         ▲                                                ▼
 backend/live_trader/                                 src/ (repo root)
  (daily runner)                                     (Next.js UI)
         ▲
backend/backtesting_engine/
  (offline CSV)
```

---

## Modules

The React/Next.js app is the repository root package (`package.json`, `src/`);
the Python trading platform lives under `backend/`.

| Module | Purpose |
|--------|---------|
| `backend/quant_platform/` | Institutional quant platform — research, risk, execution, governance |
| `backend/live_trader/` | Daily automated trading bot (paper & live) |
| `backend/backtesting_engine/` | Lightweight offline backtester with CSV data |
| `src/` | Next.js web UI for live monitoring, research, and fund governance |

---

## Quant Platform

The core of the system. Structured in layers so every component has a single responsibility.

### Module Map

```
quant_platform/
├── core/
│   ├── database.py              SQLite persistence (WAL mode, all platform state)
│   └── cache.py                 In-memory price/data cache
│
├── strategies/
│   ├── base.py                  BaseStrategy ABC, Signal, ParameterSpace
│   ├── examples.py              MA Crossover, RSI Mean Reversion, Momentum
│   └── registry.py              Central strategy registry
│
├── research/                    ── Strategy Research ──
│   ├── metrics.py               CAGR, Sharpe, Sortino, Calmar, MaxDD, WinRate, PF, Expectancy
│   ├── backtester.py            Event-driven backtester (slippage + commission)
│   ├── walk_forward.py          Walk-forward optimisation (IS/OOS rolling windows)
│   ├── monte_carlo.py           Bootstrap Monte Carlo (10k paths, ruin probability)
│   ├── optimizer.py             Bayesian parameter search (Optuna)
│   └── strategy_lab.py          Full research pipeline orchestrator
│
├── governance/                  ── Strategy Lifecycle ──
│   ├── strategy_governor.py     State machine (Research→Paper→Live→Paused→Retired)
│   ├── pipeline.py              Stage-gate promotion with pass/fail criteria
│   ├── framework.py             Governance modes (MANUAL / SEMI_AUTONOMOUS / FULLY_AUTONOMOUS)
│   └── lifecycle_manager.py     Unified 10-state autonomous lifecycle machine
│
├── alpha_engine/                ── Alpha Research ──
│   ├── formula.py               Expression tree DSL (19 factors, 17 operators)
│   ├── evaluator.py             Vectorized pandas factor evaluation
│   ├── backtester.py            Alpha backtester (Sharpe, Calmar, Profit Factor, Recovery)
│   ├── scorer.py                Composite quality scorer (6-metric weighted formula)
│   ├── pipeline.py              7-stage alpha validation pipeline
│   └── lifecycle.py             Alpha decay state machine (5 states)
│
├── factors/
│   ├── engine.py                Cross-sectional factor scoring (Momentum, Value, Quality, …)
│   ├── discovery/               Automated factor discovery loop
│   └── registry.py              Centralized FactorRegistry with 19 factors + 17 operators
│
├── regime/
│   ├── detector.py              4-method regime detection (rule-based, HMM, k-means, ML)
│   └── router.py                Strategy-to-regime routing with allocation multipliers
│
├── portfolio/
│   ├── constructor.py           Asset-level: Equal Weight, Risk Parity, Vol-Target, Kelly, MVO
│   ├── allocator.py             Strategy-level: 8 allocation models (HRP, BL, Confidence, …)
│   └── rebalancer.py            Autonomous rebalancer (5 triggers, 6 actions, turnover cap)
│
├── execution/                   ── Order Execution ──
│   ├── safety.py                10-rule safety guardrails + global kill switch
│   ├── costs.py                 Transaction cost engine (commission + spread + impact + borrow)
│   ├── adapters.py              Broker abstraction (Paper, Shadow, LiveStub adapters)
│   ├── readiness.py             7-stage live readiness governance pipeline
│   ├── position_sizer.py        Dynamic position sizing (6 models, drawdown-adaptive)
│   └── brokers/
│       ├── base.py              Abstract broker interface
│       └── paper.py             Full paper broker (slippage, commission, fills)
│
├── risk/
│   └── engine.py                VaR (95/99%), CVaR, stress tests, sector exposure
│
├── ml/
│   ├── features.py              10 price/volume/momentum features
│   └── pipeline.py              XGBoost + LightGBM + RF ensemble, walk-forward training
│
├── ai/
│   └── research_agent.py        Claude-powered strategy hypothesis generation
│
├── autonomous/
│   ├── research_loop.py         Continuous alpha discovery and lifecycle management loop
│   └── worker_ai.py             WorkerAI delegation agent (governance-constrained)
│
└── api/
    ├── main.py                  FastAPI application (all routers registered)
    ├── portfolio_router.py      Portfolio construction and NAV
    ├── quant_router.py          Strategy research and backtest triggers
    ├── regime_router.py         Regime detection and routing
    ├── alpha_factory_router.py  Alpha registry, lifecycle, decay endpoints
    ├── safety_router.py         Safety guardrails and kill switch
    ├── shadow_router.py         Shadow trading sessions
    ├── readiness_router.py      Live readiness governance pipeline
    ├── allocator_router.py      Strategy-level capital allocation
    ├── rebalancer_router.py     Portfolio rebalancing plans and execution
    ├── governance_router.py     Approval queue, mode control, lifecycle transitions
    └── fund_router.py           Fund-level overview, snapshots, governance summary
```

### Setup

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r quant_platform/requirements.txt
```

### Start the API backend

```bash
# from backend/
uvicorn quant_platform.api.main:app --reload --port 8000
```

---

## Strategy Lifecycle

Every strategy must pass through formal stage gates before touching real capital. The platform supports two lifecycle systems that work together.

### Classic Promotion Pipeline

```
Research
   │  promote_to_backtesting()
   ▼
Backtesting ── Strategy Lab: baseline + WFO + Monte Carlo
   │  evaluate_backtest()  ──  requires OOS Sharpe ≥ 0.5, MaxDD ≤ 20%, ≥ 50 trades
   ▼
Paper Trading ── Live paper broker, minimum 21 trading days
   │  evaluate_paper_run() ──  requires return > 0, Sharpe ≥ 0.4, no day < -3%
   ▼
Approved ── Awaiting PM sign-off
   │  go_live(allocation_pct=0.05)
   ▼
Live ── Active trading, daily monitoring
   │  Auto-pauses if: drawdown > 15% OR rolling Sharpe < 0.5 OR 10 consecutive losses
   ▼
Paused / Retired
```

### Autonomous 10-State Lifecycle (Phase 3)

```
CANDIDATE ──auto──► VALIDATING ──pass──► PAPER ──► SHADOW ──► ACTIVE
                        │ fail                                    │
                        ▼                                  soft decay ▼
                     RETIRED                              WATCHLIST ◄──► ACTIVE (recovery)
                                                              │
                                                       hard decay ▼
                                                          DEGRADED
                                                              │ negative Sharpe
                                                              ▼
                                                           PAUSED ──30d──► RETIRED ──90d──► ARCHIVED
```

```python
from quant_platform.governance.lifecycle_manager import AutonomousLifecycleManager, StrategyLifecycleState

mgr = AutonomousLifecycleManager()

# Force a specific transition
event = mgr.transition("strat-001", StrategyLifecycleState.PAPER, reason="Passed validation")

# Auto-evaluate all non-terminal strategies against live metrics
events = mgr.evaluate_all()
```

---

## Alpha Factory

A centralized factor + operator DSL for building, evaluating, and ranking alpha expressions.

### Factor Registry

19 built-in factors across 9 categories:

| Category | Factors |
|----------|---------|
| Price | `open`, `high`, `low`, `close` |
| Returns | `returns` |
| Volume | `volume`, `adv` |
| Volatility | `volatility`, `skewness` |
| Momentum | `momentum`, `roc` |
| Technical | `rsi`, `macd` |
| Trend | `trend`, `relative_strength` |
| Mean Reversion | `mean_reversion` |
| Breadth | `market_breadth` |

17 operators across 3 classes:

| Class | Operators |
|-------|-----------|
| Cross-sectional | `rank`, `zscore`, `demean`, `scale`, `winsorize` |
| Time-series unary | `ts_mean`, `ts_std`, `ts_min`, `ts_max`, `ts_delta`, `ts_delay`, `ts_rank`, `decay_linear` |
| Binary | `add`, `sub`, `mul`, `div` |

```python
from quant_platform.factors.registry import REGISTRY

REGISTRY.describe()           # summary by category
REGISTRY.all_factors()        # list[FactorMeta]
REGISTRY.factors_by_category("momentum")
```

### Alpha Validation Pipeline (7 stages)

```
Stage 1: Structure        — expression depth, operator count, duplicate check
Stage 2: Signal Quality   — NaN ratio < 20%, non-zero variance, ≥ 100 effective dates
Stage 3: Backtest         — Sharpe, MaxDD, WinRate, Calmar, Profit Factor
Stage 4: Walk-Forward     — OOS/IS Sharpe ratio ≥ 0.50
Stage 5: Monte Carlo      — Ruin probability ≤ 20%
Stage 6: Cost-Adjusted    — Net Sharpe after transaction costs
Stage 7: Quality Score    — Weighted composite scorer
```

**Scorer formula:**
```
score = 0.30 × sharpe  + 0.20 × sortino + 0.15 × calmar
      + 0.15 × robustness + 0.10 × stability + 0.10 × profitability
```

### Alpha Decay Detection

5-state alpha lifecycle machine monitors live performance against backtest baseline:

| Transition | Trigger |
|------------|---------|
| ACTIVE → WATCHLIST | Sharpe drops 30% or win rate drops 8pp |
| ACTIVE → DEGRADED | Sharpe drops 50% or drawdown exceeds 1.5× baseline |
| WATCHLIST → ACTIVE | Sharpe recovers to 80% of baseline |
| DEGRADED → PAUSED | Negative Sharpe |
| PAUSED → RETIRED | Paused ≥ 30 days |

---

## Regime Detection

Four independent detection methods run in parallel and are ensembled for confidence scoring:

| Method | Description |
|--------|-------------|
| `rule_based` | Threshold rules on VIX, trend, breadth, volatility |
| `hmm` | Hidden Markov Model with 4 hidden states |
| `kmeans` | K-means clustering on rolling feature vectors |
| `ml` | Gradient-boosted classifier trained on labelled regime history |

**Detected regimes:** `bull_quiet` · `bull_volatile` · `bear_quiet` · `bear_volatile` · `crisis` · `recovery` · `sideways`

```python
from quant_platform.regime.detector import RegimeDetector
from quant_platform.regime.router import RegimeRouter

detector = RegimeDetector()
result = detector.detect(features_dict)   # result.regime, result.confidence

router = RegimeRouter()
routing = router.route("strat-001", result.regime)
# routing.allocation_multiplier → 0.0 – 1.5
```

---

## Trading Safety Guardrails

10 ordered safety checks applied to every live order. All checks are bypassed for `PAPER`, `SHADOW`, and `BACKTEST` modes.

| # | Check | Default Limit |
|---|-------|---------------|
| 0 | Global kill switch | — |
| 1 | Blocked symbols list | — |
| 2 | Allowed symbols filter | — |
| 3 | Max order size | 10% of capital |
| 4 | Max position size (post-fill) | 20% of capital |
| 5 | Max open positions | 20 |
| 6 | Max trades per day | 100 |
| 7 | Daily loss limit | 3% of capital |
| 8 | Max drawdown limit | 15% |
| 9 | Leverage limit | 1.0× |
| 10 | Market hours check | 13:30–20:00 UTC (warning only) |

```python
from quant_platform.execution.safety import SafetyGuardrails, SafetyConfig
from quant_platform.execution.safety import enable_kill_switch, kill_switch_active

guardrails = SafetyGuardrails(SafetyConfig(max_daily_loss_pct=0.02))
result = guardrails.validate("AAPL", "buy", 100, 150.0, context)

enable_kill_switch(reason="Black swan event", by="risk_officer")
kill_switch_active()  # → True
```

**Kill switch API:**

| Method | Endpoint |
|--------|----------|
| GET | `/api/safety/kill-switch` |
| POST | `/api/safety/kill-switch/enable` |
| POST | `/api/safety/kill-switch/disable` |
| GET | `/api/safety/violations` |

---

## Transaction Cost Engine

Models all components of transaction cost in basis points:

| Component | Default | Formula |
|-----------|---------|---------|
| Commission | 5 bps | flat per leg |
| Spread | 2 bps | half-spread × 2 |
| Slippage | 3 bps | fixed adverse fill |
| Market Impact | 10 bps | `notional × bps × √(qty / ADV)` |
| Borrow Fee | 50 bps/yr | short side only |
| Funding Rate | 0.5 bps/day | per holding day |

```python
from quant_platform.execution.costs import TransactionCostEngine, CostConfig

engine = TransactionCostEngine(CostConfig(commission_bps=4.0))
cost = engine.compute(price=150.0, quantity=500, side="buy",
                      adv_shares=2_000_000, holding_days=3)
# cost.total_bps, cost.market_impact_bps, cost.borrow_cost_bps
```

---

## Broker Abstraction Layer

All order flow passes through a single `ExecutionService` that wires safety → broker → costs:

```
ExecutionService.submit()
      │
      ├──► SafetyGuardrails.validate()     (PAPER + SHADOW + LIVE by default)
      ├──► BrokerAdapter.place_order()     (dispatches to correct broker)
      └──► TransactionCostEngine.compute() (attaches cost breakdown to result)
```

Every order attempt — approved or rejected — is written to the `execution_audit` table and accessible via `GET /api/ibkr/executions`. **No order placement ever bypasses `ExecutionService`.**

Adapters shipped:

| Adapter | Mode | Behaviour |
|---------|------|-----------|
| `PaperBrokerAdapter` | PAPER | Full simulated fills with slippage |
| `ShadowBrokerAdapter` | SHADOW | Virtual fills only — no network calls |
| `IBKRPaperBrokerAdapter` | PAPER | Real fills via IBKR Client Portal Gateway |
| `IBKRShadowBrokerAdapter` | SHADOW | Mirrors IBKR market data; execution is virtual via `ShadowBroker` |
| `LiveBrokerStubAdapter` | LIVE | Rejects all orders until a real broker is wired up |

```python
from quant_platform.execution.adapters import ExecutionService, PaperBrokerAdapter

svc = ExecutionService(adapter=PaperBrokerAdapter())
result = svc.submit("AAPL", "buy", 100, 150.0, strategy_id="strat-001")
# result.safety.approved, result.fill, result.cost
```

---

## IBKR Paper Trading

> **Live trading is not enabled.** The integration supports IBKR paper accounts only. No live account credentials are read or used anywhere in the codebase.

### Setup

1. Download and run **IBKR Client Portal Gateway**:
   ```bash
   ./bin/run.sh root/conf.yaml
   ```
2. Log in at `https://localhost:5001` (self-signed cert — accept the browser warning).
3. Set environment variables:
   ```bash
   export IBKR_GATEWAY_URL=https://localhost:5001
   export IBKR_ACCOUNT_ID=DUQ844775   # must start with DU
   ```

### PAPER vs. SHADOW

| | `IBKRPaperBrokerAdapter` (PAPER) | `IBKRShadowBrokerAdapter` (SHADOW) |
|-|----------------------------------|-------------------------------------|
| **Orders sent to IBKR** | Yes — to paper account | **Never** |
| **Fills source** | IBKR gateway | `ShadowBroker` (simulated) |
| **Network required** | Yes | No |
| **Use case** | End-to-end paper validation | Local dev, CI, unit testing |

`IBKRShadowBrokerAdapter` is a true virtual execution mode. Its `place_order()` routes exclusively through `ShadowBroker` and never calls any IBKR API — not even the paper gateway.

### Account Safety Checks

Before any order reaches the IBKR gateway, `IBKRPaperBrokerAdapter.place_order()` verifies:
- Account ID starts with `DU` (paper prefix)
- Any non-`DU` account → order is `REJECTED` immediately, violation saved to DB, no network call made

### Safety Enforcement

`SafetyConfig` enforces guardrails in **PAPER, SHADOW, and LIVE** modes by default (previously LIVE only). Override:

```python
from quant_platform.execution.safety import SafetyConfig
from quant_platform.execution.modes import TradingMode

cfg = SafetyConfig(
    enforce_for_modes=[TradingMode.LIVE],  # relax to LIVE-only for specific use cases
    blocked_symbols=["SPX", "VIX"],
)
```

### Kill Switch

The kill switch is **persistent across restarts** (stored in `kill_switch_state` SQLite table, loaded on startup via `load_kill_switch_from_db()`).

```python
from quant_platform.execution.safety import enable_kill_switch, disable_kill_switch, kill_switch_active

enable_kill_switch(reason="Flash crash detected", by="risk_officer")
kill_switch_active()  # → True

disable_kill_switch(by="risk_officer")
kill_switch_active()  # → False
```

REST endpoints: `POST /api/safety/kill-switch/enable` · `POST /api/safety/kill-switch/disable` · `GET /api/safety/kill-switch`

### Smoke Test

Validates end-to-end connectivity and safety plumbing against the paper gateway. Fully environment-configurable — no hardcoded account IDs.

```bash
# Connectivity + safety checks only (no order placed):
python scripts/ibkr_paper_smoke_test.py

# Target a specific paper account:
IBKR_EXPECTED_ACCOUNT_ID=DUQ844775 python scripts/ibkr_paper_smoke_test.py

# Use a different test symbol:
IBKR_SMOKE_TEST_SYMBOL=SPY python scripts/ibkr_paper_smoke_test.py

# Enable a real 1-share test order (requires explicit opt-in):
IBKR_ALLOW_TEST_ORDER=true python scripts/ibkr_paper_smoke_test.py
```

| Env var | Default | Purpose |
|---------|---------|---------|
| `IBKR_EXPECTED_ACCOUNT_ID` | (unset) | If set, abort if account doesn't match |
| `IBKR_EXPECTED_ACCOUNT_PREFIX` | `DU` | Required prefix (safety guard) |
| `IBKR_SMOKE_TEST_SYMBOL` | `AAPL` | Symbol for price checks and optional test order |
| `IBKR_ALLOW_TEST_ORDER` | `false` | Set to `true` to place a real 1-share paper order |

All order placement goes through `ExecutionService` — the script never calls `broker.place_order()` directly. The adapter's `get_latest_price()` public method is used for price lookups, not `adapter._ibkr`.

**Smoke test flow** — sections run in order; script exits early if gateway is unreachable:

| Section | What is checked | Notes |
|---------|-----------------|-------|
| Account Safety | Prefix matches `IBKR_EXPECTED_ACCOUNT_PREFIX` (default `DU`) | Aborts if live account detected |
| Account ID Match | If `IBKR_EXPECTED_ACCOUNT_ID` set, account must match exactly | Skipped if env var not set |
| Kill Switch | Kill switch is inactive at startup | Must be off before smoke test |
| Gateway Connectivity | `broker.is_connected()` via Client Portal Gateway | Remaining steps skipped if unreachable |
| Account Info | Equity > 0, broker tag = `ibkr_paper`, currency = USD | Read-only |
| Positions | Endpoint returns a list | Read-only |
| Open Orders | Endpoint returns a list | Read-only |
| Market Data | Price > 0 for `IBKR_SMOKE_TEST_SYMBOL` and `SPY` | Read-only |
| ExecutionService Setup | Adapter created, `account_id` public, `get_latest_price()` public | Verifies public API contract |
| Safety Rejection | `SMOKE_BLOCKED` symbol rejected by guardrails; order status = `rejected` | Always runs; no broker call |
| Optional Test Order | 1-share market buy via `ExecutionService` | Off by default; `IBKR_ALLOW_TEST_ORDER=true` to enable |
| Execution Audit | Audit table readable; extended fields present (`latency_ms`, `error_type`, `price_estimate`) | Read-only |

Default mode is **read-only** — no order is placed unless `IBKR_ALLOW_TEST_ORDER=true`. The safety rejection test always runs and demonstrates that blocked symbols are caught before reaching the broker.

### Pre-Flight Checklist

Six-point operational readiness check before starting a paper trading validation run:

```bash
# Run against the live DB:
python scripts/ibkr_paper_checklist.py

# Use a separate DB:
IBKR_CHECKLIST_DB_PATH=/tmp/checklist.db python scripts/ibkr_paper_checklist.py
```

| Check | What is validated |
|-------|-------------------|
| 1. Account Safety | Account starts with `DU` — live accounts abort immediately |
| 2. Gateway Connectivity | Gateway reachable and authenticated |
| 3. Kill Switch Toggle | `activate_kill_switch()` → verify active → `deactivate_kill_switch()` → verify inactive |
| 4. Safety Rejection | `CHECKLIST_BLOCKED` symbol rejected via `ExecutionService` |
| 5. Execution Audit | Audit table readable; extended fields present |
| 6. Reconciliation | `ReconciliationService.run()` completes; no critical mismatches |

The checklist always restores the kill switch to its pre-run state. No live order is ever placed.

### Continuous Paper Runner

A long-running loop that generates signals and submits orders through `ExecutionService`:

```bash
# Run with defaults (AAPL + SPY, 60-second interval, MA crossover strategy):
python scripts/run_ibkr_paper_runner.py

# Custom configuration:
IBKR_RUNNER_SYMBOLS=AAPL,SPY,QQQ \
IBKR_RUNNER_INTERVAL=30 \
IBKR_RUNNER_STRATEGY=rsi \
python scripts/run_ibkr_paper_runner.py
```

| Env var | Default | Purpose |
|---------|---------|---------|
| `IBKR_RUNNER_SYMBOLS` | `AAPL,SPY` | Comma-separated symbol list |
| `IBKR_RUNNER_INTERVAL` | `60` | Seconds between ticks |
| `IBKR_RUNNER_STRATEGY` | `ma_crossover` | `ma_crossover` / `rsi` / `momentum` |
| `IBKR_RUNNER_ID` | `paper_runner_1` | Runner instance name (for heartbeat key) |
| `IBKR_RUNNER_DB_PATH` | `quant_platform.db` | SQLite DB path |
| `IBKR_RUNNER_MAX_ITERS` | `0` | Stop after N iterations (0 = forever) |

The runner records a heartbeat (status, positions, PnL snapshot, signals) on every tick and is visible via `GET /api/ibkr/status`. Kill switch is checked before every iteration. Only `IBKRPaperBrokerAdapter` is ever instantiated — live accounts are blocked at the adapter level.

### PnL Reconciliation

Compares IBKR paper account positions against the system's execution audit to detect mismatches:

```bash
# Trigger via API:
GET /api/ibkr/reconciliation?run=true

# Fetch recent reconciliation history:
GET /api/ibkr/reconciliation?limit=20
```

| Severity | Meaning |
|----------|---------|
| `ok` | All positions match (within ±0.01 shares) |
| `warning` | Mismatch ≤ 1 share — investigate |
| `critical` | Mismatch > 1 share, gateway unreachable, or equity ≤ 0 — blocks live readiness |

Unresolved critical mismatches block the `RECONCILIATION_CLEAN` stage of the live-readiness pipeline.

### Supervisor Dashboard

The **Supervisor** page at `/supervisor` in the Next.js dashboard provides a real-time operational view of the paper trading system. It auto-refreshes every 30 seconds and shows:

- IBKR connection status (gateway reachable, authenticated, paper-only, account ID)
- Account equity and daily P&L snapshot
- Paper runner heartbeat, status, days active, and last-tick signals
- Execution summary (total submitted / approved / rejected by safety)
- Reconciliation last run, status, critical mismatch count
- Kill switch state with activation time and reason
- Recent execution table with latency, trading mode, and error type
- Safety rejections table with violation reason

The page sources all data from a single API call:

```bash
GET /api/ibkr/status
```

Returns a full health snapshot:
- `live_trading_enabled: false` — always
- Gateway connection and authentication status
- Account ID (verified to start with `DU`)
- Open positions and open order count
- Recent execution attempts + safety rejections
- Unresolved reconciliation warnings
- Paper runner last heartbeat and PnL

No route in the IBKR router accesses `adapter._ibkr`, `adapter._broker()`, or any private broker/client fields. All broker interaction is through the public adapter API.

### Execution Audit Trail

Every order attempt (approved or rejected) is recorded in the `execution_audit` table:

| Field | Description |
|-------|-------------|
| `request_id` | UUID per attempt |
| `strategy_id` | Originating strategy |
| `trading_mode` | paper / shadow / live |
| `broker_adapter` | Adapter class name |
| `account_id` | Account used |
| `symbol` / `side` / `quantity` | Order details |
| `price_estimate` | Price used for safety checks |
| `limit_price` / `stop_price` | Order limits (if set) |
| `safety_approved` | Whether guardrails passed |
| `rejection_reason` | If rejected, why |
| `submitted_to_broker` | Whether the broker was actually called |
| `broker_order_id` | Gateway-assigned order ID |
| `cost_breakdown` | JSON cost breakdown (filled orders) |
| `latency_ms` | Broker round-trip time in milliseconds |
| `error_type` | `safety_rejection` / `not_implemented` / `broker_rejection` |
| `error_message` | Full error text |
| `broker_response_raw` | Sanitized raw broker response |

```bash
GET /api/ibkr/executions?limit=50&symbol=AAPL
```

---

## Live Readiness Pipeline

14-stage gate that must pass before any strategy is promoted to live trading:

| Stage | Check | Default Threshold |
|-------|-------|-------------------|
| 1. Backtest Quality | Sharpe ≥ 1.0, MaxDD ≤ 20% | configurable |
| 2. Walk-Forward | OOS/IS Sharpe ratio ≥ 0.6 | configurable |
| 3. Paper Trading Minimum | ≥ 30 paper trading days, net PnL ≥ 0 | configurable |
| 4. Shadow Performance | Shadow Sharpe ≥ 0.5, ≥ 21 days | configurable |
| 5. Cost Impact | Cost-adjusted Sharpe ≥ 0.3 | configurable |
| 6. Risk Limits | All position/leverage limits pass | — |
| 7. Drawdown Tolerance | Live MaxDD ≤ 15% | configurable |
| 8. No Unresolved Violations | Zero safety violations in last 24 h | configurable |
| 9. Monte Carlo | Monte Carlo passed + 5th-pct Sharpe ≥ 0 | configurable |
| 10. Drift Threshold | Alpha drift score ≤ 0.25 (WATCHLIST ceiling) | configurable |
| 11. Paper Runner Ran | Runner active ≥ 5 calendar days | configurable |
| 12. Reconciliation Clean | Zero unresolved critical reconciliation mismatches | — |
| 13. Cost-Adjusted Performance | Net PnL after TX costs ≥ 0 | configurable |
| 14. Operator Sign-off | Manual approval required | always |

```python
from quant_platform.execution.readiness import LiveReadinessPipeline

pipeline = LiveReadinessPipeline()
report = pipeline.evaluate("strat-001", metrics_dict)
# report.approved_for_live, report.overall_status, report.stage_results
```

---

## Capital Allocation Engine

Strategy-level allocator (distinct from asset-level `portfolio/constructor.py`) that allocates capital across strategies within a fund.

8 allocation models:

| Model | Description |
|-------|-------------|
| `equal_weight` | 1/N across all strategies |
| `risk_parity` | Equal risk contribution via SLSQP |
| `hrp` | Hierarchical Risk Parity (correlation-tree linkage) |
| `max_sharpe` | Maximise portfolio Sharpe (quadratic programming) |
| `min_variance` | Minimise portfolio variance |
| `black_litterman` | BL with Sharpe-scaled views and risk-parity equilibrium |
| `confidence_weighted` | Weight ∝ alpha\_confidence × alpha\_stability × Sharpe |
| `regime_weighted` | Weight ∝ regime\_suitability × Sharpe |

```python
from quant_platform.portfolio.allocator import CapitalAllocator, StrategyProfile

profiles = [
    StrategyProfile("s1", "Momentum", sharpe=1.2, volatility=0.18, regime_suitability=0.8),
    StrategyProfile("s2", "MeanRev",  sharpe=0.9, volatility=0.12, regime_suitability=0.4),
]

allocator = CapitalAllocator(method="hrp", total_capital=5_000_000)
result = allocator.allocate(profiles)
# result.strategy_weights, result.capital_allocation, result.portfolio_sharpe
```

---

## Dynamic Position Sizing

6 sizing models with hard drawdown kill and liquidity scaling:

| Model | Logic |
|-------|-------|
| `fixed_fractional` | Fixed % of capital per trade |
| `volatility_target` | Scale to `target_vol / (daily_vol × √252)` |
| `risk_budget` | `max_loss_per_trade / stop_loss_pct` |
| `kelly` | `f* = (μ – rf) / σ²` × kelly\_fraction, capped at kelly\_cap |
| `confidence_weighted` | Base size × signal confidence × regime suitability |
| `drawdown_adaptive` | Linear ramp from threshold (full size) to full\_stop (zero size) |

```python
from quant_platform.execution.position_sizer import PositionSizer, SizingConfig, SizingContext

sizer = PositionSizer(SizingConfig(model="volatility_target", target_volatility=0.15))
result = sizer.size(price=150.0, context=SizingContext(
    capital=1_000_000, current_drawdown=0.05,
    daily_vol=0.012, annual_vol=0.19,
    expected_return=0.18, signal_confidence=0.75,
    regime_suitability=0.85,
))
# result.shares, result.notional, result.position_pct, result.capped
```

---

## Portfolio Rebalancing

Autonomous rebalancer monitors the live portfolio and generates minimal adjustment plans.

**5 triggers:**

| Trigger | Condition |
|---------|-----------|
| `schedule_based` | Weekly (Monday) / Monthly (day 1) / Daily |
| `risk_based` | Portfolio vol exceeds threshold |
| `regime_based` | Market regime changes |
| `performance_based` | Strategy Sharpe drops 30%+ from baseline |
| `capital_drift` | Actual weights drift > 10% from target |

**6 actions per strategy:**

`increase_allocation` · `decrease_allocation` · `pause_strategy` · `retire_strategy` · `promote_strategy` · `deploy_new_strategy`

```python
from quant_platform.portfolio.rebalancer import PortfolioRebalancer, RebalancerConfig

rb = PortfolioRebalancer(RebalancerConfig(schedule_frequency="weekly"), total_capital=5_000_000)

triggers = rb.check_triggers(current_weights, portfolio_vol=0.22, regime_changed=True)
plan = rb.build_plan(profiles, current_weights, trigger=triggers[0])
# plan.adjustments, plan.total_turnover, plan.estimated_cost, plan.requires_approval

result = rb.apply(plan, approved_by="risk_committee")
```

---

## Governance Framework

Controls what the autonomous system is permitted to do without human approval.

**Three modes:**

| Mode | Auto-approves |
|------|--------------|
| `MANUAL` | Nothing — every action requires human sign-off |
| `SEMI_AUTONOMOUS` | Promotions, retirements, small rebalances, decay state changes |
| `FULLY_AUTONOMOUS` | All of the above + live deployments, major rebalances, large capital increases |

**Always requires human approval (in all modes):** kill switch, emergency shutdown, config changes.

```python
from quant_platform.governance.framework import get_framework, GovernanceMode, ActionType

fw = get_framework()
fw.set_mode(GovernanceMode.SEMI_AUTONOMOUS, changed_by="operator")

# Submit an action — auto-approved or queued depending on mode
item = fw.submit(ActionType.ALPHA_PROMOTION, payload={"alpha_id": "a-001"})
if item.status.value == "auto":
    execute_promotion()

# Human review
fw.approve(item_id="...", reviewed_by="pm", notes="Looks good")
fw.reject(item_id="...", reviewed_by="pm", notes="Wait for regime clarity")
```

**Governance API:**

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/governance/mode` | Current governance mode |
| POST | `/api/governance/mode` | Change governance mode |
| GET | `/api/governance/queue` | Pending approval items |
| POST | `/api/governance/queue/{id}/approve` | Approve an item |
| POST | `/api/governance/queue/{id}/reject` | Reject an item |
| GET | `/api/governance/lifecycle` | All strategy lifecycle records |
| POST | `/api/governance/lifecycle/{id}/transition` | Force a state transition |
| POST | `/api/governance/lifecycle/evaluate-all` | Run autonomous evaluation |

---

## WorkerAI Integration

`WorkerAI` is the autonomous research and improvement agent. It can create tasks, generate reports, and propose changes — but all proposals must be approved by `GovernanceFramework` before execution.

**WorkerAI MAY:**
- Create and manage research tasks
- Generate structured alpha research reports
- Submit alpha promotion / retirement requests
- Create implementation proposals with governance routing

**WorkerAI MAY NOT:**
- Bypass governance controls
- Deploy unapproved code or strategies
- Execute trades without explicit approval
- Self-approve its own proposals

```python
from quant_platform.autonomous.worker_ai import WorkerAI, TaskType

ai = WorkerAI()

task = ai.create_task(
    TaskType.ALPHA_RESEARCH,
    title="Scan momentum factors in bull regime",
    priority=3,
)

report = ai.generate_alpha_research_report(alphas, regime="bull_quiet")
# report["promotion_candidates"], report["recommendations"]

proposal = ai.create_implementation_proposal(
    task_id=task.task_id,
    title="Add decay_linear to momentum factor",
    proposed_changes=[{"component": "formula.py", "change": "...", "rationale": "..."}],
    expected_impact={"sharpe_delta": 0.15, "risk_delta": 0.01},
)
# proposal.governance_item_id → routed to approval queue automatically
```

---

## Shadow Trading Engine

Mirrors live market activity with simulated orders — no real capital at risk. Used as the final validation stage before live deployment.

```
POST /api/shadow/sessions          # Create a new shadow session
GET  /api/shadow/sessions          # List all sessions
GET  /api/shadow/sessions/{id}/positions
GET  /api/shadow/sessions/{id}/pnl
POST /api/shadow/sessions/{id}/close
```

---

## API Reference

### All Registered Endpoints

| Prefix | Router | Key Functionality |
|--------|--------|-------------------|
| `/api/status` | main | Platform health |
| `/api/portfolio` | portfolio_router | NAV, positions, equity history |
| `/api/risk` | quant_router | Risk metrics |
| `/api/research` | quant_router | Backtest runs, WFO |
| `/api/factors` | quant_router | Factor scores |
| `/api/signals` | quant_router | Recent signals |
| `/api/ml` | quant_router | ML training and predictions |
| `/api/ai` | quant_router | AI strategy discovery |
| `/api/regime` | regime_router | Regime detection and routing |
| `/api/factory` | alpha_factory_router | Alpha registry, lifecycle, decay |
| `/api/safety` | safety_router | Kill switch, violations, validation |
| `/api/shadow` | shadow_router | Shadow trading sessions |
| `/api/readiness` | readiness_router | Live readiness gate pipeline |
| `/api/allocate` | allocator_router | Strategy-level capital allocation |
| `/api/rebalance` | rebalancer_router | Rebalancing triggers and plans |
| `/api/governance` | governance_router | Approval queue, mode, lifecycle |
| `/api/fund` | fund_router | Fund overview, snapshots, NAV history |

---

## Dashboard

A Next.js web UI with pages for every layer of the platform.

### Pages

| Page | Route | Description |
|------|-------|-------------|
| Portfolio Dashboard | `/` | NAV, equity curve, positions, signals, live trading panel |
| Alpha Rankings | `/alpha` | Top alpha rankings with metric breakdown |
| Alpha Generator | `/alpha-gen` | Generate new alpha expressions from the DSL |
| Alpha Library | `/alpha-lib` | Browse and compare all discovered alphas |
| Alpha Factory | `/alpha-factory` | Full alpha registry with lifecycle badges and score |
| Regime Detection | `/regime` | Current regime hero card, method comparison, routing panel |
| Alpha Decay | `/decay` | Decay watchlist, degraded signals, lifecycle override buttons |
| Fund Overview | `/fund` | Total capital, portfolio Sharpe/vol/DD, NAV sparkline, rebalances |
| Governance | `/governance` | Mode switcher, pending approval queue, strategy lifecycle table |
| Research Lab | `/research` | Strategy research and pipeline triggers |
| Portfolio Builder | `/portfolio` | Asset-level portfolio construction |
| Strategy Registry | `/registry` | All registered strategies with lifecycle state |
| Paper Trading | `/paper` | Paper trading sessions and P&L |
| Live Trading | `/live` | Live order panel with kill switch |
| Scanner | `/scanner` | Daily universe scanner |
| Crypto | `/crypto` | Crypto price and analysis |
| Stocks | `/stocks` | Stocks watchlist with sparklines and overlays |
| Backtesting Lab | `/backtest` | Full browser-based backtesting (10 strategies, 7 modes) |

### Run

```bash
# from the repository root — this is the root package
pnpm install
pnpm dev              # http://localhost:3000
```

---

## Database Schema

All state is persisted to a single SQLite file in WAL mode. The schema is auto-migrated on startup.

| Table | Description |
|-------|-------------|
| `strategies` | Strategy registry |
| `backtest_results` | Backtest run outputs |
| `wfo_results` | Walk-forward fold results |
| `paper_sessions` | Paper trading sessions |
| `alpha_candidates` | Discovered alpha expressions |
| `alpha_backtest_results` | Per-alpha backtest metrics |
| `factor_scores` | Daily factor ranking snapshots |
| `regime_detections` | Regime detection history |
| `shadow_sessions` | Shadow trading sessions |
| `shadow_orders` | Shadow order records |
| `shadow_fills` | Shadow fill records |
| `shadow_positions` | Shadow position snapshots |
| `shadow_pnl_snapshots` | Shadow P&L history |
| `safety_violations` | Every safety rule breach logged |
| `kill_switch_state` | Global kill switch record |
| `live_readiness_stages` | Per-stage readiness results |
| `readiness_reports` | Aggregated readiness reports |
| `strategy_allocations` | Strategy-level capital allocation snapshots |
| `rebalance_events` | Portfolio rebalance history |
| `governance_queue` | Approval queue (pending / approved / rejected) |
| `governance_events` | Mode changes and governance audit log |
| `fund_snapshots` | Daily fund-level NAV and performance |
| `worker_tasks` | WorkerAI task queue |
| `implementation_proposals` | WorkerAI proposals awaiting governance |
| `strategy_lifecycles` | Current lifecycle state per strategy |
| `lifecycle_transitions` | Full transition history with reasons |

---

## Strategy Governance API

```python
from quant_platform.governance.strategy_governor import StrategyGovernor
from quant_platform.governance.pipeline import ResearchPipeline

gov = StrategyGovernor(config)
pipeline = ResearchPipeline(config, governor=gov)

gov.register("strat-001", "RSI Mean Reversion", allocation_pct=0.10)
pipeline.start_backtesting("strat-001")
pipeline.evaluate_backtest("strat-001", wfo_result, baseline_result)

run_id = pipeline.start_paper_run("strat-001", starting_capital=100_000)
pipeline.evaluate_paper_run("strat-001", run_id, paper_equity, trades)
pipeline.deploy_live("strat-001", allocation_pct=0.05)
```

---

## Strategy Research

```python
# run from backend/
from quant_platform.research.strategy_lab import StrategyLab
from quant_platform.strategies.examples import RSIMeanReversionStrategy
import yaml

config = yaml.safe_load(open("quant_platform/config.yaml"))
lab = StrategyLab(config)

results = lab.run_full_pipeline(
    strategy_class=RSIMeanReversionStrategy,
    symbols=["AAPL", "MSFT", "GOOGL", "NVDA"],
    days=756,
)
# results["overall_verdict"] → "APPROVED" or "REJECTED"
```

---

## Risk Management

| Metric | Detail |
|--------|--------|
| VaR (95% / 99%) | Historical value-at-risk |
| CVaR | Conditional VaR (expected shortfall) |
| Stress tests | Scenario shocks applied to current positions |
| Sector exposure | Concentration limits by sector |

```python
from quant_platform.risk.engine import RiskEngine

re = RiskEngine(config)
report = re.compute(positions, returns_df)
```

---

## Portfolio Construction (Asset Level)

Five allocation methods for building symbol-level portfolios:

| Method | Description |
|--------|-------------|
| `equal_weight` | 1/N across all positions |
| `risk_parity` | Equal risk contribution (SLSQP optimised) |
| `volatility_target` | Scale to hit 10% portfolio vol |
| `kelly` | f* = Σ⁻¹μ, with 25% fractional Kelly |
| `mvo` | Maximise Sharpe via quadratic programming |

```python
from quant_platform.portfolio.constructor import PortfolioConstructor

pc = PortfolioConstructor(config)
allocation = pc.allocate(symbols, returns_df)
rebalance_trades = pc.rebalance_trades(allocation, current_weights)
```

---

## Machine Learning Alpha

An ensemble of XGBoost, LightGBM, and Random Forest with walk-forward retraining.

**Features:** 5d / 20d / 60d momentum · 20d / 60d volatility · RSI(14) · MACD signal · Bollinger band position · Volume ratio · Distance from 52-week high

**Output per symbol:** `prob_up`, `confidence`, `expected_return`, `model_agreement`

---

## AI Strategy Discovery

```python
from quant_platform.ai.research_agent import AIResearchAgent

agent = AIResearchAgent(config, strategy_registry=REGISTRY, lab=lab)
results = agent.discover(symbols, market_context="High inflation environment", days=756)
```

---

## Live Trader

A standalone daily trading bot that runs independently of the quant platform.

### Commands

```bash
# from backend/
python -m live_trader.main              # Run one cycle now
python -m live_trader.main --dry-run    # Signals only, no execution
python -m live_trader.main --schedule   # Run daily at 21:00 UTC
python -m live_trader.main --status     # Print portfolio status
python -m live_trader.main --reset      # Reset to starting capital
```

### Configuration (`backend/live_trader/config.yaml`)

```yaml
trading:
  mode: paper            # paper | live

universe:
  stocks: [AAPL, MSFT, GOOGL, AMZN, NVDA, SPY, QQQ]
  crypto: [BTC/USDT, ETH/USDT, SOL/USDT]

strategy:
  active: rsi_mean_reversion

risk:
  starting_capital: 10000.0
  max_position_pct: 0.20
  max_drawdown_pct: 0.15
  stop_loss_pct: 0.05
  take_profit_pct: 0.15
```

---

## Backtesting Engine

A lightweight offline backtester for rapid CSV-based strategy exploration.

```bash
cd backend/backtesting_engine
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python main.py                              # Default parameters
python main.py --csv data/your_data.csv     # Your own OHLCV data
python main.py --short 5 --long 20 --capital 50000
```

| Flag | Default | Description |
|------|---------|-------------|
| `--csv` | sample_data.csv | OHLCV CSV path |
| `--short` | 10 | Short MA window (days) |
| `--long` | 30 | Long MA window (days) |
| `--capital` | 10000 | Starting capital ($) |
| `--size` | 1.0 | Position size fraction |
| `--comm` | 0.001 | Commission rate |
| `--slip` | 0.001 | Slippage rate |
| `--no-plot` | — | Skip chart output |

---

## Design Principles

| Principle | Implementation |
|-----------|----------------|
| No look-ahead bias | Backtester slices `data[:t]` before each signal call |
| Anti-overfitting | Walk-forward requires OOS Sharpe ≥ 50% of IS Sharpe |
| Risk-adjusted returns | Sharpe / Sortino / Calmar are primary metrics — win rate is not |
| Fractional Kelly | 25% of full Kelly to prevent Kelly ruin |
| Risk-first halting | Hard halt on drawdown and loss limit breach |
| Statistical rigor | t-test + bootstrap CI before any strategy is promoted |
| Broker-agnostic | All brokers implement `BaseBroker` — swap with one config line |
| Governance-constrained AI | WorkerAI cannot bypass approval queue or self-approve |
| Audit trail | Every state change, limit breach, and governance decision logged to SQLite |
| WAL mode SQLite | Concurrent reads + writes without locking; all tables auto-migrated on startup |

---

## Requirements

- Python 3.11+
- Node.js 18+
