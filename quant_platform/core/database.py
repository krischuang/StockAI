"""SQLite persistence layer for all platform state."""

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from . import cache

_DB_PATH: Path | None = None


def init(path: str | Path) -> None:
    global _DB_PATH
    _DB_PATH = Path(path)
    _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _connect() as conn:
        _create_schema(conn)
        _upgrade_schema(conn)
        _upgrade_schema_v2(conn)
        _upgrade_schema_v3(conn)


@contextmanager
def _connect():
    if _DB_PATH is None:
        raise RuntimeError("Database not initialised — call init() first")
    conn = sqlite3.connect(_DB_PATH, detect_types=sqlite3.PARSE_DECLTYPES)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS strategies (
            id          TEXT PRIMARY KEY,
            name        TEXT NOT NULL,
            type        TEXT NOT NULL,
            parameters  TEXT NOT NULL,
            created_at  TEXT NOT NULL,
            status      TEXT NOT NULL DEFAULT 'research'
        );

        CREATE TABLE IF NOT EXISTS backtest_runs (
            id               TEXT PRIMARY KEY,
            strategy_id      TEXT,
            run_at           TEXT NOT NULL,
            data_start       TEXT NOT NULL,
            data_end         TEXT NOT NULL,
            params           TEXT NOT NULL,
            metrics          TEXT NOT NULL,
            equity_curve     TEXT,
            trades           TEXT,
            wfo_window       INTEGER,
            wfo_period_type  TEXT,
            is_valid         INTEGER NOT NULL DEFAULT 0,
            validation_notes TEXT
        );

        CREATE TABLE IF NOT EXISTS wfo_results (
            id                TEXT PRIMARY KEY,
            strategy_id       TEXT NOT NULL,
            run_at            TEXT NOT NULL,
            n_windows         INTEGER NOT NULL,
            oos_metrics       TEXT NOT NULL,
            window_details    TEXT NOT NULL,
            sharpe_degradation REAL NOT NULL,
            passes_validation  INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS factor_scores (
            date        TEXT NOT NULL,
            symbol      TEXT NOT NULL,
            momentum    REAL,
            value       REAL,
            quality     REAL,
            low_vol     REAL,
            growth      REAL,
            composite   REAL,
            rank        INTEGER,
            PRIMARY KEY (date, symbol)
        );

        CREATE TABLE IF NOT EXISTS portfolio_snapshots (
            date             TEXT PRIMARY KEY,
            nav              REAL NOT NULL,
            cash             REAL NOT NULL,
            num_positions    INTEGER NOT NULL,
            allocation_method TEXT NOT NULL,
            allocations      TEXT NOT NULL,
            metrics          TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS signals (
            id              TEXT PRIMARY KEY,
            generated_at    TEXT NOT NULL,
            symbol          TEXT NOT NULL,
            strategy_id     TEXT,
            action          TEXT NOT NULL,
            strength        REAL NOT NULL,
            confidence      REAL NOT NULL,
            expected_return REAL NOT NULL,
            reason          TEXT,
            executed        INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS trades (
            id           TEXT PRIMARY KEY,
            executed_at  TEXT NOT NULL,
            symbol       TEXT NOT NULL,
            side         TEXT NOT NULL,
            quantity     REAL NOT NULL,
            price        REAL NOT NULL,
            commission   REAL NOT NULL,
            slippage     REAL NOT NULL,
            pnl          REAL,
            strategy_id  TEXT,
            signal_id    TEXT,
            broker       TEXT NOT NULL DEFAULT 'paper'
        );

        CREATE TABLE IF NOT EXISTS risk_snapshots (
            date                TEXT PRIMARY KEY,
            portfolio_var_95    REAL,
            portfolio_var_99    REAL,
            expected_shortfall  REAL,
            max_position_pct    REAL,
            sector_exposures    TEXT,
            stress_results      TEXT,
            is_halted           INTEGER NOT NULL DEFAULT 0,
            halt_reason         TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_backtest_strategy ON backtest_runs(strategy_id);
        CREATE INDEX IF NOT EXISTS idx_signals_symbol    ON signals(symbol, generated_at);
        CREATE INDEX IF NOT EXISTS idx_trades_symbol     ON trades(symbol, executed_at);
    """)


def _upgrade_schema_v3(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS alpha_gen_jobs (
            id              TEXT PRIMARY KEY,
            status          TEXT NOT NULL DEFAULT 'running',
            universe        TEXT NOT NULL,
            n_alphas        INTEGER NOT NULL,
            n_generated     INTEGER NOT NULL DEFAULT 0,
            n_accepted      INTEGER NOT NULL DEFAULT 0,
            started_at      TEXT NOT NULL,
            completed_at    TEXT,
            error           TEXT,
            params          TEXT
        );

        CREATE TABLE IF NOT EXISTS alpha_candidates (
            id              TEXT PRIMARY KEY,
            job_id          TEXT,
            formula_str     TEXT NOT NULL,
            complexity      INTEGER NOT NULL DEFAULT 1,
            depth           INTEGER NOT NULL DEFAULT 0,
            universe        TEXT NOT NULL,
            status          TEXT NOT NULL DEFAULT 'generated',
            quality_score   REAL,
            warnings        TEXT,
            error           TEXT,
            generated_at    TEXT NOT NULL,
            backtested_at   TEXT
        );
        CREATE UNIQUE INDEX IF NOT EXISTS idx_alpha_formula ON alpha_candidates(formula_str, universe);

        CREATE TABLE IF NOT EXISTS alpha_backtest_results (
            alpha_id           TEXT PRIMARY KEY,
            cagr               REAL,
            sharpe_ratio       REAL,
            sortino_ratio      REAL,
            max_drawdown_pct   REAL,
            win_rate           REAL,
            annual_volatility  REAL,
            avg_turnover       REAL,
            annual_turnover    REAL,
            stability_score    REAL,
            total_return       REAL,
            n_rebalances       INTEGER,
            n_days             INTEGER,
            equity_curve       TEXT,
            dates              TEXT,
            yearly_returns     TEXT,
            monthly_returns    TEXT,
            is_sharpe          REAL,
            oos_sharpe         REAL,
            is_cagr            REAL,
            oos_cagr           REAL,
            top_holdings       TEXT,
            top_n              INTEGER,
            rebalance_freq     TEXT
        );
    """)


def _upgrade_schema_v2(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS strategy_lifecycle_history (
            id              TEXT PRIMARY KEY,
            strategy_id     TEXT NOT NULL,
            from_status     TEXT NOT NULL,
            to_status       TEXT NOT NULL,
            reason          TEXT,
            transitioned_by TEXT NOT NULL DEFAULT 'system',
            transitioned_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_lchistory_strategy
            ON strategy_lifecycle_history(strategy_id, transitioned_at);
    """)


# ── Strategies ────────────────────────────────────────────────────────────────

def upsert_strategy(name: str, strategy_type: str, parameters: dict, status: str = "research") -> str:
    # Deduplicate alpha-promoted strategies by their source alpha_id
    alpha_id = parameters.get("alpha_id") if isinstance(parameters, dict) else None
    if alpha_id:
        with _connect() as conn:
            row = conn.execute(
                "SELECT id FROM strategies WHERE type=? AND json_extract(parameters,'$.alpha_id')=?",
                (strategy_type, alpha_id),
            ).fetchone()
        if row:
            return row["id"]

    sid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            "INSERT INTO strategies(id,name,type,parameters,created_at,status) VALUES(?,?,?,?,?,?)",
            (sid, name, strategy_type, json.dumps(parameters), datetime.utcnow().isoformat(), status),
        )
    return sid


def get_strategies(status: str | None = None) -> list[dict]:
    with _connect() as conn:
        if status:
            rows = conn.execute("SELECT * FROM strategies WHERE status=?", (status,)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM strategies").fetchall()
    return [_row_to_dict(r) for r in rows]


# ── Backtest runs ─────────────────────────────────────────────────────────────

def save_backtest(strategy_id: str | None, data_start: str, data_end: str,
                  params: dict, metrics: dict, equity_curve: list,
                  trades: list, wfo_window: int | None = None,
                  wfo_period_type: str | None = None,
                  is_valid: bool = False, validation_notes: list | None = None) -> str:
    rid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT INTO backtest_runs
               (id,strategy_id,run_at,data_start,data_end,params,metrics,
                equity_curve,trades,wfo_window,wfo_period_type,is_valid,validation_notes)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (rid, strategy_id, datetime.utcnow().isoformat(), data_start, data_end,
             json.dumps(params), json.dumps(metrics),
             json.dumps(equity_curve), json.dumps(trades),
             wfo_window, wfo_period_type, int(is_valid),
             json.dumps(validation_notes or [])),
        )
    cache.delete_pattern("research:*")
    return rid


def get_backtest_run_by_id(run_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM backtest_runs WHERE id=?", (run_id,)
        ).fetchone()
    return _row_to_dict(row) if row else None


def get_backtest_runs(strategy_id: str | None = None, limit: int = 100) -> list[dict]:
    with _connect() as conn:
        if strategy_id:
            rows = conn.execute(
                "SELECT * FROM backtest_runs WHERE strategy_id=? ORDER BY run_at DESC LIMIT ?",
                (strategy_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM backtest_runs ORDER BY run_at DESC LIMIT ?", (limit,)
            ).fetchall()
    return [_row_to_dict(r) for r in rows]


# ── WFO results ───────────────────────────────────────────────────────────────

def save_wfo_result(strategy_id: str, oos_metrics: dict, window_details: list,
                    sharpe_degradation: float, passes: bool) -> str:
    rid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT INTO wfo_results
               (id,strategy_id,run_at,n_windows,oos_metrics,window_details,sharpe_degradation,passes_validation)
               VALUES(?,?,?,?,?,?,?,?)""",
            (rid, strategy_id, datetime.utcnow().isoformat(),
             len(window_details), json.dumps(oos_metrics),
             json.dumps(window_details), sharpe_degradation, int(passes)),
        )
    return rid


# ── Factor scores ─────────────────────────────────────────────────────────────

def save_factor_scores(date: str, scores: list[dict]) -> None:
    with _connect() as conn:
        conn.executemany(
            """INSERT OR REPLACE INTO factor_scores
               (date,symbol,momentum,value,quality,low_vol,growth,composite,rank)
               VALUES(:date,:symbol,:momentum,:value,:quality,:low_vol,:growth,:composite,:rank)""",
            [{**s, "date": date} for s in scores],
        )
    cache.delete_pattern("factors:*")


def get_factor_scores(date: str) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM factor_scores WHERE date=? ORDER BY rank", (date,)
        ).fetchall()
    return [dict(r) for r in rows]


def get_latest_factor_date() -> str | None:
    with _connect() as conn:
        row = conn.execute("SELECT MAX(date) as d FROM factor_scores").fetchone()
    return row["d"] if row else None


# ── Portfolio snapshots ───────────────────────────────────────────────────────

def save_portfolio_snapshot(date: str, nav: float, cash: float,
                            num_positions: int, method: str,
                            allocations: dict, metrics: dict) -> None:
    with _connect() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO portfolio_snapshots
               (date,nav,cash,num_positions,allocation_method,allocations,metrics)
               VALUES(?,?,?,?,?,?,?)""",
            (date, nav, cash, num_positions, method,
             json.dumps(allocations), json.dumps(metrics)),
        )
    cache.delete_pattern("portfolio:*")


def get_portfolio_history(limit: int = 252) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM portfolio_snapshots ORDER BY date DESC LIMIT ?", (limit,)
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


# ── Risk snapshots ────────────────────────────────────────────────────────────

def save_risk_snapshot(date: str, var_95: float, var_99: float, es: float,
                       max_pos_pct: float, sector_exposures: dict,
                       stress_results: dict, is_halted: bool = False,
                       halt_reason: str | None = None) -> None:
    with _connect() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO risk_snapshots
               (date,portfolio_var_95,portfolio_var_99,expected_shortfall,
                max_position_pct,sector_exposures,stress_results,is_halted,halt_reason)
               VALUES(?,?,?,?,?,?,?,?,?)""",
            (date, var_95, var_99, es, max_pos_pct,
             json.dumps(sector_exposures), json.dumps(stress_results),
             int(is_halted), halt_reason),
        )
    cache.delete_pattern("risk:*")


def get_latest_risk_snapshot() -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM risk_snapshots ORDER BY date DESC LIMIT 1"
        ).fetchone()
    return _row_to_dict(row) if row else None


# ── Signals & trades ──────────────────────────────────────────────────────────

def save_signal(symbol: str, action: str, strength: float, confidence: float,
                expected_return: float, reason: str = "",
                strategy_id: str | None = None) -> str:
    sid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT INTO signals
               (id,generated_at,symbol,strategy_id,action,strength,confidence,expected_return,reason)
               VALUES(?,?,?,?,?,?,?,?,?)""",
            (sid, datetime.utcnow().isoformat(), symbol, strategy_id,
             action, strength, confidence, expected_return, reason),
        )
    cache.delete_pattern("signals:*")
    return sid


def save_trade(symbol: str, side: str, quantity: float, price: float,
               commission: float, slippage: float, pnl: float | None = None,
               strategy_id: str | None = None, signal_id: str | None = None,
               broker: str = "paper") -> str:
    tid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT INTO trades
               (id,executed_at,symbol,side,quantity,price,commission,slippage,pnl,strategy_id,signal_id,broker)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
            (tid, datetime.utcnow().isoformat(), symbol, side, quantity, price,
             commission, slippage, pnl, strategy_id, signal_id, broker),
        )
    cache.delete_pattern("trades:*")
    return tid


# ── Helpers ───────────────────────────────────────────────────────────────────

def _upgrade_schema(conn: sqlite3.Connection) -> None:
    """Additive migrations — safe to run on every startup."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS strategy_lifecycle (
            strategy_id      TEXT PRIMARY KEY,
            status           TEXT NOT NULL DEFAULT 'research',
            approval_state   TEXT NOT NULL DEFAULT 'pending',
            allocation_pct   REAL NOT NULL DEFAULT 0.0,
            risk_budget_daily REAL NOT NULL DEFAULT 0.0,
            max_drawdown_pct REAL NOT NULL DEFAULT 0.15,
            min_sharpe       REAL NOT NULL DEFAULT 0.50,
            max_consecutive_losses INTEGER NOT NULL DEFAULT 10,
            paper_start_date TEXT,
            paper_end_date   TEXT,
            live_start_date  TEXT,
            paused_at        TEXT,
            paused_reason    TEXT,
            retired_at       TEXT,
            notes            TEXT,
            created_at       TEXT NOT NULL,
            updated_at       TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS strategy_daily_pnl (
            strategy_id TEXT NOT NULL,
            date        TEXT NOT NULL,
            pnl         REAL NOT NULL,
            pnl_pct     REAL NOT NULL,
            nav         REAL NOT NULL,
            num_trades  INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (strategy_id, date)
        );

        CREATE TABLE IF NOT EXISTS loss_limit_events (
            id          TEXT PRIMARY KEY,
            triggered_at TEXT NOT NULL,
            limit_type  TEXT NOT NULL,
            limit_pct   REAL NOT NULL,
            actual_pct  REAL NOT NULL,
            action      TEXT NOT NULL,
            resolved    INTEGER NOT NULL DEFAULT 0,
            resolved_at TEXT
        );

        CREATE TABLE IF NOT EXISTS kill_switch_log (
            id           TEXT PRIMARY KEY,
            switch_type  TEXT NOT NULL,
            strategy_id  TEXT,
            action       TEXT NOT NULL,
            reason       TEXT,
            activated_by TEXT NOT NULL DEFAULT 'system',
            activated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS paper_trading_runs (
            id                  TEXT PRIMARY KEY,
            strategy_id         TEXT NOT NULL,
            start_date          TEXT NOT NULL,
            end_date            TEXT,
            starting_capital    REAL NOT NULL,
            ending_capital      REAL,
            metrics             TEXT,
            status              TEXT NOT NULL DEFAULT 'running',
            promotion_decision  TEXT,
            rejection_reason    TEXT,
            created_at          TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS attribution_reports (
            id                   TEXT PRIMARY KEY,
            period_start         TEXT NOT NULL,
            period_end           TEXT NOT NULL,
            period_type          TEXT NOT NULL,
            strategy_attribution TEXT NOT NULL,
            sector_attribution   TEXT NOT NULL,
            asset_attribution    TEXT NOT NULL,
            total_pnl            REAL NOT NULL,
            total_return_pct     REAL NOT NULL,
            created_at           TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS ml_model_versions (
            id                 TEXT PRIMARY KEY,
            model_name         TEXT NOT NULL,
            version            INTEGER NOT NULL,
            train_start        TEXT NOT NULL,
            train_end          TEXT NOT NULL,
            val_auc            REAL,
            feature_importance TEXT,
            status             TEXT NOT NULL DEFAULT 'active',
            drift_score        REAL,
            last_drift_check   TEXT,
            created_at         TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS alpha_validation_reports (
            id              TEXT PRIMARY KEY,
            strategy_id     TEXT NOT NULL,
            validated_at    TEXT NOT NULL,
            p_value         REAL,
            sharpe_ci_low   REAL,
            sharpe_ci_high  REAL,
            information_ratio REAL,
            rolling_sharpe_trend REAL,
            regime_bull_sharpe REAL,
            regime_bear_sharpe REAL,
            cusum_alert     INTEGER NOT NULL DEFAULT 0,
            recommendation  TEXT NOT NULL,
            report_json     TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_lifecycle_status ON strategy_lifecycle(status);
        CREATE INDEX IF NOT EXISTS idx_daily_pnl_date  ON strategy_daily_pnl(date);
        CREATE INDEX IF NOT EXISTS idx_paper_runs      ON paper_trading_runs(strategy_id, status);

        CREATE TABLE IF NOT EXISTS paper_sessions (
            id               TEXT PRIMARY KEY,
            name             TEXT NOT NULL,
            strategy_name    TEXT NOT NULL,
            universe         TEXT NOT NULL,
            starting_capital REAL NOT NULL DEFAULT 1000.0,
            currency         TEXT NOT NULL DEFAULT 'AUD',
            commission_rate  REAL NOT NULL DEFAULT 0.001,
            status           TEXT NOT NULL DEFAULT 'active',
            created_at       TEXT NOT NULL,
            closed_at        TEXT
        );

        CREATE TABLE IF NOT EXISTS paper_positions (
            session_id  TEXT NOT NULL,
            symbol      TEXT NOT NULL,
            shares      REAL NOT NULL DEFAULT 0.0,
            avg_cost    REAL NOT NULL DEFAULT 0.0,
            opened_at   TEXT NOT NULL,
            PRIMARY KEY (session_id, symbol)
        );

        CREATE TABLE IF NOT EXISTS paper_trades_log (
            id          TEXT PRIMARY KEY,
            session_id  TEXT NOT NULL,
            symbol      TEXT NOT NULL,
            action      TEXT NOT NULL,
            shares      REAL NOT NULL,
            price       REAL NOT NULL,
            commission  REAL NOT NULL DEFAULT 0.0,
            pnl         REAL,
            reason      TEXT,
            executed_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS paper_equity_history (
            session_id      TEXT NOT NULL,
            date            TEXT NOT NULL,
            equity          REAL NOT NULL,
            cash            REAL NOT NULL,
            num_positions   INTEGER NOT NULL DEFAULT 0,
            unrealized_pnl  REAL NOT NULL DEFAULT 0.0,
            realized_pnl    REAL NOT NULL DEFAULT 0.0,
            PRIMARY KEY (session_id, date)
        );

        CREATE TABLE IF NOT EXISTS scanner_runs (
            id                   TEXT PRIMARY KEY,
            universe_name        TEXT NOT NULL,
            top_n                INTEGER NOT NULL,
            num_symbols_scanned  INTEGER NOT NULL DEFAULT 0,
            run_at               TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS scanner_rankings (
            run_id          TEXT NOT NULL,
            rank            INTEGER NOT NULL,
            symbol          TEXT NOT NULL,
            score           REAL NOT NULL,
            momentum_score  REAL,
            rs_score        REAL,
            trend_score     REAL,
            vol_score       REAL,
            liquidity_score REAL,
            reason          TEXT,
            PRIMARY KEY (run_id, rank)
        );

        CREATE INDEX IF NOT EXISTS idx_paper_sessions_status   ON paper_sessions(status);
        CREATE INDEX IF NOT EXISTS idx_paper_trades_session    ON paper_trades_log(session_id, executed_at);
        CREATE INDEX IF NOT EXISTS idx_paper_equity_session    ON paper_equity_history(session_id, date);
        CREATE INDEX IF NOT EXISTS idx_scanner_runs_at         ON scanner_runs(run_at);
    """)


# ── Strategy lifecycle ────────────────────────────────────────────────────────

def upsert_lifecycle(strategy_id: str, **fields) -> None:
    now = datetime.utcnow().isoformat()
    with _connect() as conn:
        existing = conn.execute(
            "SELECT strategy_id FROM strategy_lifecycle WHERE strategy_id=?", (strategy_id,)
        ).fetchone()
        if existing:
            set_clause = ", ".join(f"{k}=?" for k in fields)
            vals = list(fields.values()) + [now, strategy_id]
            conn.execute(
                f"UPDATE strategy_lifecycle SET {set_clause}, updated_at=? WHERE strategy_id=?", vals
            )
        else:
            fields.setdefault("status", "research")
            fields.setdefault("approval_state", "pending")
            fields.setdefault("allocation_pct", 0.0)
            fields.setdefault("risk_budget_daily", 0.0)
            fields.setdefault("max_drawdown_pct", 0.15)
            fields.setdefault("min_sharpe", 0.50)
            fields.setdefault("max_consecutive_losses", 10)
            cols = ["strategy_id"] + list(fields.keys()) + ["created_at", "updated_at"]
            vals = [strategy_id] + list(fields.values()) + [now, now]
            placeholders = ", ".join("?" * len(cols))
            conn.execute(
                f"INSERT INTO strategy_lifecycle ({', '.join(cols)}) VALUES ({placeholders})", vals
            )


def get_lifecycle(strategy_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM strategy_lifecycle WHERE strategy_id=?", (strategy_id,)
        ).fetchone()
    return dict(row) if row else None


def get_all_lifecycles(status: str | None = None) -> list[dict]:
    with _connect() as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM strategy_lifecycle WHERE status=?", (status,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM strategy_lifecycle").fetchall()
    return [dict(r) for r in rows]


def save_strategy_pnl(strategy_id: str, date: str, pnl: float, pnl_pct: float,
                      nav: float, num_trades: int = 0) -> None:
    with _connect() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO strategy_daily_pnl
               (strategy_id, date, pnl, pnl_pct, nav, num_trades)
               VALUES(?,?,?,?,?,?)""",
            (strategy_id, date, pnl, pnl_pct, nav, num_trades),
        )


def get_strategy_pnl(strategy_id: str, days: int = 90) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM strategy_daily_pnl WHERE strategy_id=? ORDER BY date DESC LIMIT ?",
            (strategy_id, days),
        ).fetchall()
    return [dict(r) for r in rows]


# ── Kill switch ───────────────────────────────────────────────────────────────

def log_kill_switch(switch_type: str, action: str, reason: str = "",
                    strategy_id: str | None = None, activated_by: str = "system") -> str:
    kid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT INTO kill_switch_log(id,switch_type,strategy_id,action,reason,activated_by,activated_at)
               VALUES(?,?,?,?,?,?,?)""",
            (kid, switch_type, strategy_id, action, reason, activated_by,
             datetime.utcnow().isoformat()),
        )
    return kid


def get_active_kill_switches() -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            """SELECT switch_type, strategy_id, MAX(activated_at) as activated_at, action
               FROM kill_switch_log
               GROUP BY switch_type, strategy_id
               HAVING action = 'activate'"""
        ).fetchall()
    return [dict(r) for r in rows]


# ── Loss limit events ─────────────────────────────────────────────────────────

def save_loss_limit_event(limit_type: str, limit_pct: float, actual_pct: float,
                          action: str) -> str:
    eid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT INTO loss_limit_events(id,triggered_at,limit_type,limit_pct,actual_pct,action)
               VALUES(?,?,?,?,?,?)""",
            (eid, datetime.utcnow().isoformat(), limit_type, limit_pct, actual_pct, action),
        )
    return eid


# ── Paper trading runs ────────────────────────────────────────────────────────

def create_paper_run(strategy_id: str, starting_capital: float) -> str:
    rid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT INTO paper_trading_runs
               (id,strategy_id,start_date,starting_capital,status,created_at)
               VALUES(?,?,?,?,?,?)""",
            (rid, strategy_id, datetime.utcnow().date().isoformat(),
             starting_capital, "running", datetime.utcnow().isoformat()),
        )
    return rid


def complete_paper_run(run_id: str, ending_capital: float, metrics: dict,
                       decision: str, rejection_reason: str = "") -> None:
    with _connect() as conn:
        conn.execute(
            """UPDATE paper_trading_runs
               SET end_date=?, ending_capital=?, metrics=?, status='completed',
                   promotion_decision=?, rejection_reason=?
               WHERE id=?""",
            (datetime.utcnow().date().isoformat(), ending_capital,
             json.dumps(metrics), decision, rejection_reason, run_id),
        )


# ── Attribution reports ───────────────────────────────────────────────────────

def save_attribution_report(period_start: str, period_end: str, period_type: str,
                            strategy_attr: dict, sector_attr: dict, asset_attr: dict,
                            total_pnl: float, total_return_pct: float) -> str:
    rid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT INTO attribution_reports
               (id,period_start,period_end,period_type,strategy_attribution,
                sector_attribution,asset_attribution,total_pnl,total_return_pct,created_at)
               VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (rid, period_start, period_end, period_type,
             json.dumps(strategy_attr), json.dumps(sector_attr), json.dumps(asset_attr),
             total_pnl, total_return_pct, datetime.utcnow().isoformat()),
        )
    return rid


def get_attribution_reports(period_type: str = "monthly", limit: int = 12) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM attribution_reports WHERE period_type=? ORDER BY period_end DESC LIMIT ?",
            (period_type, limit),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


# ── ML model versions ─────────────────────────────────────────────────────────

def save_model_version(model_name: str, version: int, train_start: str, train_end: str,
                       val_auc: float, feature_importance: dict) -> str:
    mid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            "UPDATE ml_model_versions SET status='retired' WHERE model_name=? AND status='active'",
            (model_name,),
        )
        conn.execute(
            """INSERT INTO ml_model_versions
               (id,model_name,version,train_start,train_end,val_auc,feature_importance,status,created_at)
               VALUES(?,?,?,?,?,?,?,?,?)""",
            (mid, model_name, version, train_start, train_end, val_auc,
             json.dumps(feature_importance), "active", datetime.utcnow().isoformat()),
        )
    return mid


def update_model_drift(model_id: str, drift_score: float) -> None:
    with _connect() as conn:
        status = "degraded" if drift_score > 0.25 else "active"
        conn.execute(
            "UPDATE ml_model_versions SET drift_score=?, last_drift_check=?, status=? WHERE id=?",
            (drift_score, datetime.utcnow().isoformat(), status, model_id),
        )


def get_active_model(model_name: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM ml_model_versions WHERE model_name=? AND status='active'",
            (model_name,),
        ).fetchone()
    return dict(row) if row else None


# ── Alpha validation reports ──────────────────────────────────────────────────

def save_alpha_report(strategy_id: str, p_value: float, sharpe_ci: tuple,
                      ir: float, rolling_trend: float, regime_bull: float,
                      regime_bear: float, cusum_alert: bool,
                      recommendation: str, full_report: dict) -> str:
    rid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT INTO alpha_validation_reports
               (id,strategy_id,validated_at,p_value,sharpe_ci_low,sharpe_ci_high,
                information_ratio,rolling_sharpe_trend,regime_bull_sharpe,regime_bear_sharpe,
                cusum_alert,recommendation,report_json)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (rid, strategy_id, datetime.utcnow().isoformat(),
             p_value, sharpe_ci[0], sharpe_ci[1],
             ir, rolling_trend, regime_bull, regime_bear,
             int(cusum_alert), recommendation, json.dumps(full_report)),
        )
    return rid


# ── Paper trading sessions ────────────────────────────────────────────────────

def create_paper_session(name: str, strategy_name: str, universe: list[str],
                         starting_capital: float = 1000.0, currency: str = "AUD",
                         commission_rate: float = 0.001) -> str:
    sid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT INTO paper_sessions
               (id, name, strategy_name, universe, starting_capital, currency,
                commission_rate, status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?)""",
            (sid, name, strategy_name, json.dumps(universe), starting_capital,
             currency, commission_rate, datetime.utcnow().isoformat()),
        )
    return sid


def get_paper_session(session_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM paper_sessions WHERE id=?", (session_id,)
        ).fetchone()
    return _row_to_dict(row) if row else None


def list_paper_sessions(status: str | None = None) -> list[dict]:
    with _connect() as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM paper_sessions WHERE status=? ORDER BY created_at DESC",
                (status,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM paper_sessions ORDER BY created_at DESC"
            ).fetchall()
    return [_row_to_dict(r) for r in rows]


def close_paper_session(session_id: str) -> None:
    with _connect() as conn:
        conn.execute(
            "UPDATE paper_sessions SET status='closed', closed_at=? WHERE id=?",
            (datetime.utcnow().isoformat(), session_id),
        )


def upsert_paper_position(session_id: str, symbol: str, shares: float,
                          avg_cost: float, opened_at: str) -> None:
    with _connect() as conn:
        if shares < 1e-6:
            conn.execute(
                "DELETE FROM paper_positions WHERE session_id=? AND symbol=?",
                (session_id, symbol),
            )
        else:
            conn.execute(
                """INSERT OR REPLACE INTO paper_positions
                   (session_id, symbol, shares, avg_cost, opened_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (session_id, symbol, shares, avg_cost, opened_at),
            )


def get_paper_positions(session_id: str) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM paper_positions WHERE session_id=?", (session_id,)
        ).fetchall()
    return [dict(r) for r in rows]


def log_paper_trade(session_id: str, symbol: str, action: str, shares: float,
                    price: float, commission: float, pnl: float | None = None,
                    reason: str = "") -> str:
    tid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT INTO paper_trades_log
               (id, session_id, symbol, action, shares, price, commission, pnl,
                reason, executed_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (tid, session_id, symbol, action, shares, price, commission, pnl,
             reason, datetime.utcnow().isoformat()),
        )
    return tid


def get_paper_trades(session_id: str, limit: int = 500) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            """SELECT * FROM paper_trades_log WHERE session_id=?
               ORDER BY executed_at DESC LIMIT ?""",
            (session_id, limit),
        ).fetchall()
    return [dict(r) for r in rows]


# ── Strategy lifecycle history ────────────────────────────────────────────────

def log_lifecycle_transition(strategy_id: str, from_status: str, to_status: str,
                              reason: str = "", by: str = "system") -> None:
    tid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT INTO strategy_lifecycle_history
               (id, strategy_id, from_status, to_status, reason, transitioned_by, transitioned_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (tid, strategy_id, from_status, to_status, reason, by,
             datetime.utcnow().isoformat()),
        )


def get_recent_transitions(strategy_id: str | None = None, limit: int = 20) -> list[dict]:
    with _connect() as conn:
        if strategy_id:
            rows = conn.execute(
                """SELECT h.*, s.name AS strategy_name
                   FROM strategy_lifecycle_history h
                   LEFT JOIN strategies s ON s.id = h.strategy_id
                   WHERE h.strategy_id = ? ORDER BY h.transitioned_at DESC LIMIT ?""",
                (strategy_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT h.*, s.name AS strategy_name
                   FROM strategy_lifecycle_history h
                   LEFT JOIN strategies s ON s.id = h.strategy_id
                   ORDER BY h.transitioned_at DESC LIMIT ?""",
                (limit,),
            ).fetchall()
    return [dict(r) for r in rows]


def update_strategy_status(strategy_id: str, status: str) -> None:
    with _connect() as conn:
        conn.execute("UPDATE strategies SET status=? WHERE id=?", (status, strategy_id))


def save_paper_equity(session_id: str, date: str, equity: float, cash: float,
                      num_positions: int, unrealized_pnl: float,
                      realized_pnl: float) -> None:
    with _connect() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO paper_equity_history
               (session_id, date, equity, cash, num_positions,
                unrealized_pnl, realized_pnl)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (session_id, date, equity, cash, num_positions,
             unrealized_pnl, realized_pnl),
        )


def get_paper_equity_history(session_id: str, days: int = 365) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            """SELECT * FROM paper_equity_history WHERE session_id=?
               ORDER BY date ASC LIMIT ?""",
            (session_id, days),
        ).fetchall()
    return [dict(r) for r in rows]


# ── Scanner ────────────────────────────────────────────────────────────────────

def create_scanner_run(universe_name: str, top_n: int,
                       num_symbols_scanned: int) -> str:
    rid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT INTO scanner_runs
               (id, universe_name, top_n, num_symbols_scanned, run_at)
               VALUES (?, ?, ?, ?, ?)""",
            (rid, universe_name, top_n, num_symbols_scanned,
             datetime.utcnow().isoformat()),
        )
    return rid


def save_scanner_rankings(run_id: str, rankings: list[dict]) -> None:
    with _connect() as conn:
        conn.executemany(
            """INSERT OR REPLACE INTO scanner_rankings
               (run_id, rank, symbol, score, momentum_score, rs_score,
                trend_score, vol_score, liquidity_score, reason)
               VALUES (:run_id, :rank, :symbol, :score, :momentum_score,
                       :rs_score, :trend_score, :vol_score, :liquidity_score,
                       :reason)""",
            [{**r, "run_id": run_id} for r in rankings],
        )


def get_latest_scanner_run() -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM scanner_runs ORDER BY run_at DESC LIMIT 1"
        ).fetchone()
    return dict(row) if row else None


def get_scanner_rankings(run_id: str) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM scanner_rankings WHERE run_id=? ORDER BY rank",
            (run_id,),
        ).fetchall()
    return [dict(r) for r in rows]


# ── Alpha Generator ───────────────────────────────────────────────────────────

def create_alpha_job(universe: str, n_alphas: int, params: dict) -> str:
    jid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT INTO alpha_gen_jobs
               (id, status, universe, n_alphas, started_at, params)
               VALUES (?, 'running', ?, ?, ?, ?)""",
            (jid, universe, n_alphas, datetime.utcnow().isoformat(), json.dumps(params)),
        )
    return jid


def update_alpha_job(job_id: str, **fields) -> None:
    if not fields:
        return
    with _connect() as conn:
        set_clause = ", ".join(f"{k}=?" for k in fields)
        conn.execute(
            f"UPDATE alpha_gen_jobs SET {set_clause} WHERE id=?",
            list(fields.values()) + [job_id],
        )


def get_alpha_job(job_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM alpha_gen_jobs WHERE id=?", (job_id,)).fetchone()
    return dict(row) if row else None


def save_alpha_candidate(job_id: str | None, formula_str: str, complexity: int, depth: int,
                         universe: str, quality_score: float | None = None,
                         warnings: list[str] | None = None, error: str | None = None) -> str:
    aid = str(uuid.uuid4())
    with _connect() as conn:
        try:
            conn.execute(
                """INSERT INTO alpha_candidates
                   (id, job_id, formula_str, complexity, depth, universe, quality_score,
                    warnings, error, generated_at, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (aid, job_id, formula_str, complexity, depth, universe, quality_score,
                 json.dumps(warnings or []), error, datetime.utcnow().isoformat(),
                 "backtested" if quality_score is not None else "generated"),
            )
        except Exception:
            # Formula already exists — return existing id
            row = conn.execute(
                "SELECT id FROM alpha_candidates WHERE formula_str=? AND universe=?",
                (formula_str, universe),
            ).fetchone()
            return row["id"] if row else aid
    return aid


def save_alpha_backtest(alpha_id: str, result_dict: dict) -> None:
    m = result_dict.get("metrics", {})
    is_m = result_dict.get("is_metrics", {})
    oos_m = result_dict.get("oos_metrics", {})
    with _connect() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO alpha_backtest_results
               (alpha_id, cagr, sharpe_ratio, sortino_ratio, max_drawdown_pct,
                win_rate, annual_volatility, avg_turnover, annual_turnover,
                stability_score, total_return, n_rebalances, n_days,
                equity_curve, dates, yearly_returns, monthly_returns,
                is_sharpe, oos_sharpe, is_cagr, oos_cagr, top_holdings,
                top_n, rebalance_freq)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (alpha_id,
             m.get("cagr"), m.get("sharpe_ratio"), m.get("sortino_ratio"),
             m.get("max_drawdown_pct"), m.get("win_rate"), m.get("annual_volatility"),
             m.get("avg_turnover"), m.get("annual_turnover"), m.get("stability_score"),
             m.get("total_return"), m.get("n_rebalances"), m.get("n_days"),
             json.dumps(result_dict.get("equity_curve", [])),
             json.dumps(result_dict.get("dates", [])),
             json.dumps(result_dict.get("yearly_returns", {})),
             json.dumps(result_dict.get("monthly_returns", {})),
             is_m.get("sharpe_ratio"), oos_m.get("sharpe_ratio"),
             is_m.get("cagr"), oos_m.get("cagr"),
             json.dumps(result_dict.get("top_holdings", [])),
             result_dict.get("top_n", 10),
             result_dict.get("rebalance_freq", "W")),
        )
        conn.execute(
            "UPDATE alpha_candidates SET status='backtested', backtested_at=? WHERE id=?",
            (datetime.utcnow().isoformat(), alpha_id),
        )


def get_alpha_candidates(universe: str | None = None, status: str | None = None,
                         limit: int = 200) -> list[dict]:
    with _connect() as conn:
        conditions, params = [], []
        if universe:
            conditions.append("c.universe=?"); params.append(universe)
        if status:
            conditions.append("c.status=?"); params.append(status)
        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        rows = conn.execute(
            f"""SELECT c.*, b.cagr, b.sharpe_ratio, b.sortino_ratio, b.max_drawdown_pct,
                       b.win_rate, b.annual_volatility, b.annual_turnover,
                       b.stability_score, b.is_sharpe, b.oos_sharpe, b.is_cagr, b.oos_cagr,
                       b.n_rebalances, b.top_n, b.rebalance_freq
                FROM alpha_candidates c
                LEFT JOIN alpha_backtest_results b ON b.alpha_id = c.id
                {where}
                ORDER BY c.quality_score DESC NULLS LAST
                LIMIT ?""",
            params + [limit],
        ).fetchall()
    return [dict(r) for r in rows]


def get_alpha_candidate(alpha_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            """SELECT c.*, b.*
               FROM alpha_candidates c
               LEFT JOIN alpha_backtest_results b ON b.alpha_id = c.id
               WHERE c.id=?""",
            (alpha_id,),
        ).fetchone()
    if not row:
        return None
    d = dict(row)
    for k in ("equity_curve", "dates", "yearly_returns", "monthly_returns", "top_holdings"):
        if isinstance(d.get(k), str):
            try:
                d[k] = json.loads(d[k])
            except Exception:
                pass
    return d


def update_alpha_status(alpha_id: str, status: str) -> None:
    with _connect() as conn:
        conn.execute(
            "UPDATE alpha_candidates SET status=? WHERE id=?", (status, alpha_id)
        )


def get_alpha_formula_strings(universe: str) -> list[str]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT formula_str FROM alpha_candidates WHERE universe=?", (universe,)
        ).fetchall()
    return [r["formula_str"] for r in rows]


def _row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    for key, val in d.items():
        if isinstance(val, str) and val.startswith(("{", "[")):
            try:
                d[key] = json.loads(val)
            except json.JSONDecodeError:
                pass
    return d
