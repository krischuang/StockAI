"""SQLite persistence layer for all platform state."""

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import timedelta

from .timeutils import now_syd, now_syd_iso, today_syd, parse_syd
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
        _upgrade_schema_p2(conn)
        _upgrade_schema_p1(conn)
        _upgrade_schema_p3(conn)
        _upgrade_schema_ibkr(conn)
        _upgrade_schema_ibkr_v2(conn)
        _upgrade_schema_sd(conn)
        _upgrade_schema_sd_v2(conn)
        _upgrade_schema_sd_v3(conn)
        _upgrade_schema_sd_v4(conn)
        _upgrade_schema_pt(conn)
        _upgrade_schema_pt_v1(conn)
        _upgrade_schema_pt_v2(conn)
        _upgrade_schema_pt_v3(conn)
        _upgrade_schema_autonomous_os(conn)
        _upgrade_schema_autonomous_os_v2(conn)
        _upgrade_schema_autonomous_os_v3(conn)
        _upgrade_schema_autonomous_os_v4(conn)
        _upgrade_schema_hygiene_v1(conn)
        _upgrade_schema_ibkr_paper_v1(conn)
        _upgrade_schema_profitability_v1(conn)
        _upgrade_schema_portfolio_risk_v1(conn)
        _upgrade_schema_alpha_gen_v1(conn)
        _upgrade_schema_governance_v1(conn)
        _upgrade_schema_ibkr_oms_v1(conn)
        _upgrade_schema_ibkr_gateway_health_v1(conn)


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
    """No-op — this used to create strategy_lifecycle_history, which was
    superseded by lifecycle_transitions (see _upgrade_schema_p3) before any
    live code path ever wrote to it. Kept as a no-op rather than removed so
    the init() registration list doesn't need to change.
    """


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
            (sid, name, strategy_type, json.dumps(parameters), now_syd_iso(), status),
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
            (rid, strategy_id, now_syd_iso(), data_start, data_end,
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
            (rid, strategy_id, now_syd_iso(),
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
            (sid, now_syd_iso(), symbol, strategy_id,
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
            (tid, now_syd_iso(), symbol, side, quantity, price,
             commission, slippage, pnl, strategy_id, signal_id, broker),
        )
    cache.delete_pattern("trades:*")
    return tid


# ── Helpers ───────────────────────────────────────────────────────────────────

def _upgrade_schema(conn: sqlite3.Connection) -> None:
    """Additive migrations — safe to run on every startup."""
    conn.executescript("""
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
             now_syd_iso()),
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
            (eid, now_syd_iso(), limit_type, limit_pct, actual_pct, action),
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
            (rid, strategy_id, today_syd().isoformat(),
             starting_capital, "running", now_syd_iso()),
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
            (today_syd().isoformat(), ending_capital,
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
             total_pnl, total_return_pct, now_syd_iso()),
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
             json.dumps(feature_importance), "active", now_syd_iso()),
        )
    return mid


def update_model_drift(model_id: str, drift_score: float) -> None:
    with _connect() as conn:
        status = "degraded" if drift_score > 0.25 else "active"
        conn.execute(
            "UPDATE ml_model_versions SET drift_score=?, last_drift_check=?, status=? WHERE id=?",
            (drift_score, now_syd_iso(), status, model_id),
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
            (rid, strategy_id, now_syd_iso(),
             p_value, sharpe_ci[0], sharpe_ci[1],
             ir, rolling_trend, regime_bull, regime_bear,
             int(cusum_alert), recommendation, json.dumps(full_report)),
        )
    return rid


# ── Paper trading sessions ────────────────────────────────────────────────────

def create_manual_paper_session(name: str, strategy_name: str, universe: list[str],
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
             currency, commission_rate, now_syd_iso()),
        )
    return sid


def get_manual_paper_session(session_id: str) -> dict | None:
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
            (now_syd_iso(), session_id),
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
             reason, now_syd_iso()),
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
# log_lifecycle_transition() lives further down (Phase 3 section) writing to
# the canonical `lifecycle_transitions` table — this used to be a second,
# dead definition writing to an unread table. get_recent_transitions() below
# was still querying that dead table (real bug: the Dashboard's "Recent
# Transitions" panel was always empty), so it's fixed to read from
# lifecycle_transitions instead, with a name lookup across both the manual
# `strategies` table and autonomous `strategy_candidates`.

def get_recent_transitions(strategy_id: str | None = None, limit: int = 20) -> list[dict]:
    where = "WHERE h.strategy_id = ?" if strategy_id else ""
    params: list = [strategy_id] if strategy_id else []
    with _connect() as conn:
        rows = conn.execute(
            f"""SELECT CAST(h.id AS TEXT) AS id, h.strategy_id, h.from_status, h.to_status,
                       h.reason, h.triggered_by AS transitioned_by, h.occurred_at AS transitioned_at,
                       COALESCE(s.name, sc.name) AS strategy_name
                FROM lifecycle_transitions h
                LEFT JOIN strategies s ON s.id = h.strategy_id
                LEFT JOIN strategy_candidates sc ON sc.id = h.strategy_id
                {where}
                ORDER BY h.occurred_at DESC LIMIT ?""",
            params + [limit],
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
             now_syd_iso()),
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
            (jid, universe, n_alphas, now_syd_iso(), json.dumps(params)),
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


def get_latest_alpha_job() -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM alpha_gen_jobs ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
    return dict(row) if row else None


def list_alpha_jobs(limit: int = 20) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM alpha_gen_jobs ORDER BY started_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def save_alpha_candidate(job_id: str | None, formula_str: str, complexity: int, depth: int,
                         universe: str, quality_score: float | None = None,
                         warnings: list[str] | None = None, error: str | None = None,
                         stages: list[dict] | None = None) -> str:
    aid = str(uuid.uuid4())
    with _connect() as conn:
        try:
            conn.execute(
                """INSERT INTO alpha_candidates
                   (id, job_id, formula_str, complexity, depth, universe, quality_score,
                    warnings, error, generated_at, status, stages)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (aid, job_id, formula_str, complexity, depth, universe, quality_score,
                 json.dumps(warnings or []), error, now_syd_iso(),
                 "backtested" if quality_score is not None else "generated",
                 json.dumps(stages) if stages is not None else None),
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
            (now_syd_iso(), alpha_id),
        )


def get_alpha_backtest_result(alpha_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM alpha_backtest_results WHERE alpha_id = ?", (alpha_id,)
        ).fetchone()
        return _row_to_dict(row) if row else None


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
        if status == "promoted":
            conn.execute(
                "UPDATE alpha_candidates SET status=?, promoted_at=? WHERE id=?",
                (status, now_syd_iso(), alpha_id),
            )
        else:
            conn.execute(
                "UPDATE alpha_candidates SET status=? WHERE id=?", (status, alpha_id)
            )


def get_alpha_formula_strings(universe: str) -> list[str]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT formula_str FROM alpha_candidates WHERE universe=?", (universe,)
        ).fetchall()
    return [r["formula_str"] for r in rows]


# ── Phase 2 schema upgrade ────────────────────────────────────────────────────

def _upgrade_schema_p2(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS discovery_jobs (
            id              TEXT PRIMARY KEY,
            status          TEXT NOT NULL DEFAULT 'running',
            universe        TEXT NOT NULL,
            n_target        INTEGER NOT NULL,
            n_generated     INTEGER NOT NULL DEFAULT 0,
            n_accepted      INTEGER NOT NULL DEFAULT 0,
            started_at      TEXT NOT NULL,
            completed_at    TEXT,
            error           TEXT
        );

        CREATE TABLE IF NOT EXISTS regime_snapshots (
            id              TEXT PRIMARY KEY,
            detected_at     TEXT NOT NULL,
            regime          TEXT NOT NULL,
            confidence      REAL NOT NULL,
            method          TEXT NOT NULL DEFAULT 'rule_based',
            features        TEXT,
            history         TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_regime_detected ON regime_snapshots(detected_at);

        CREATE TABLE IF NOT EXISTS research_reports (
            id              TEXT PRIMARY KEY,
            cycle_id        TEXT NOT NULL,
            generated_at    TEXT NOT NULL,
            summary         TEXT NOT NULL,
            top_new_alphas  TEXT NOT NULL,
            worst_alphas    TEXT NOT NULL,
            regime_analysis TEXT NOT NULL,
            portfolio_impact TEXT NOT NULL,
            risk_summary    TEXT NOT NULL,
            recommendations TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_reports_generated ON research_reports(generated_at);

        CREATE TABLE IF NOT EXISTS alpha_decay_signals (
            id              TEXT PRIMARY KEY,
            alpha_id        TEXT NOT NULL,
            signal_type     TEXT NOT NULL,
            severity        TEXT NOT NULL,
            metric_name     TEXT NOT NULL,
            current_value   REAL NOT NULL,
            threshold       REAL NOT NULL,
            recommendation  TEXT NOT NULL,
            detected_at     TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_decay_alpha ON alpha_decay_signals(alpha_id, detected_at);

        CREATE TABLE IF NOT EXISTS regime_wfo_results (
            id              TEXT PRIMARY KEY,
            alpha_id        TEXT NOT NULL,
            validated_at    TEXT NOT NULL,
            stability_score REAL NOT NULL,
            consistency_score REAL NOT NULL,
            robustness_score  REAL NOT NULL,
            passed          INTEGER NOT NULL DEFAULT 0,
            rejection_reasons TEXT NOT NULL,
            per_regime      TEXT NOT NULL,
            regime_type_summary TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_rwfo_alpha ON regime_wfo_results(alpha_id);
    """)


# ── Phase 2 DB functions ──────────────────────────────────────────────────────

def save_discovery_job(job_id: str, status: str, universe: list, n_target: int) -> None:
    with _connect() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO discovery_jobs
               (id, status, universe, n_target, started_at)
               VALUES (?, ?, ?, ?, ?)""",
            (job_id, status, json.dumps(universe), n_target,
             now_syd_iso()),
        )


def update_discovery_job(job_id: str, status: str, n_generated: int,
                         n_accepted: int, completed_at: str,
                         error: str = "") -> None:
    with _connect() as conn:
        conn.execute(
            """UPDATE discovery_jobs
               SET status=?, n_generated=?, n_accepted=?, completed_at=?, error=?
               WHERE id=?""",
            (status, n_generated, n_accepted, completed_at, error or None, job_id),
        )


def get_discovery_jobs(limit: int = 20) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM discovery_jobs ORDER BY started_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def insert_alpha_candidate(
    alpha_id: str, job_id: str | None, formula_str: str,
    complexity: int, depth: int, universe: str,
    status: str, quality_score: float,
    warnings: list[str], error: str,
) -> None:
    """Insert an alpha candidate with a pre-assigned ID."""
    with _connect() as conn:
        try:
            conn.execute(
                """INSERT INTO alpha_candidates
                   (id, job_id, formula_str, complexity, depth, universe,
                    status, quality_score, warnings, error, generated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (alpha_id, job_id, formula_str, complexity, depth, universe,
                 status, quality_score, json.dumps(warnings),
                 error or None, now_syd_iso()),
            )
        except Exception:
            pass  # duplicate formula — ignore


def save_alpha_backtest_result(
    alpha_id: str,
    metrics: dict, is_metrics: dict, oos_metrics: dict,
    equity_curve: list, dates: list,
    yearly_returns: dict, monthly_returns: dict,
    top_holdings: list, top_n: int, rebalance_freq: str,
) -> None:
    with _connect() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO alpha_backtest_results
               (alpha_id, cagr, sharpe_ratio, sortino_ratio, max_drawdown_pct,
                win_rate, annual_volatility, avg_turnover, annual_turnover,
                stability_score, total_return, n_rebalances, n_days,
                equity_curve, dates, yearly_returns, monthly_returns,
                is_sharpe, oos_sharpe, is_cagr, oos_cagr,
                top_holdings, top_n, rebalance_freq)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (alpha_id,
             metrics.get("cagr"), metrics.get("sharpe_ratio"),
             metrics.get("sortino_ratio"), metrics.get("max_drawdown_pct"),
             metrics.get("win_rate"), metrics.get("annual_volatility"),
             metrics.get("avg_turnover"), metrics.get("annual_turnover"),
             metrics.get("stability_score"), metrics.get("total_return"),
             metrics.get("n_rebalances"), metrics.get("n_days"),
             json.dumps(equity_curve), json.dumps(dates),
             json.dumps(yearly_returns), json.dumps(monthly_returns),
             is_metrics.get("sharpe_ratio"), oos_metrics.get("sharpe_ratio"),
             is_metrics.get("cagr"), oos_metrics.get("cagr"),
             json.dumps(top_holdings), top_n, rebalance_freq),
        )
        conn.execute(
            "UPDATE alpha_candidates SET status=?, quality_score=?, backtested_at=? WHERE id=?",
            (status if (status := "accepted") else "backtested",
             metrics.get("sharpe_ratio", 0), now_syd_iso(), alpha_id),
        )


def get_alpha_candidates_with_results(
    statuses: list[str] | None = None,
    limit: int = 500,
) -> list[dict]:
    with _connect() as conn:
        where = ""
        params: list = []
        if statuses:
            placeholders = ",".join("?" * len(statuses))
            where = f"WHERE c.status IN ({placeholders})"
            params = list(statuses)
        rows = conn.execute(
            f"""SELECT c.*, b.cagr, b.sharpe_ratio, b.sortino_ratio,
                       b.max_drawdown_pct, b.win_rate, b.stability_score,
                       b.is_sharpe, b.oos_sharpe, b.equity_curve, b.n_days
                FROM alpha_candidates c
                LEFT JOIN alpha_backtest_results b ON b.alpha_id = c.id
                {where}
                ORDER BY c.quality_score DESC NULLS LAST
                LIMIT ?""",
            params + [limit],
        ).fetchall()
    result = []
    for r in rows:
        d = dict(r)
        if isinstance(d.get("equity_curve"), str):
            try:
                d["equity_curve"] = json.loads(d["equity_curve"])
            except Exception:
                d["equity_curve"] = []
        d["backtest_results"] = {
            "sharpe_ratio": d.get("sharpe_ratio"),
            "is_sharpe": d.get("is_sharpe"),
            "oos_sharpe": d.get("oos_sharpe"),
            "equity_curve": d.get("equity_curve", []),
        }
        result.append(d)
    return result


def save_regime_snapshot(regime: str, confidence: float,
                          method: str, features: dict, history: list) -> str:
    rid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT INTO regime_snapshots
               (id, detected_at, regime, confidence, method, features, history)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (rid, now_syd_iso(), regime, confidence, method,
             json.dumps(features), json.dumps(history)),
        )
    return rid


def get_latest_regime() -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM regime_snapshots ORDER BY detected_at DESC LIMIT 1"
        ).fetchone()
    return _row_to_dict(row) if row else None


def get_regime_history(days: int = 30) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM regime_snapshots ORDER BY detected_at DESC LIMIT ?", (days,)
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def save_research_report(report: dict) -> None:
    with _connect() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO research_reports
               (id, cycle_id, generated_at, summary, top_new_alphas, worst_alphas,
                regime_analysis, portfolio_impact, risk_summary, recommendations)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (report["report_id"], report["cycle_id"], report["generated_at"],
             json.dumps(report["summary"]),
             json.dumps(report["top_new_alphas"]),
             json.dumps(report["worst_alphas"]),
             json.dumps(report["regime_analysis"]),
             json.dumps(report["portfolio_impact"]),
             json.dumps(report["risk_summary"]),
             json.dumps(report["recommendations"])),
        )


def get_research_reports(limit: int = 20) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM research_reports ORDER BY generated_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def save_regime_wfo_result(alpha_id: str, result: dict) -> str:
    rid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT INTO regime_wfo_results
               (id, alpha_id, validated_at, stability_score, consistency_score,
                robustness_score, passed, rejection_reasons, per_regime,
                regime_type_summary)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (rid, alpha_id, now_syd_iso(),
             result.get("stability_score", 0),
             result.get("regime_consistency_score", 0),
             result.get("robustness_score", 0),
             int(result.get("passed", False)),
             json.dumps(result.get("rejection_reasons", [])),
             json.dumps(result.get("per_regime", {})),
             json.dumps(result.get("regime_type_summary", {}))),
        )
    return rid


def _row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    for key, val in d.items():
        if isinstance(val, str) and val.startswith(("{", "[")):
            try:
                d[key] = json.loads(val)
            except json.JSONDecodeError:
                pass
    return d


# ── Phase 1 schema ────────────────────────────────────────────────────────────

def _upgrade_schema_p1(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        -- Shadow trading sessions
        CREATE TABLE IF NOT EXISTS shadow_sessions (
            session_id          TEXT PRIMARY KEY,
            strategy_id         TEXT NOT NULL,
            strategy_name       TEXT NOT NULL,
            universe            TEXT NOT NULL,
            starting_capital    REAL NOT NULL,
            commission_rate     REAL NOT NULL DEFAULT 0.001,
            slippage_pct        REAL NOT NULL DEFAULT 0.001,
            status              TEXT NOT NULL DEFAULT 'active',
            created_at          TEXT NOT NULL,
            closed_at           TEXT,
            close_reason        TEXT,
            metrics             TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_shadow_sessions_strategy
            ON shadow_sessions(strategy_id);

        -- Orders generated during shadow sessions
        CREATE TABLE IF NOT EXISTS shadow_orders (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id      TEXT NOT NULL,
            order_id        TEXT NOT NULL UNIQUE,
            symbol          TEXT NOT NULL,
            side            TEXT NOT NULL,
            order_type      TEXT NOT NULL,
            quantity        REAL NOT NULL,
            limit_price     REAL,
            stop_price      REAL,
            status          TEXT NOT NULL,
            filled_quantity REAL NOT NULL DEFAULT 0,
            avg_fill_price  REAL,
            commission      REAL NOT NULL DEFAULT 0,
            submitted_at    TEXT NOT NULL,
            filled_at       TEXT,
            notes           TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_shadow_orders_session
            ON shadow_orders(session_id);

        -- Fill events (one row per fill)
        CREATE TABLE IF NOT EXISTS shadow_fills (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id      TEXT NOT NULL,
            order_id        TEXT NOT NULL,
            symbol          TEXT NOT NULL,
            side            TEXT NOT NULL,
            quantity        REAL NOT NULL,
            fill_price      REAL NOT NULL,
            commission      REAL NOT NULL DEFAULT 0,
            realised_pnl    REAL NOT NULL DEFAULT 0,
            filled_at       TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_shadow_fills_session
            ON shadow_fills(session_id);

        -- Daily position snapshots per session
        CREATE TABLE IF NOT EXISTS shadow_positions (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id      TEXT NOT NULL,
            symbol          TEXT NOT NULL,
            quantity        REAL NOT NULL,
            avg_cost        REAL NOT NULL,
            market_value    REAL NOT NULL,
            unrealised_pnl  REAL NOT NULL DEFAULT 0,
            updated_at      TEXT NOT NULL,
            UNIQUE(session_id, symbol)
        );
        CREATE INDEX IF NOT EXISTS idx_shadow_positions_session
            ON shadow_positions(session_id);

        -- Daily PnL/equity snapshots
        CREATE TABLE IF NOT EXISTS shadow_pnl_snapshots (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id      TEXT NOT NULL,
            date            TEXT NOT NULL,
            equity          REAL NOT NULL,
            cash            REAL NOT NULL,
            num_positions   INTEGER NOT NULL DEFAULT 0,
            realised_pnl    REAL NOT NULL DEFAULT 0,
            unrealised_pnl  REAL NOT NULL DEFAULT 0,
            total_pnl       REAL NOT NULL DEFAULT 0,
            trades_today    INTEGER NOT NULL DEFAULT 0,
            UNIQUE(session_id, date)
        );
        CREATE INDEX IF NOT EXISTS idx_shadow_pnl_session
            ON shadow_pnl_snapshots(session_id, date);

        -- Safety guardrail violations
        CREATE TABLE IF NOT EXISTS safety_violations (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol          TEXT NOT NULL,
            side            TEXT NOT NULL,
            quantity        REAL NOT NULL,
            price           REAL NOT NULL,
            order_value     REAL NOT NULL,
            strategy_id     TEXT NOT NULL DEFAULT '',
            mode            TEXT NOT NULL DEFAULT 'live',
            violations      TEXT NOT NULL,
            rejected_at     TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_safety_violations_symbol
            ON safety_violations(symbol, rejected_at);

        -- Kill switch state (single-row table)
        CREATE TABLE IF NOT EXISTS kill_switch_state (
            id          INTEGER PRIMARY KEY DEFAULT 1,
            enabled     INTEGER NOT NULL DEFAULT 0,
            reason      TEXT NOT NULL DEFAULT '',
            changed_by  TEXT NOT NULL DEFAULT 'system',
            changed_at  TEXT NOT NULL
        );

        -- Live readiness stage log
        CREATE TABLE IF NOT EXISTS live_readiness_stages (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            strategy_id     TEXT NOT NULL,
            stage           TEXT NOT NULL,
            status          TEXT NOT NULL,
            score           REAL,
            details         TEXT,
            evaluated_at    TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_readiness_strategy
            ON live_readiness_stages(strategy_id, stage);

        -- Full readiness report snapshots
        CREATE TABLE IF NOT EXISTS readiness_reports (
            id              TEXT PRIMARY KEY,
            strategy_id     TEXT NOT NULL,
            generated_at    TEXT NOT NULL,
            overall_status  TEXT NOT NULL,
            overall_score   REAL NOT NULL,
            stage_results   TEXT NOT NULL,
            recommendations TEXT NOT NULL,
            approved_for_live INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_readiness_reports_strategy
            ON readiness_reports(strategy_id, generated_at);
    """)


# ── Phase 1 DB functions ──────────────────────────────────────────────────────

# Shadow sessions ---

def create_shadow_session(
    session_id: str,
    strategy_id: str,
    strategy_name: str,
    universe: list,
    starting_capital: float,
    commission_rate: float = 0.001,
    slippage_pct: float = 0.001,
) -> None:
    with _connect() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO shadow_sessions
               (session_id, strategy_id, strategy_name, universe,
                starting_capital, commission_rate, slippage_pct, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (session_id, strategy_id, strategy_name, json.dumps(universe),
             starting_capital, commission_rate, slippage_pct,
             now_syd_iso()),
        )


def get_shadow_session(session_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM shadow_sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        return _row_to_dict(row) if row else None


def list_shadow_sessions(status: str | None = None) -> list[dict]:
    with _connect() as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM shadow_sessions WHERE status = ? ORDER BY created_at DESC",
                (status,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM shadow_sessions ORDER BY created_at DESC"
            ).fetchall()
        return [_row_to_dict(r) for r in rows]


def close_shadow_session(session_id: str, metrics: dict, reason: str = "manual") -> None:
    with _connect() as conn:
        conn.execute(
            """UPDATE shadow_sessions
               SET status = 'closed', closed_at = ?, close_reason = ?, metrics = ?
               WHERE session_id = ?""",
            (now_syd_iso(), reason, json.dumps(metrics), session_id),
        )


# Shadow orders ---

def save_shadow_order(session_id: str, order: dict) -> None:
    with _connect() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO shadow_orders
               (session_id, order_id, symbol, side, order_type, quantity,
                limit_price, stop_price, status, filled_quantity, avg_fill_price,
                commission, submitted_at, filled_at, notes)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (session_id, order["order_id"], order["symbol"], order["side"],
             order["order_type"], order["quantity"],
             order.get("limit_price"), order.get("stop_price"),
             order["status"], order.get("filled_quantity", 0),
             order.get("avg_fill_price"), order.get("commission", 0),
             order.get("submitted_at"), order.get("filled_at"), order.get("notes")),
        )


def get_shadow_orders(session_id: str, status: str | None = None) -> list[dict]:
    with _connect() as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM shadow_orders WHERE session_id = ? AND status = ? ORDER BY submitted_at",
                (session_id, status),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM shadow_orders WHERE session_id = ? ORDER BY submitted_at",
                (session_id,),
            ).fetchall()
        return [_row_to_dict(r) for r in rows]


# Shadow fills ---

def save_shadow_fill(session_id: str, fill: dict) -> None:
    with _connect() as conn:
        conn.execute(
            """INSERT INTO shadow_fills
               (session_id, order_id, symbol, side, quantity, fill_price,
                commission, realised_pnl, filled_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (session_id, fill["order_id"], fill["symbol"], fill["side"],
             fill["quantity"], fill["fill_price"], fill.get("commission", 0),
             fill.get("realised_pnl", 0), fill["filled_at"]),
        )


def get_shadow_fills(session_id: str) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM shadow_fills WHERE session_id = ? ORDER BY filled_at",
            (session_id,),
        ).fetchall()
        return [_row_to_dict(r) for r in rows]


# Shadow positions ---

def upsert_shadow_positions(session_id: str, rows: list[dict]) -> None:
    now = now_syd_iso()
    with _connect() as conn:
        for row in rows:
            conn.execute(
                """INSERT INTO shadow_positions
                   (session_id, symbol, quantity, avg_cost, market_value,
                    unrealised_pnl, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(session_id, symbol) DO UPDATE SET
                       quantity = excluded.quantity,
                       avg_cost = excluded.avg_cost,
                       market_value = excluded.market_value,
                       unrealised_pnl = excluded.unrealised_pnl,
                       updated_at = excluded.updated_at""",
                (session_id, row["symbol"], row["quantity"], row["avg_cost"],
                 row["market_value"], row.get("unrealised_pnl", 0), now),
            )


def get_shadow_positions(session_id: str) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM shadow_positions WHERE session_id = ?", (session_id,)
        ).fetchall()
        return [_row_to_dict(r) for r in rows]


# Shadow PnL snapshots ---

def save_shadow_pnl_snapshot(session_id: str, snapshot: dict) -> None:
    with _connect() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO shadow_pnl_snapshots
               (session_id, date, equity, cash, num_positions,
                realised_pnl, unrealised_pnl, total_pnl, trades_today)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (session_id, snapshot["date"], snapshot["equity"], snapshot["cash"],
             snapshot.get("num_positions", 0), snapshot.get("realised_pnl", 0),
             snapshot.get("unrealised_pnl", 0), snapshot.get("total_pnl", 0),
             snapshot.get("trades_today", 0)),
        )


def get_shadow_pnl_snapshots(session_id: str) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM shadow_pnl_snapshots WHERE session_id = ? ORDER BY date",
            (session_id,),
        ).fetchall()
        return [_row_to_dict(r) for r in rows]


# Safety guardrails ---

def save_safety_violation(violation: dict) -> None:
    with _connect() as conn:
        conn.execute(
            """INSERT INTO safety_violations
               (symbol, side, quantity, price, order_value,
                strategy_id, mode, violations, rejected_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (violation["symbol"], violation["side"], violation["quantity"],
             violation["price"], violation.get("order_value", 0),
             violation.get("strategy_id", ""), violation.get("mode", "live"),
             json.dumps(violation.get("violations", [])),
             violation.get("rejected_at", now_syd_iso())),
        )


def get_safety_violations(symbol: str | None = None, limit: int = 100) -> list[dict]:
    with _connect() as conn:
        if symbol:
            rows = conn.execute(
                """SELECT * FROM safety_violations WHERE symbol = ?
                   ORDER BY rejected_at DESC LIMIT ?""",
                (symbol, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM safety_violations ORDER BY rejected_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [_row_to_dict(r) for r in rows]


# Kill switch ---

def set_kill_switch(enabled: bool, reason: str = "", changed_by: str = "system") -> None:
    now = now_syd_iso()
    with _connect() as conn:
        conn.execute(
            """INSERT INTO kill_switch_state (id, enabled, reason, changed_by, changed_at)
               VALUES (1, ?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET
                   enabled = excluded.enabled,
                   reason = excluded.reason,
                   changed_by = excluded.changed_by,
                   changed_at = excluded.changed_at""",
            (1 if enabled else 0, reason, changed_by, now),
        )


def get_kill_switch_state() -> dict:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM kill_switch_state WHERE id = 1").fetchone()
        if row:
            return _row_to_dict(row)
        return {"enabled": 0, "reason": "", "changed_by": "system", "changed_at": None}


# Live readiness ---

def save_readiness_stage(strategy_id: str, stage: str, status: str,
                          score: float | None = None, details: dict | None = None) -> None:
    with _connect() as conn:
        conn.execute(
            """INSERT INTO live_readiness_stages
               (strategy_id, stage, status, score, details, evaluated_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (strategy_id, stage, status, score,
             json.dumps(details) if details else None,
             now_syd_iso()),
        )


def get_readiness_stages(strategy_id: str) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            """SELECT * FROM live_readiness_stages WHERE strategy_id = ?
               ORDER BY evaluated_at DESC""",
            (strategy_id,),
        ).fetchall()
        return [_row_to_dict(r) for r in rows]


def save_readiness_report(report_id: str, strategy_id: str, overall_status: str,
                           overall_score: float, stage_results: dict,
                           recommendations: list, approved: bool) -> None:
    with _connect() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO readiness_reports
               (id, strategy_id, generated_at, overall_status, overall_score,
                stage_results, recommendations, approved_for_live)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (report_id, strategy_id, now_syd_iso(),
             overall_status, overall_score,
             json.dumps(stage_results), json.dumps(recommendations),
             1 if approved else 0),
        )


def get_readiness_reports(strategy_id: str, limit: int = 10) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            """SELECT * FROM readiness_reports WHERE strategy_id = ?
               ORDER BY generated_at DESC LIMIT ?""",
            (strategy_id, limit),
        ).fetchall()
        return [_row_to_dict(r) for r in rows]


# ── Phase 3 schema ────────────────────────────────────────────────────────────

def _upgrade_schema_p3(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        -- Strategy-level capital allocation snapshots
        CREATE TABLE IF NOT EXISTS strategy_allocations (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at      TEXT NOT NULL,
            method          TEXT NOT NULL,
            total_capital   REAL NOT NULL,
            weights         TEXT NOT NULL,
            capital         TEXT NOT NULL,
            portfolio_sharpe REAL,
            portfolio_return REAL,
            portfolio_vol   REAL
        );
        CREATE INDEX IF NOT EXISTS idx_strat_alloc_created
            ON strategy_allocations(created_at DESC);

        -- Rebalance events
        CREATE TABLE IF NOT EXISTS rebalance_events (
            id              TEXT PRIMARY KEY,
            trigger         TEXT NOT NULL,
            triggered_at    TEXT NOT NULL,
            applied_at      TEXT NOT NULL,
            approved_by     TEXT NOT NULL,
            plan            TEXT NOT NULL,
            n_adjustments   INTEGER NOT NULL DEFAULT 0,
            total_turnover  REAL NOT NULL DEFAULT 0,
            estimated_cost  REAL NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_rebalance_triggered
            ON rebalance_events(triggered_at DESC);

        -- Governance approval queue
        CREATE TABLE IF NOT EXISTS governance_queue (
            item_id         TEXT PRIMARY KEY,
            action_type     TEXT NOT NULL,
            status          TEXT NOT NULL DEFAULT 'pending',
            payload         TEXT NOT NULL,
            requested_by    TEXT NOT NULL,
            requested_at    TEXT NOT NULL,
            reviewed_by     TEXT NOT NULL DEFAULT '',
            reviewed_at     TEXT NOT NULL DEFAULT '',
            review_notes    TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_gov_status
            ON governance_queue(status, requested_at DESC);

        -- Governance event log
        CREATE TABLE IF NOT EXISTS governance_events (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            event_type      TEXT NOT NULL,
            payload         TEXT NOT NULL,
            occurred_at     TEXT NOT NULL
        );

        -- Fund-level daily snapshots
        CREATE TABLE IF NOT EXISTS fund_snapshots (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            snapshot_date   TEXT NOT NULL,
            total_capital   REAL NOT NULL,
            nav             REAL NOT NULL,
            daily_pnl       REAL NOT NULL DEFAULT 0,
            cumulative_return REAL NOT NULL DEFAULT 0,
            portfolio_vol   REAL NOT NULL DEFAULT 0,
            portfolio_sharpe REAL NOT NULL DEFAULT 0,
            max_drawdown    REAL NOT NULL DEFAULT 0,
            n_strategies    INTEGER NOT NULL DEFAULT 0,
            n_active        INTEGER NOT NULL DEFAULT 0,
            governance_mode TEXT NOT NULL DEFAULT 'manual',
            metadata        TEXT
        );
        CREATE UNIQUE INDEX IF NOT EXISTS idx_fund_snapshots_date
            ON fund_snapshots(snapshot_date);

        -- WorkerAI tasks
        CREATE TABLE IF NOT EXISTS worker_tasks (
            task_id         TEXT PRIMARY KEY,
            task_type       TEXT NOT NULL,
            title           TEXT NOT NULL,
            description     TEXT NOT NULL,
            status          TEXT NOT NULL DEFAULT 'queued',
            created_by      TEXT NOT NULL DEFAULT 'system',
            assigned_to     TEXT NOT NULL DEFAULT 'worker_ai',
            priority        INTEGER NOT NULL DEFAULT 2,
            created_at      TEXT NOT NULL,
            started_at      TEXT NOT NULL DEFAULT '',
            completed_at    TEXT NOT NULL DEFAULT '',
            output          TEXT NOT NULL DEFAULT '{}',
            error           TEXT NOT NULL DEFAULT '',
            governance_item_id TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_worker_tasks_status
            ON worker_tasks(status, created_at DESC);

        -- WorkerAI implementation proposals
        CREATE TABLE IF NOT EXISTS implementation_proposals (
            proposal_id         TEXT PRIMARY KEY,
            task_id             TEXT NOT NULL,
            title               TEXT NOT NULL,
            description         TEXT NOT NULL,
            proposed_changes    TEXT NOT NULL,
            expected_impact     TEXT NOT NULL,
            status              TEXT NOT NULL DEFAULT 'pending',
            created_at          TEXT NOT NULL,
            governance_item_id  TEXT NOT NULL DEFAULT ''
        );

        -- Strategy lifecycle records (unified 10-state)
        CREATE TABLE IF NOT EXISTS strategy_lifecycles (
            strategy_id     TEXT PRIMARY KEY,
            status          TEXT NOT NULL DEFAULT 'candidate',
            pipeline_score  REAL,
            metrics         TEXT,
            live_metrics    TEXT,
            paper_metrics   TEXT,
            shadow_metrics  TEXT,
            days_in_state   INTEGER NOT NULL DEFAULT 0,
            created_at      TEXT NOT NULL,
            updated_at      TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_lifecycle_status
            ON strategy_lifecycles(status);

        -- Lifecycle transition history
        CREATE TABLE IF NOT EXISTS lifecycle_transitions (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            strategy_id     TEXT NOT NULL,
            from_status     TEXT NOT NULL,
            to_status       TEXT NOT NULL,
            reason          TEXT NOT NULL,
            triggered_by    TEXT NOT NULL DEFAULT 'system',
            occurred_at     TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_lifecycle_transitions_strategy
            ON lifecycle_transitions(strategy_id, occurred_at DESC);
    """)


# ── Phase 3 DB functions ──────────────────────────────────────────────────────

# Strategy allocations ---

def save_strategy_allocation(method: str, total_capital: float,
                              weights: dict, capital_alloc: dict,
                              portfolio_sharpe: float = 0.0,
                              portfolio_return: float = 0.0,
                              portfolio_vol: float = 0.0) -> None:
    with _connect() as conn:
        conn.execute(
            """INSERT INTO strategy_allocations
               (created_at, method, total_capital, weights, capital,
                portfolio_sharpe, portfolio_return, portfolio_vol)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (now_syd_iso(), method, total_capital,
             json.dumps(weights), json.dumps(capital_alloc),
             portfolio_sharpe, portfolio_return, portfolio_vol),
        )


def get_latest_strategy_allocation() -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM strategy_allocations ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        return _row_to_dict(row) if row else None


def get_strategy_allocation_history(limit: int = 30) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM strategy_allocations ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [_row_to_dict(r) for r in rows]


# Rebalance events ---

def save_rebalance_event(plan_dict: dict, approved_by: str = "system") -> str:
    import uuid as _uuid
    event_id = str(_uuid.uuid4())
    now = now_syd_iso()
    with _connect() as conn:
        conn.execute(
            """INSERT INTO rebalance_events
               (id, trigger, triggered_at, applied_at, approved_by,
                plan, n_adjustments, total_turnover, estimated_cost)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (event_id,
             plan_dict.get("trigger", ""),
             plan_dict.get("triggered_at", now),
             now, approved_by,
             json.dumps(plan_dict),
             len(plan_dict.get("adjustments", [])),
             plan_dict.get("total_turnover", 0),
             plan_dict.get("estimated_cost", 0)),
        )
    return event_id


def get_rebalance_history(limit: int = 20) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM rebalance_events ORDER BY triggered_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [_row_to_dict(r) for r in rows]


# Governance queue ---

def save_governance_item(item: dict) -> None:
    with _connect() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO governance_queue
               (item_id, action_type, status, payload, requested_by,
                requested_at, reviewed_by, reviewed_at, review_notes)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (item["item_id"], item["action_type"], item["status"],
             json.dumps(item.get("payload", {})),
             item.get("requested_by", ""), item.get("requested_at", ""),
             item.get("reviewed_by", ""), item.get("reviewed_at", ""),
             item.get("review_notes", "")),
        )


def get_governance_item(item_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM governance_queue WHERE item_id = ?", (item_id,)
        ).fetchone()
        return _row_to_dict(row) if row else None


def update_governance_item(item_id: str, item: dict) -> None:
    with _connect() as conn:
        conn.execute(
            """UPDATE governance_queue
               SET status=?, reviewed_by=?, reviewed_at=?, review_notes=?
               WHERE item_id=?""",
            (item.get("status", ""), item.get("reviewed_by", ""),
             item.get("reviewed_at", ""), item.get("review_notes", ""),
             item_id),
        )


def get_governance_items(status: str | None = None, limit: int = 50) -> list[dict]:
    with _connect() as conn:
        if status:
            rows = conn.execute(
                """SELECT * FROM governance_queue WHERE status=?
                   ORDER BY requested_at DESC LIMIT ?""",
                (status, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM governance_queue ORDER BY requested_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [_row_to_dict(r) for r in rows]


def save_governance_event(event: dict) -> None:
    with _connect() as conn:
        conn.execute(
            """INSERT INTO governance_events (event_type, payload, occurred_at)
               VALUES (?, ?, ?)""",
            (event.get("event_type", ""), json.dumps(event),
             event.get("occurred_at", now_syd_iso())),
        )


# Fund snapshots ---

def save_fund_snapshot(snapshot: dict) -> None:
    with _connect() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO fund_snapshots
               (snapshot_date, total_capital, nav, daily_pnl,
                cumulative_return, portfolio_vol, portfolio_sharpe,
                max_drawdown, n_strategies, n_active, governance_mode, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (snapshot.get("snapshot_date", today_syd().isoformat()),
             snapshot.get("total_capital", 0),
             snapshot.get("nav", 0),
             snapshot.get("daily_pnl", 0),
             snapshot.get("cumulative_return", 0),
             snapshot.get("portfolio_vol", 0),
             snapshot.get("portfolio_sharpe", 0),
             snapshot.get("max_drawdown", 0),
             snapshot.get("n_strategies", 0),
             snapshot.get("n_active", 0),
             snapshot.get("governance_mode", "manual"),
             json.dumps(snapshot.get("metadata", {}))),
        )


def get_fund_history(limit: int = 90) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM fund_snapshots ORDER BY snapshot_date DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [_row_to_dict(r) for r in rows]


def get_latest_fund_snapshot() -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM fund_snapshots ORDER BY snapshot_date DESC LIMIT 1"
        ).fetchone()
        return _row_to_dict(row) if row else None


# Worker tasks ---

def save_worker_task(task: dict) -> None:
    with _connect() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO worker_tasks
               (task_id, task_type, title, description, status,
                created_by, assigned_to, priority, created_at,
                started_at, completed_at, output, error, governance_item_id)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (task["task_id"], task["task_type"], task.get("title", ""),
             task.get("description", ""), task.get("status", "queued"),
             task.get("created_by", "system"), task.get("assigned_to", "worker_ai"),
             task.get("priority", 2), task.get("created_at", ""),
             task.get("started_at", ""), task.get("completed_at", ""),
             json.dumps(task.get("output", {})),
             task.get("error", ""), task.get("governance_item_id", "")),
        )


def get_worker_task(task_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM worker_tasks WHERE task_id = ?", (task_id,)
        ).fetchone()
        return _row_to_dict(row) if row else None


def update_worker_task(task_id: str, task: dict) -> None:
    with _connect() as conn:
        conn.execute(
            """UPDATE worker_tasks
               SET status=?, started_at=?, completed_at=?, output=?, error=?
               WHERE task_id=?""",
            (task.get("status", ""), task.get("started_at", ""),
             task.get("completed_at", ""),
             json.dumps(task.get("output", {})),
             task.get("error", ""), task_id),
        )


def get_worker_tasks(status: str | None = None, limit: int = 50) -> list[dict]:
    with _connect() as conn:
        if status:
            rows = conn.execute(
                """SELECT * FROM worker_tasks WHERE status=?
                   ORDER BY created_at DESC LIMIT ?""",
                (status, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM worker_tasks ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [_row_to_dict(r) for r in rows]


def save_implementation_proposal(proposal: dict) -> None:
    with _connect() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO implementation_proposals
               (proposal_id, task_id, title, description,
                proposed_changes, expected_impact, status,
                created_at, governance_item_id)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (proposal["proposal_id"], proposal.get("task_id", ""),
             proposal.get("title", ""), proposal.get("description", ""),
             json.dumps(proposal.get("proposed_changes", [])),
             json.dumps(proposal.get("expected_impact", {})),
             proposal.get("status", "pending"),
             proposal.get("created_at", ""),
             proposal.get("governance_item_id", "")),
        )


# Strategy lifecycle ---

def upsert_lifecycle(strategy_id: str, status: str, **kwargs) -> None:
    """Any extra kwargs (allocation_pct, max_drawdown_pct, min_sharpe,
    max_consecutive_losses, paper_start_date, paused_reason, etc. — the
    governance-config fields StrategyGovernor tracks) are merged into the
    `config` JSON column rather than dropped, so get_lifecycle() can hand
    them back to callers like StrategyGovernor._load_state().
    """
    now = now_syd_iso()
    with _connect() as conn:
        row = conn.execute(
            "SELECT config FROM strategy_lifecycles WHERE strategy_id=?",
            (strategy_id,),
        ).fetchone()
        if row is not None:
            try:
                existing_config = json.loads(row["config"] or "{}")
            except (json.JSONDecodeError, TypeError):
                existing_config = {}
            existing_config.update(kwargs)
            conn.execute(
                """UPDATE strategy_lifecycles
                   SET status=?, updated_at=?, days_in_state=0, config=?
                   WHERE strategy_id=?""",
                (status, now, json.dumps(existing_config), strategy_id),
            )
        else:
            conn.execute(
                """INSERT INTO strategy_lifecycles
                   (strategy_id, status, created_at, updated_at, config)
                   VALUES (?, ?, ?, ?, ?)""",
                (strategy_id, status, now, now, json.dumps(kwargs)),
            )


def get_lifecycle(strategy_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM strategy_lifecycles WHERE strategy_id=?",
            (strategy_id,),
        ).fetchone()
        if row is None:
            return None
        return _flatten_lifecycle_config(_row_to_dict(row))


def _flatten_lifecycle_config(d: dict) -> dict:
    config = d.pop("config", None) or {}
    if isinstance(config, str):
        try:
            config = json.loads(config)
        except (json.JSONDecodeError, TypeError):
            config = {}
    # Real columns win on name collision (shouldn't happen in practice).
    return {**config, **d}


def get_all_lifecycles(status: str | None = None) -> list[dict]:
    with _connect() as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM strategy_lifecycles WHERE status=? ORDER BY updated_at DESC",
                (status,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM strategy_lifecycles ORDER BY updated_at DESC"
            ).fetchall()
        return [_flatten_lifecycle_config(_row_to_dict(r)) for r in rows]


def log_lifecycle_transition(strategy_id: str, from_status: str,
                              to_status: str, reason: str,
                              triggered_by: str = "system") -> None:
    with _connect() as conn:
        conn.execute(
            """INSERT INTO lifecycle_transitions
               (strategy_id, from_status, to_status, reason, triggered_by, occurred_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (strategy_id, from_status, to_status, reason,
             triggered_by, now_syd_iso()),
        )


def get_lifecycle_history(strategy_id: str, limit: int = 20) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            """SELECT * FROM lifecycle_transitions
               WHERE strategy_id=?
               ORDER BY occurred_at DESC LIMIT ?""",
            (strategy_id, limit),
        ).fetchall()
        return [_row_to_dict(r) for r in rows]


# ── Phase 2 IBKR schema ───────────────────────────────────────────────────────

def _upgrade_schema_ibkr(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        -- Full audit trail for every order attempt through ExecutionService
        CREATE TABLE IF NOT EXISTS execution_audit (
            request_id          TEXT PRIMARY KEY,
            strategy_id         TEXT NOT NULL DEFAULT '',
            trading_mode        TEXT NOT NULL,
            broker_adapter      TEXT NOT NULL,
            account_id          TEXT NOT NULL DEFAULT '',
            symbol              TEXT NOT NULL,
            side                TEXT NOT NULL,
            quantity            REAL NOT NULL,
            order_type          TEXT NOT NULL,
            safety_approved     INTEGER NOT NULL DEFAULT 0,
            rejection_reason    TEXT NOT NULL DEFAULT '',
            submitted_to_broker INTEGER NOT NULL DEFAULT 0,
            broker_order_id     TEXT NOT NULL DEFAULT '',
            timestamp           TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_exec_audit_ts
            ON execution_audit(timestamp DESC);
        CREATE INDEX IF NOT EXISTS idx_exec_audit_symbol
            ON execution_audit(symbol, timestamp DESC);

        -- Per-strategy live alpha tracking state
        CREATE TABLE IF NOT EXISTS alpha_tracking_state (
            strategy_id         TEXT PRIMARY KEY,
            expected_sharpe     REAL NOT NULL DEFAULT 0,
            actual_sharpe       REAL NOT NULL DEFAULT 0,
            expected_drawdown   REAL NOT NULL DEFAULT 0,
            actual_drawdown     REAL NOT NULL DEFAULT 0,
            expected_turnover   REAL NOT NULL DEFAULT 0,
            actual_turnover     REAL NOT NULL DEFAULT 0,
            expected_win_rate   REAL NOT NULL DEFAULT 0,
            actual_win_rate     REAL NOT NULL DEFAULT 0,
            drift_score         REAL NOT NULL DEFAULT 0,
            status              TEXT NOT NULL DEFAULT 'nominal',
            last_updated        TEXT NOT NULL,
            alert_sent          INTEGER NOT NULL DEFAULT 0
        );

        -- Alerts emitted when drift threshold is exceeded
        CREATE TABLE IF NOT EXISTS alpha_tracking_alerts (
            id          TEXT PRIMARY KEY,
            strategy_id TEXT NOT NULL,
            alert_type  TEXT NOT NULL,
            drift_score REAL NOT NULL,
            old_status  TEXT NOT NULL,
            new_status  TEXT NOT NULL,
            message     TEXT NOT NULL,
            created_at  TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_alpha_alerts_strategy
            ON alpha_tracking_alerts(strategy_id, created_at DESC);
    """)


# ── Execution audit trail ─────────────────────────────────────────────────────

def save_execution_audit(record: dict) -> str:
    rid = record.get("request_id") or str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO execution_audit
               (request_id, strategy_id, trading_mode, broker_adapter, account_id,
                symbol, side, quantity, order_type, safety_approved, rejection_reason,
                submitted_to_broker, broker_order_id, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (rid,
             record.get("strategy_id", ""),
             record.get("trading_mode", ""),
             record.get("broker_adapter", ""),
             record.get("account_id", ""),
             record.get("symbol", ""),
             record.get("side", ""),
             record.get("quantity", 0),
             record.get("order_type", ""),
             1 if record.get("safety_approved") else 0,
             record.get("rejection_reason", ""),
             1 if record.get("submitted_to_broker") else 0,
             record.get("broker_order_id", ""),
             now_syd_iso()),
        )
    return rid


def get_execution_audit(
    limit: int = 100,
    strategy_id: str | None = None,
    symbol: str | None = None,
) -> list[dict]:
    with _connect() as conn:
        conditions, params = [], []
        if strategy_id:
            conditions.append("strategy_id = ?"); params.append(strategy_id)
        if symbol:
            conditions.append("symbol = ?"); params.append(symbol)
        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        rows = conn.execute(
            f"SELECT * FROM execution_audit {where} ORDER BY timestamp DESC LIMIT ?",
            params + [limit],
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


# ── Alpha tracking state ──────────────────────────────────────────────────────

def upsert_alpha_tracking_state(strategy_id: str, **fields) -> None:
    now = now_syd_iso()
    with _connect() as conn:
        existing = conn.execute(
            "SELECT strategy_id FROM alpha_tracking_state WHERE strategy_id=?",
            (strategy_id,),
        ).fetchone()
        if existing:
            set_clause = ", ".join(f"{k}=?" for k in fields)
            vals = list(fields.values()) + [now, strategy_id]
            conn.execute(
                f"UPDATE alpha_tracking_state SET {set_clause}, last_updated=? WHERE strategy_id=?",
                vals,
            )
        else:
            fields.setdefault("expected_sharpe", 0.0)
            fields.setdefault("actual_sharpe", 0.0)
            fields.setdefault("expected_drawdown", 0.0)
            fields.setdefault("actual_drawdown", 0.0)
            fields.setdefault("expected_turnover", 0.0)
            fields.setdefault("actual_turnover", 0.0)
            fields.setdefault("expected_win_rate", 0.0)
            fields.setdefault("actual_win_rate", 0.0)
            fields.setdefault("drift_score", 0.0)
            fields.setdefault("status", "nominal")
            fields.setdefault("alert_sent", 0)
            cols = ["strategy_id", "last_updated"] + list(fields.keys())
            vals = [strategy_id, now] + list(fields.values())
            placeholders = ", ".join("?" * len(cols))
            conn.execute(
                f"INSERT INTO alpha_tracking_state ({', '.join(cols)}) VALUES ({placeholders})",
                vals,
            )


def get_alpha_tracking_state(strategy_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM alpha_tracking_state WHERE strategy_id=?", (strategy_id,)
        ).fetchone()
    return _row_to_dict(row) if row else None


def get_all_alpha_tracking_states() -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM alpha_tracking_state ORDER BY drift_score DESC"
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def save_alpha_tracking_alert(
    strategy_id: str,
    alert_type: str,
    drift_score: float,
    old_status: str,
    new_status: str,
    message: str,
) -> str:
    aid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT INTO alpha_tracking_alerts
               (id, strategy_id, alert_type, drift_score, old_status, new_status,
                message, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (aid, strategy_id, alert_type, drift_score, old_status, new_status,
             message, now_syd_iso()),
        )
    return aid


def get_alpha_tracking_alerts(
    strategy_id: str | None = None,
    limit: int = 50,
) -> list[dict]:
    with _connect() as conn:
        if strategy_id:
            rows = conn.execute(
                """SELECT * FROM alpha_tracking_alerts WHERE strategy_id=?
                   ORDER BY created_at DESC LIMIT ?""",
                (strategy_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM alpha_tracking_alerts ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
    return [_row_to_dict(r) for r in rows]


def count_recent_safety_violations(hours: int = 24) -> int:
    """Count safety violations logged in the last N hours."""
    from datetime import timedelta
    cutoff = (now_syd() - timedelta(hours=hours)).isoformat()
    with _connect() as conn:
        row = conn.execute(
            "SELECT COUNT(*) as n FROM safety_violations WHERE rejected_at >= ?",
            (cutoff,),
        ).fetchone()
    return row["n"] if row else 0


# ── Phase 2.5 IBKR schema (v2) ───────────────────────────────────────────────

def _add_column_if_missing(
    conn: sqlite3.Connection, table: str, column: str, definition: str
) -> None:
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def _upgrade_schema_ibkr_v2(conn: sqlite3.Connection) -> None:
    """Additive migration: richer execution_audit + runner heartbeats + reconciliation."""
    # ── Extend execution_audit with debugging/timing fields ───────────────────
    for col, defn in (
        ("price_estimate",     "REAL NOT NULL DEFAULT 0"),
        ("limit_price",        "REAL"),
        ("stop_price",         "REAL"),
        ("cost_breakdown",     "TEXT NOT NULL DEFAULT ''"),
        ("latency_ms",         "INTEGER NOT NULL DEFAULT 0"),
        ("error_type",         "TEXT NOT NULL DEFAULT ''"),
        ("error_message",      "TEXT NOT NULL DEFAULT ''"),
        ("broker_response_raw","TEXT NOT NULL DEFAULT ''"),
    ):
        _add_column_if_missing(conn, "execution_audit", col, defn)

    conn.executescript("""
        -- Paper runner heartbeats (status + position + PnL snapshot per tick)
        CREATE TABLE IF NOT EXISTS paper_runner_heartbeats (
            id           TEXT PRIMARY KEY,
            runner_id    TEXT NOT NULL,
            status       TEXT NOT NULL DEFAULT 'running',
            last_error   TEXT NOT NULL DEFAULT '',
            positions    TEXT NOT NULL DEFAULT '{}',
            pnl_snapshot REAL NOT NULL DEFAULT 0,
            signals      TEXT NOT NULL DEFAULT '[]',
            timestamp    TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_runner_hb_ts
            ON paper_runner_heartbeats(runner_id, timestamp DESC);

        -- Reconciliation: one row per reconciliation run
        CREATE TABLE IF NOT EXISTS reconciliation_runs (
            id              TEXT PRIMARY KEY,
            run_at          TEXT NOT NULL,
            account_id      TEXT NOT NULL DEFAULT '',
            status          TEXT NOT NULL DEFAULT 'ok',
            matched_count   INTEGER NOT NULL DEFAULT 0,
            warning_count   INTEGER NOT NULL DEFAULT 0,
            critical_count  INTEGER NOT NULL DEFAULT 0,
            ibkr_equity     REAL NOT NULL DEFAULT 0,
            ibkr_cash       REAL NOT NULL DEFAULT 0,
            summary         TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_recon_runs_ts
            ON reconciliation_runs(run_at DESC);

        -- Reconciliation: individual position / cash / order mismatches
        CREATE TABLE IF NOT EXISTS reconciliation_warnings (
            id              TEXT PRIMARY KEY,
            run_id          TEXT NOT NULL,
            warning_type    TEXT NOT NULL,
            severity        TEXT NOT NULL DEFAULT 'warning',
            symbol          TEXT NOT NULL DEFAULT '',
            system_value    TEXT NOT NULL DEFAULT '',
            ibkr_value      TEXT NOT NULL DEFAULT '',
            details         TEXT NOT NULL DEFAULT '',
            resolved        INTEGER NOT NULL DEFAULT 0,
            created_at      TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_recon_warnings_run
            ON reconciliation_warnings(run_id);
        CREATE INDEX IF NOT EXISTS idx_recon_unresolved
            ON reconciliation_warnings(resolved, created_at DESC);
    """)


# ── Execution audit trail (extended) ─────────────────────────────────────────

def save_execution_audit(record: dict) -> str:
    rid = record.get("request_id") or str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO execution_audit
               (request_id, strategy_id, trading_mode, broker_adapter, account_id,
                symbol, side, quantity, order_type, safety_approved, rejection_reason,
                submitted_to_broker, broker_order_id, timestamp,
                price_estimate, limit_price, stop_price, cost_breakdown,
                latency_ms, error_type, error_message, broker_response_raw,
                filled_quantity, avg_fill_price, commission)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                       ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (rid,
             record.get("strategy_id", ""),
             record.get("trading_mode", ""),
             record.get("broker_adapter", ""),
             record.get("account_id", ""),
             record.get("symbol", ""),
             record.get("side", ""),
             record.get("quantity", 0),
             record.get("order_type", ""),
             1 if record.get("safety_approved") else 0,
             record.get("rejection_reason", ""),
             1 if record.get("submitted_to_broker") else 0,
             record.get("broker_order_id", ""),
             now_syd_iso(),
             record.get("price_estimate", 0.0),
             record.get("limit_price"),
             record.get("stop_price"),
             record.get("cost_breakdown", ""),
             record.get("latency_ms", 0),
             record.get("error_type", ""),
             record.get("error_message", ""),
             record.get("broker_response_raw", ""),
             record.get("filled_quantity"),
             record.get("avg_fill_price"),
             record.get("commission")),
        )
    return rid


def get_execution_audit(
    limit: int = 100,
    strategy_id: str | None = None,
    symbol: str | None = None,
) -> list[dict]:
    with _connect() as conn:
        conditions, params = [], []
        if strategy_id:
            conditions.append("strategy_id = ?"); params.append(strategy_id)
        if symbol:
            conditions.append("symbol = ?"); params.append(symbol)
        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        rows = conn.execute(
            f"SELECT * FROM execution_audit {where} ORDER BY timestamp DESC LIMIT ?",
            params + [limit],
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_execution_audit_counts() -> dict:
    """All-time submitted/approved/rejected counts from execution_audit."""
    with _connect() as conn:
        row = conn.execute(
            """SELECT COUNT(*) AS total,
                      SUM(safety_approved) AS approved
               FROM execution_audit"""
        ).fetchone()
    total = int(row["total"]) if row and row["total"] is not None else 0
    approved = int(row["approved"]) if row and row["approved"] is not None else 0
    return {"total": total, "approved": approved, "rejected": total - approved}


# ── Paper runner heartbeats ───────────────────────────────────────────────────

def save_paper_runner_heartbeat(
    runner_id: str,
    status: str = "running",
    last_error: str = "",
    positions: str = "{}",
    pnl_snapshot: float = 0.0,
    signals: str = "[]",
) -> str:
    hb_id = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT INTO paper_runner_heartbeats
               (id, runner_id, status, last_error, positions, pnl_snapshot, signals, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (hb_id, runner_id, status, last_error, positions, pnl_snapshot,
             signals, now_syd_iso()),
        )
    return hb_id


def get_latest_runner_heartbeat(runner_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            """SELECT * FROM paper_runner_heartbeats
               WHERE runner_id=? ORDER BY timestamp DESC LIMIT 1""",
            (runner_id,),
        ).fetchone()
    return _row_to_dict(row) if row else None


def get_runner_days_active(runner_id: str) -> int:
    """Count distinct calendar days on which the runner logged a heartbeat."""
    with _connect() as conn:
        row = conn.execute(
            """SELECT COUNT(DISTINCT date(timestamp)) as days
               FROM paper_runner_heartbeats
               WHERE runner_id=? AND status='running'""",
            (runner_id,),
        ).fetchone()
    return int(row["days"]) if row else 0


# ── Reconciliation ────────────────────────────────────────────────────────────

def save_reconciliation_run(
    run_id: str,
    run_at: str,
    account_id: str = "",
    status: str = "ok",
    matched_count: int = 0,
    warning_count: int = 0,
    critical_count: int = 0,
    ibkr_equity: float = 0.0,
    ibkr_cash: float = 0.0,
    summary: str = "",
) -> str:
    with _connect() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO reconciliation_runs
               (id, run_at, account_id, status, matched_count, warning_count,
                critical_count, ibkr_equity, ibkr_cash, summary)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (run_id, run_at, account_id, status, matched_count, warning_count,
             critical_count, ibkr_equity, ibkr_cash, summary),
        )
    return run_id


def save_reconciliation_warning(
    run_id: str,
    warning_type: str,
    severity: str = "warning",
    symbol: str = "",
    system_value: str = "",
    ibkr_value: str = "",
    details: str = "",
    strategy_id: str | None = None,
) -> str:
    wid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT INTO reconciliation_warnings
               (id, run_id, warning_type, severity, symbol, system_value,
                ibkr_value, details, resolved, created_at, strategy_id)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)""",
            (wid, run_id, warning_type, severity, symbol, system_value,
             ibkr_value, details, now_syd_iso(), strategy_id),
        )
    return wid


def get_reconciliation_warnings_for_strategy(strategy_id: str, unresolved_only: bool = True, limit: int = 50) -> list[dict]:
    with _connect() as conn:
        conditions = ["strategy_id=?"]
        params: list = [strategy_id]
        if unresolved_only:
            conditions.append("resolved=0")
        where = " AND ".join(conditions)
        rows = conn.execute(
            f"SELECT * FROM reconciliation_warnings WHERE {where} ORDER BY created_at DESC LIMIT ?",
            params + [limit],
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_reconciliation_runs(limit: int = 20) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM reconciliation_runs ORDER BY run_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_reconciliation_warnings(
    run_id: str | None = None,
    unresolved_only: bool = False,
    limit: int = 100,
) -> list[dict]:
    with _connect() as conn:
        conditions, params = [], []
        if run_id:
            conditions.append("run_id = ?"); params.append(run_id)
        if unresolved_only:
            conditions.append("resolved = 0")
        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        rows = conn.execute(
            f"SELECT * FROM reconciliation_warnings {where} ORDER BY created_at DESC LIMIT ?",
            params + [limit],
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def count_critical_reconciliation_mismatches() -> int:
    """Count unresolved critical reconciliation warnings."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT COUNT(*) as n FROM reconciliation_warnings WHERE severity='critical' AND resolved=0",
        ).fetchone()
    return int(row["n"]) if row else 0


# ── Strategy Discovery ────────────────────────────────────────────────────────

def _upgrade_schema_sd(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS sd_runs (
            id           TEXT PRIMARY KEY,
            status       TEXT NOT NULL DEFAULT 'pending',
            n_generated  INTEGER NOT NULL DEFAULT 0,
            n_passed     INTEGER NOT NULL DEFAULT 0,
            started_at   TEXT NOT NULL,
            completed_at TEXT,
            config       TEXT,
            error        TEXT
        );

        CREATE TABLE IF NOT EXISTS strategy_candidates (
            id               TEXT PRIMARY KEY,
            run_id           TEXT,
            name             TEXT NOT NULL,
            universe         TEXT NOT NULL,
            factors          TEXT NOT NULL,
            rules            TEXT NOT NULL,
            template         TEXT NOT NULL,
            params           TEXT,
            status           TEXT NOT NULL DEFAULT 'GENERATED',
            created_at       TEXT NOT NULL,
            -- Aggregate full-period metrics
            total_return     REAL,
            cagr             REAL,
            max_drawdown     REAL,
            sharpe           REAL,
            sortino          REAL,
            win_rate         REAL,
            profit_factor    REAL,
            num_trades       INTEGER,
            avg_trade_duration REAL,
            -- Period-level results (JSON)
            train_metrics    TEXT,
            val_metrics      TEXT,
            oos_metrics      TEXT,
            -- Filter results
            filter_passed    INTEGER NOT NULL DEFAULT 0,
            rejection_reasons TEXT,
            pass_reasons     TEXT,
            -- Ranking
            ranking_score    REAL,
            score_breakdown  TEXT,
            rank             INTEGER,
            -- Equity curve (JSON array of {date, value})
            equity_curve     TEXT,
            -- Multi-stock
            n_stocks_tested  INTEGER NOT NULL DEFAULT 0,
            passing_stocks   TEXT,
            recent_3m_return REAL
        );

        CREATE INDEX IF NOT EXISTS idx_sc_run_id ON strategy_candidates(run_id);
        CREATE INDEX IF NOT EXISTS idx_sc_status  ON strategy_candidates(status);
        CREATE INDEX IF NOT EXISTS idx_sc_rank    ON strategy_candidates(ranking_score DESC);
    """)


def _upgrade_schema_sd_v2(conn: sqlite3.Connection) -> None:
    """Add full_metrics and period_metrics convenience columns to strategy_candidates."""
    for col, defn in (
        ("full_metrics",   "TEXT"),
        ("period_metrics", "TEXT"),
    ):
        _add_column_if_missing(conn, "strategy_candidates", col, defn)


def _upgrade_schema_sd_v3(conn: sqlite3.Connection) -> None:
    """Add structured per-rule filter diagnostics to strategy_candidates."""
    _add_column_if_missing(conn, "strategy_candidates", "filter_failure_reasons", "TEXT")


def _upgrade_schema_sd_v4(conn: sqlite3.Connection) -> None:
    """Add OOS-first classification columns to strategy_candidates."""
    _add_column_if_missing(conn, "strategy_candidates", "candidate_classification", "TEXT")
    _add_column_if_missing(conn, "strategy_candidates", "filter_warnings",          "TEXT")
    _add_column_if_missing(conn, "strategy_candidates", "has_warnings",             "INTEGER NOT NULL DEFAULT 0")


def create_sd_run(run_id: str, config: str = "") -> None:
    with _connect() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO sd_runs(id, status, started_at, config) VALUES(?,?,?,?)",
            (run_id, "pending", now_syd_iso(), config),
        )


def update_sd_run(run_id: str, **fields) -> None:
    if not fields:
        return
    with _connect() as conn:
        set_clause = ", ".join(f"{k}=?" for k in fields)
        vals = list(fields.values()) + [run_id]
        conn.execute(f"UPDATE sd_runs SET {set_clause} WHERE id=?", vals)


def get_sd_runs(limit: int = 20) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM sd_runs ORDER BY started_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def save_strategy_candidate(data: dict) -> None:
    cols = list(data.keys())
    vals = list(data.values())
    placeholders = ", ".join("?" * len(cols))
    col_str = ", ".join(cols)
    with _connect() as conn:
        conn.execute(
            f"INSERT OR REPLACE INTO strategy_candidates ({col_str}) VALUES ({placeholders})",
            vals,
        )


def update_strategy_candidate_rank(candidate_id: str, rank: int | None, score: float | None) -> None:
    with _connect() as conn:
        conn.execute(
            "UPDATE strategy_candidates SET rank=?, ranking_score=? WHERE id=?",
            (rank, score, candidate_id),
        )


def set_strategy_candidate_status(candidate_id: str, status: str) -> None:
    with _connect() as conn:
        conn.execute(
            "UPDATE strategy_candidates SET status=? WHERE id=?",
            (status, candidate_id),
        )


def mark_sd_run_candidates_dry_run(run_id: str, job_id: str) -> int:
    """
    Mark all strategy_candidates from a given sd run as dry_run=1.
    Called after strategy discovery completes in dry_run mode.
    Returns the number of candidates marked.
    """
    with _connect() as conn:
        cursor = conn.execute(
            """UPDATE strategy_candidates
               SET dry_run=1, source_autonomous_job_id=?, source_run_type=?
               WHERE run_id=?""",
            (job_id, "autonomous_dry_run", run_id),
        )
    return cursor.rowcount


def cleanup_dry_run_candidates(older_than_days: int = 30) -> int:
    """
    Delete old dry_run=1 strategy candidates that:
      - are marked dry_run=1
      - were created more than older_than_days ago
      - have no paper trading sessions referencing them
      - are not referenced by non-dry-run recommendations

    Never deletes dry_run=0 candidates.
    Returns number of candidates deleted.
    """
    cutoff = (now_syd() - timedelta(days=older_than_days)).isoformat()
    with _connect() as conn:
        # Find eligible candidates
        rows = conn.execute(
            """SELECT sc.id FROM strategy_candidates sc
               WHERE sc.dry_run = 1
                 AND sc.created_at < ?
                 AND NOT EXISTS (
                     SELECT 1 FROM paper_trading_sessions pts
                     WHERE pts.strategy_candidate_id = sc.id
                 )
                 AND NOT EXISTS (
                     SELECT 1 FROM autonomous_recommendations ar
                     WHERE ar.candidate_id = sc.id
                       AND ar.dry_run = 0
                 )""",
            (cutoff,),
        ).fetchall()
        candidate_ids = [r[0] for r in rows]
        if not candidate_ids:
            return 0
        placeholders = ",".join("?" * len(candidate_ids))
        conn.execute(
            f"DELETE FROM strategy_candidates WHERE id IN ({placeholders})",
            candidate_ids,
        )
    return len(candidate_ids)


def get_strategy_candidates(
    run_id:          str | None = None,
    status:          str | None = None,
    universe:        str | None = None,
    template:        str | None = None,
    passed_only:     bool       = False,
    exclude_dry_run: bool       = True,
    limit:           int        = 200,
    offset:          int        = 0,
) -> list[dict]:
    conditions, params = [], []
    if run_id:
        conditions.append("run_id=?");    params.append(run_id)
    if status:
        conditions.append("status=?");    params.append(status)
    if universe:
        conditions.append("universe=?");  params.append(universe)
    if template:
        conditions.append("template=?");  params.append(template)
    if passed_only:
        conditions.append("filter_passed=1")
    if exclude_dry_run:
        conditions.append("(dry_run=0 OR dry_run IS NULL)")
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    with _connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM strategy_candidates {where} "
            f"ORDER BY ranking_score DESC NULLS LAST LIMIT ? OFFSET ?",
            params + [limit, offset],
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_strategy_candidate(candidate_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM strategy_candidates WHERE id=?", (candidate_id,)
        ).fetchone()
    return _row_to_dict(row) if row else None


def get_top_strategy_candidates(n: int = 10, run_id: str | None = None, exclude_dry_run: bool = True) -> list[dict]:
    conditions = ["filter_passed=1"]
    params: list = []
    if run_id:
        conditions.append("run_id=?");  params.append(run_id)
    if exclude_dry_run:
        conditions.append("(dry_run=0 OR dry_run IS NULL)")
    where = "WHERE " + " AND ".join(conditions)
    with _connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM strategy_candidates {where} "
            f"ORDER BY ranking_score DESC NULLS LAST LIMIT ?",
            params + [n],
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_sd_stats(run_id: str | None = None) -> dict:
    conditions, params = [], []
    if run_id:
        conditions.append("run_id=?"); params.append(run_id)
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    with _connect() as conn:
        row = conn.execute(
            f"""SELECT
                COUNT(*)                                         AS total,
                SUM(filter_passed)                              AS passed,
                COUNT(*) - SUM(filter_passed)                   AS failed,
                AVG(CASE WHEN filter_passed=1 THEN sharpe END)  AS avg_sharpe,
                AVG(CASE WHEN filter_passed=1 THEN cagr   END)  AS avg_cagr,
                MAX(CASE WHEN filter_passed=1 THEN ranking_score END) AS top_score
            FROM strategy_candidates {where}""",
            params,
        ).fetchone()
        run_row = conn.execute(
            "SELECT * FROM sd_runs ORDER BY started_at DESC LIMIT 1"
            if not run_id else
            "SELECT * FROM sd_runs WHERE id=?",
            [] if not run_id else [run_id],
        ).fetchone()

    stats = dict(row) if row else {}
    if run_row:
        stats["run"] = _row_to_dict(run_row)
    return stats


# ── Paper Trading Phase 4 ─────────────────────────────────────────────────────

def _upgrade_schema_pt(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS paper_trading_accounts (
            id              TEXT PRIMARY KEY,
            name            TEXT NOT NULL,
            starting_cash   REAL NOT NULL DEFAULT 100000,
            current_cash    REAL NOT NULL DEFAULT 100000,
            current_equity  REAL NOT NULL DEFAULT 100000,
            currency        TEXT NOT NULL DEFAULT 'USD',
            status          TEXT NOT NULL DEFAULT 'ACTIVE',
            created_at      TEXT NOT NULL,
            updated_at      TEXT
        );

        CREATE TABLE IF NOT EXISTS paper_trading_sessions (
            id                    TEXT PRIMARY KEY,
            strategy_candidate_id TEXT NOT NULL,
            account_id            TEXT,
            status                TEXT NOT NULL DEFAULT 'CREATED',
            started_at            TEXT NOT NULL,
            ended_at              TEXT,
            initial_cash          REAL NOT NULL DEFAULT 100000,
            current_cash          REAL NOT NULL DEFAULT 100000,
            current_equity        REAL NOT NULL DEFAULT 100000,
            realized_pnl          REAL NOT NULL DEFAULT 0,
            unrealized_pnl        REAL NOT NULL DEFAULT 0,
            total_return          REAL NOT NULL DEFAULT 0,
            max_drawdown          REAL NOT NULL DEFAULT 0,
            sharpe                REAL NOT NULL DEFAULT 0,
            win_rate              REAL NOT NULL DEFAULT 0,
            profit_factor         REAL NOT NULL DEFAULT 0,
            total_trades          INTEGER NOT NULL DEFAULT 0,
            avg_trade_return      REAL NOT NULL DEFAULT 0,
            avg_holding_days      REAL NOT NULL DEFAULT 0,
            degradation           TEXT NOT NULL DEFAULT 'OK',
            notes                 TEXT,
            config                TEXT,
            last_step_at          TEXT,
            created_at            TEXT NOT NULL,
            updated_at            TEXT
        );

        CREATE TABLE IF NOT EXISTS paper_trading_signals (
            id                     TEXT PRIMARY KEY,
            session_id             TEXT NOT NULL,
            strategy_candidate_id  TEXT NOT NULL,
            symbol                 TEXT NOT NULL,
            signal_date            TEXT NOT NULL,
            signal_type            TEXT NOT NULL,
            signal_strength        REAL NOT NULL DEFAULT 1.0,
            reason                 TEXT,
            raw_indicators_json    TEXT,
            created_at             TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS paper_trading_orders (
            id                  TEXT PRIMARY KEY,
            session_id          TEXT NOT NULL,
            signal_id           TEXT,
            symbol              TEXT NOT NULL,
            side                TEXT NOT NULL,
            order_type          TEXT NOT NULL DEFAULT 'MARKET',
            quantity            REAL NOT NULL DEFAULT 0,
            requested_price     REAL NOT NULL DEFAULT 0,
            filled_price        REAL,
            status              TEXT NOT NULL DEFAULT 'CREATED',
            reject_reason       TEXT,
            simulated_fee       REAL NOT NULL DEFAULT 0,
            simulated_slippage  REAL NOT NULL DEFAULT 0,
            created_at          TEXT NOT NULL,
            filled_at           TEXT
        );

        CREATE TABLE IF NOT EXISTS paper_trading_positions (
            id                  TEXT PRIMARY KEY,
            session_id          TEXT NOT NULL,
            symbol              TEXT NOT NULL,
            quantity            REAL NOT NULL DEFAULT 0,
            avg_entry_price     REAL NOT NULL DEFAULT 0,
            current_price       REAL NOT NULL DEFAULT 0,
            market_value        REAL NOT NULL DEFAULT 0,
            unrealized_pnl      REAL NOT NULL DEFAULT 0,
            realized_pnl        REAL NOT NULL DEFAULT 0,
            stop_price          REAL,
            take_profit_price   REAL,
            max_hold_days       INTEGER,
            opened_at           TEXT NOT NULL,
            updated_at          TEXT,
            closed_at           TEXT,
            status              TEXT NOT NULL DEFAULT 'OPEN'
        );

        CREATE TABLE IF NOT EXISTS paper_trading_trades (
            id            TEXT PRIMARY KEY,
            session_id    TEXT NOT NULL,
            symbol        TEXT NOT NULL,
            side          TEXT NOT NULL DEFAULT 'SELL',
            quantity      REAL NOT NULL DEFAULT 0,
            entry_price   REAL NOT NULL DEFAULT 0,
            exit_price    REAL NOT NULL DEFAULT 0,
            entry_time    TEXT,
            exit_time     TEXT,
            gross_pnl     REAL NOT NULL DEFAULT 0,
            net_pnl       REAL NOT NULL DEFAULT 0,
            fee           REAL NOT NULL DEFAULT 0,
            slippage      REAL NOT NULL DEFAULT 0,
            return_pct    REAL NOT NULL DEFAULT 0,
            holding_days  INTEGER NOT NULL DEFAULT 0,
            exit_reason   TEXT,
            created_at    TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS paper_trading_equity_curve (
            id              TEXT PRIMARY KEY,
            session_id      TEXT NOT NULL,
            date            TEXT NOT NULL,
            cash            REAL NOT NULL DEFAULT 0,
            equity          REAL NOT NULL DEFAULT 0,
            realized_pnl    REAL NOT NULL DEFAULT 0,
            unrealized_pnl  REAL NOT NULL DEFAULT 0,
            drawdown        REAL NOT NULL DEFAULT 0,
            created_at      TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_pt_sessions_status    ON paper_trading_sessions(status);
        CREATE INDEX IF NOT EXISTS idx_pt_sessions_candidate ON paper_trading_sessions(strategy_candidate_id);
        CREATE INDEX IF NOT EXISTS idx_pt_signals_session    ON paper_trading_signals(session_id, signal_date);
        CREATE INDEX IF NOT EXISTS idx_pt_orders_session     ON paper_trading_orders(session_id);
        CREATE INDEX IF NOT EXISTS idx_pt_positions_session  ON paper_trading_positions(session_id, status);
        CREATE INDEX IF NOT EXISTS idx_pt_trades_session     ON paper_trading_trades(session_id);
        CREATE INDEX IF NOT EXISTS idx_pt_equity_session     ON paper_trading_equity_curve(session_id, date);
    """)


def _upgrade_schema_pt_v1(conn: sqlite3.Connection) -> None:
    """Phase 4.6 — persist last step error message on paper_trading_sessions."""
    _add_column_if_missing(conn, "paper_trading_sessions", "last_error", "TEXT NOT NULL DEFAULT ''")


def _upgrade_schema_pt_v2(conn: sqlite3.Connection) -> None:
    """Paper-history immutability — soft-delete markers on paper_trading_sessions.

    Additive only: existing rows read deleted_at=NULL, meaning live. The API
    never hard-deletes sessions; see soft_delete_paper_session().
    """
    _add_column_if_missing(conn, "paper_trading_sessions", "deleted_at",     "TEXT")
    _add_column_if_missing(conn, "paper_trading_sessions", "deleted_reason", "TEXT")


def _upgrade_schema_pt_v3(conn: sqlite3.Connection) -> None:
    """PASSED_WITH_WARNINGS candidates auto-promote into paper trading (flagged)
    instead of requiring human approval first — paper trading is the risk-free
    validation stage, so warnings shouldn't block entry into it. These columns
    denormalise the originating candidate's classification/warnings onto the
    session itself so every downstream view (list, detail, reports) can show
    the flag without an extra join, even if the candidate row later changes.
    """
    _add_column_if_missing(conn, "paper_trading_sessions", "origin_classification", "TEXT")
    _add_column_if_missing(conn, "paper_trading_sessions", "warning_reasons",        "TEXT")
    _add_column_if_missing(conn, "paper_trading_sessions", "has_warnings",           "INTEGER NOT NULL DEFAULT 0")


# ── Accounts ──────────────────────────────────────────────────────────────────

def create_paper_account(name: str, starting_cash: float = 100_000.0, currency: str = "USD") -> dict:
    acct_id = str(__import__("uuid").uuid4())
    now     = now_syd_iso()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO paper_trading_accounts(id,name,starting_cash,current_cash,current_equity,currency,status,created_at)"
            " VALUES(?,?,?,?,?,?,?,?)",
            (acct_id, name, starting_cash, starting_cash, starting_cash, currency, "ACTIVE", now),
        )
    return {"id": acct_id, "name": name, "starting_cash": starting_cash, "currency": currency}


# ── Sessions ──────────────────────────────────────────────────────────────────

def create_paper_session(
    strategy_candidate_id:  str,
    initial_cash:           float = 100_000.0,
    notes:                  str   = "",
    config:                 str   = "{}",
    account_id:             str | None = None,
    origin_classification:  str | None = None,
    warning_reasons:        list[str] | None = None,
) -> dict:
    sess_id      = str(__import__("uuid").uuid4())
    now          = now_syd_iso()
    has_warnings = 1 if warning_reasons else 0
    with _connect() as conn:
        conn.execute(
            """INSERT INTO paper_trading_sessions
               (id, strategy_candidate_id, account_id, status, started_at,
                initial_cash, current_cash, current_equity, notes, config, created_at,
                origin_classification, warning_reasons, has_warnings)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (sess_id, strategy_candidate_id, account_id, "CREATED", now,
             initial_cash, initial_cash, initial_cash, notes, config, now,
             origin_classification, json.dumps(warning_reasons or []), has_warnings),
        )
    return get_paper_session(sess_id)  # type: ignore[return-value]


def get_paper_sessions(status: str | None = None, limit: int = 50,
                       include_deleted: bool = False) -> list[dict]:
    conditions, params = [], []
    if status:
        conditions.append("s.status=?"); params.append(status)
    if not include_deleted:
        conditions.append("s.deleted_at IS NULL")
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    with _connect() as conn:
        rows = conn.execute(
            f"""SELECT s.*,
                       sc.name     AS candidate_name,
                       sc.universe AS candidate_universe
                FROM paper_trading_sessions s
                LEFT JOIN strategy_candidates sc
                       ON s.strategy_candidate_id = sc.id
                {where}
                ORDER BY s.started_at DESC LIMIT ?""",
            params + [limit],
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_paper_session(session_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM paper_trading_sessions WHERE id=?", (session_id,)
        ).fetchone()
    return _row_to_dict(row) if row else None


def update_paper_session(session_id: str, fields: dict) -> None:
    if not fields:
        return
    with _connect() as conn:
        set_clause = ", ".join(f"{k}=?" for k in fields)
        vals       = list(fields.values()) + [session_id]
        conn.execute(f"UPDATE paper_trading_sessions SET {set_clause} WHERE id=?", vals)


# ── Signals ───────────────────────────────────────────────────────────────────

def save_paper_signal(data: dict) -> None:
    cols  = list(data.keys())
    vals  = list(data.values())
    ph    = ", ".join("?" * len(cols))
    with _connect() as conn:
        conn.execute(
            f"INSERT OR IGNORE INTO paper_trading_signals ({', '.join(cols)}) VALUES ({ph})",
            vals,
        )


def get_paper_signals(session_id: str, limit: int = 50) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM paper_trading_signals WHERE session_id=? ORDER BY created_at DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_paper_signals_by_date(session_id: str, date: str) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM paper_trading_signals WHERE session_id=? AND signal_date=?",
            (session_id, date),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


# ── Orders ────────────────────────────────────────────────────────────────────

def save_paper_order(data: dict) -> None:
    cols = list(data.keys())
    ph   = ", ".join("?" * len(cols))
    with _connect() as conn:
        conn.execute(
            f"INSERT OR IGNORE INTO paper_trading_orders ({', '.join(cols)}) VALUES ({ph})",
            list(data.values()),
        )


def get_paper_orders(session_id: str, limit: int = 50) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM paper_trading_orders WHERE session_id=? ORDER BY created_at DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


# ── Positions ─────────────────────────────────────────────────────────────────

def save_paper_position(data: dict) -> None:
    cols = list(data.keys())
    ph   = ", ".join("?" * len(cols))
    with _connect() as conn:
        conn.execute(
            f"INSERT OR IGNORE INTO paper_trading_positions ({', '.join(cols)}) VALUES ({ph})",
            list(data.values()),
        )


def get_paper_positions(session_id: str, status: str | None = None) -> list[dict]:
    conditions, params = ["session_id=?"], [session_id]
    if status:
        conditions.append("status=?"); params.append(status)
    where = "WHERE " + " AND ".join(conditions)
    with _connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM paper_trading_positions {where} ORDER BY opened_at DESC",
            params,
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def update_paper_position(position_id: str, fields: dict) -> None:
    if not fields:
        return
    with _connect() as conn:
        set_clause = ", ".join(f"{k}=?" for k in fields)
        vals       = list(fields.values()) + [position_id]
        conn.execute(f"UPDATE paper_trading_positions SET {set_clause} WHERE id=?", vals)


# ── Trades ────────────────────────────────────────────────────────────────────

def save_paper_trade(data: dict) -> None:
    cols = list(data.keys())
    ph   = ", ".join("?" * len(cols))
    with _connect() as conn:
        conn.execute(
            f"INSERT OR IGNORE INTO paper_trading_trades ({', '.join(cols)}) VALUES ({ph})",
            list(data.values()),
        )


def get_paper_trades(session_id: str, limit: int = 200) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM paper_trading_trades WHERE session_id=? ORDER BY exit_time DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


# ── Equity curve ──────────────────────────────────────────────────────────────

def save_paper_equity_point(data: dict) -> None:
    cols = list(data.keys())
    ph   = ", ".join("?" * len(cols))
    with _connect() as conn:
        conn.execute(
            f"INSERT OR IGNORE INTO paper_trading_equity_curve ({', '.join(cols)}) VALUES ({ph})",
            list(data.values()),
        )


def get_paper_equity_curve(session_id: str) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM paper_trading_equity_curve WHERE session_id=? ORDER BY date ASC",
            (session_id,),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_paper_equity_by_date(session_id: str, date: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM paper_trading_equity_curve WHERE session_id=? AND date=? LIMIT 1",
            (session_id, date),
        ).fetchone()
    return _row_to_dict(row) if row else None


def update_paper_equity_drawdown(point_id: str, drawdown: float) -> None:
    with _connect() as conn:
        conn.execute(
            "UPDATE paper_trading_equity_curve SET drawdown=? WHERE id=?",
            (drawdown, point_id),
        )


# ── Paper-history immutability ────────────────────────────────────────────────

# Candidate-event types that record a decision derived from paper trading
# evidence. Any such event freezes ALL of the candidate's sessions: gate,
# readiness, and profitability records store only the strategy/candidate id
# and were computed from whichever session was newest at evaluation time, so
# per-session attribution is impossible and the check must be conservative.
_AUDIT_EVENT_PREFIXES = (
    "PAPER_GATE_",
    "PROMOTED_TO_",
    "PROFITABILITY_",
    "LIVE_READ",
    "IBKR_PAPER_",
    "SHADOW_",
)


def get_paper_session_references(session_id: str) -> dict[str, int]:
    """Count promotion/audit records that reference a paper session.

    Returns only nonzero counts, keyed by a human-readable source label.
    A session with any reference is part of the promotion-decision evidence
    trail and must never be deleted.
    """
    session = get_paper_session(session_id)
    if not session:
        return {}
    candidate_id = session["strategy_candidate_id"]
    like_id      = f"%{session_id}%"
    event_clause = " OR ".join("event_type LIKE ?" for _ in _AUDIT_EVENT_PREFIXES)
    event_params = tuple(f"{p}%" for p in _AUDIT_EVENT_PREFIXES)

    with _connect() as conn:
        def _count(sql: str, params: tuple) -> int:
            return int(conn.execute(sql, params).fetchone()[0])

        refs = {
            "autonomous recommendations": _count(
                "SELECT COUNT(*) FROM autonomous_recommendations WHERE session_id=?",
                (session_id,)),
            "autonomous candidate events (session id in metadata)": _count(
                "SELECT COUNT(*) FROM autonomous_candidate_events WHERE metadata_json LIKE ?",
                (like_id,)),
            "autonomous job steps (session id in result)": _count(
                "SELECT COUNT(*) FROM autonomous_job_steps WHERE result LIKE ?",
                (like_id,)),
            "gate/promotion decisions for candidate": _count(
                f"SELECT COUNT(*) FROM autonomous_candidate_events "
                f"WHERE candidate_id=? AND ({event_clause})",
                (candidate_id, *event_params)),
            "live-readiness stage evaluations for candidate": _count(
                "SELECT COUNT(*) FROM live_readiness_stages WHERE strategy_id=?",
                (candidate_id,)),
            "readiness reports for candidate": _count(
                "SELECT COUNT(*) FROM readiness_reports WHERE strategy_id=?",
                (candidate_id,)),
            "profitability validations for candidate": _count(
                "SELECT COUNT(*) FROM profitability_validations WHERE strategy_id=?",
                (candidate_id,)),
            "shadow sessions for candidate": _count(
                "SELECT COUNT(*) FROM shadow_sessions WHERE strategy_id=?",
                (candidate_id,)),
            "lifecycle transitions for candidate": _count(
                "SELECT COUNT(*) FROM lifecycle_transitions WHERE strategy_id=?",
                (candidate_id,)),
        }
    return {label: n for label, n in refs.items() if n > 0}


def soft_delete_paper_session(session_id: str, reason: str = "") -> None:
    """Mark a session deleted without touching its signals/orders/trades/equity.

    Soft-deleted sessions disappear from listings, stats, and idempotency
    checks but remain readable by id so history stays inspectable.
    """
    now = now_syd_iso()
    with _connect() as conn:
        conn.execute(
            "UPDATE paper_trading_sessions SET deleted_at=?, deleted_reason=?, updated_at=? "
            "WHERE id=? AND deleted_at IS NULL",
            (now, reason or None, now, session_id),
        )


def delete_paper_session(session_id: str) -> None:
    """HARD-delete a session and all its rows (signals, orders, positions, trades, equity).

    Maintenance-only escape hatch — no longer reachable from the API, which
    soft-deletes instead. Refuses to run while the session is referenced by
    any promotion/audit record.
    """
    refs = get_paper_session_references(session_id)
    if refs:
        raise ValueError(
            f"Refusing hard delete: paper session {session_id} is referenced by "
            f"promotion/audit records: {refs}"
        )
    with _connect() as conn:
        for table in (
            "paper_trading_equity_curve",
            "paper_trading_trades",
            "paper_trading_positions",
            "paper_trading_orders",
            "paper_trading_signals",
        ):
            conn.execute(f"DELETE FROM {table} WHERE session_id=?", (session_id,))
        conn.execute("DELETE FROM paper_trading_sessions WHERE id=?", (session_id,))


# ── Stats ─────────────────────────────────────────────────────────────────────

def get_paper_stats() -> dict:
    with _connect() as conn:
        agg = conn.execute("""
            SELECT
                COUNT(*)                                           AS total_sessions,
                SUM(CASE WHEN status='ACTIVE' THEN 1 ELSE 0 END)  AS active_sessions,
                SUM(current_equity)                                AS total_paper_equity,
                SUM(realized_pnl)                                  AS total_realized_pnl,
                SUM(unrealized_pnl)                                AS total_unrealized_pnl,
                AVG(total_return)                                  AS avg_total_return
            FROM paper_trading_sessions
            WHERE deleted_at IS NULL
        """).fetchone()

        best = conn.execute(
            "SELECT * FROM paper_trading_sessions WHERE deleted_at IS NULL "
            "ORDER BY total_return DESC LIMIT 1"
        ).fetchone()

        worst = conn.execute(
            "SELECT * FROM paper_trading_sessions WHERE deleted_at IS NULL "
            "ORDER BY total_return ASC LIMIT 1"
        ).fetchone()

        recent = conn.execute(
            "SELECT * FROM paper_trading_sessions WHERE deleted_at IS NULL "
            "ORDER BY started_at DESC LIMIT 5"
        ).fetchall()

    return {
        **(dict(agg) if agg else {}),
        "best_session":    _row_to_dict(best)   if best  else None,
        "worst_session":   _row_to_dict(worst)  if worst else None,
        "recent_sessions": [_row_to_dict(r) for r in recent],
    }


# ── Autonomous OS schema ──────────────────────────────────────────────────────

def _upgrade_schema_autonomous_os(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS autonomous_jobs (
            id              TEXT PRIMARY KEY,
            status          TEXT NOT NULL DEFAULT 'pending',
            current_step    TEXT,
            completed_steps INTEGER NOT NULL DEFAULT 0,
            total_steps     INTEGER NOT NULL DEFAULT 8,
            started_at      TEXT NOT NULL,
            completed_at    TEXT,
            error           TEXT,
            config          TEXT
        );

        CREATE TABLE IF NOT EXISTS autonomous_job_steps (
            id           TEXT PRIMARY KEY,
            job_id       TEXT NOT NULL,
            step_name    TEXT NOT NULL,
            step_index   INTEGER NOT NULL DEFAULT 0,
            status       TEXT NOT NULL DEFAULT 'pending',
            started_at   TEXT,
            completed_at TEXT,
            result       TEXT,
            error        TEXT,
            FOREIGN KEY (job_id) REFERENCES autonomous_jobs(id)
        );

        CREATE TABLE IF NOT EXISTS autonomous_daily_reports (
            id                       TEXT PRIMARY KEY,
            job_id                   TEXT,
            report_date              TEXT NOT NULL,
            generated_at             TEXT NOT NULL,
            candidates_tested        INTEGER NOT NULL DEFAULT 0,
            candidates_promoted      INTEGER NOT NULL DEFAULT 0,
            paper_sessions_updated   INTEGER NOT NULL DEFAULT 0,
            degraded_strategies      INTEGER NOT NULL DEFAULT 0,
            scanner_symbols_found    INTEGER NOT NULL DEFAULT 0,
            recommendations_created  INTEGER NOT NULL DEFAULT 0,
            summary                  TEXT,
            error_log                TEXT
        );

        CREATE TABLE IF NOT EXISTS autonomous_recommendations (
            id                  TEXT PRIMARY KEY,
            job_id              TEXT,
            created_at          TEXT NOT NULL,
            recommendation_type TEXT NOT NULL,
            candidate_id        TEXT,
            session_id          TEXT,
            title               TEXT NOT NULL,
            reason              TEXT NOT NULL,
            data                TEXT,
            status              TEXT NOT NULL DEFAULT 'pending',
            reviewed_at         TEXT,
            reviewed_by         TEXT,
            suspicion_score     REAL,
            auto_executed       INTEGER NOT NULL DEFAULT 0
        );

        CREATE INDEX IF NOT EXISTS idx_aos_jobs_status     ON autonomous_jobs(status, started_at DESC);
        CREATE INDEX IF NOT EXISTS idx_aos_steps_job       ON autonomous_job_steps(job_id, step_index);
        CREATE INDEX IF NOT EXISTS idx_aos_reports_date    ON autonomous_daily_reports(report_date DESC);
        CREATE INDEX IF NOT EXISTS idx_aos_recs_status     ON autonomous_recommendations(status, created_at DESC);
    """)


# ── Autonomous OS CRUD ────────────────────────────────────────────────────────

def create_autonomous_job(config: str = "{}") -> str:
    job_id = str(uuid.uuid4())
    now    = now_syd_iso()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO autonomous_jobs(id, status, started_at, config) VALUES(?,?,?,?)",
            (job_id, "pending", now, config),
        )
    return job_id


def update_autonomous_job(job_id: str, **fields) -> None:
    if not fields:
        return
    with _connect() as conn:
        set_clause = ", ".join(f"{k}=?" for k in fields)
        conn.execute(f"UPDATE autonomous_jobs SET {set_clause} WHERE id=?",
                     list(fields.values()) + [job_id])


def get_autonomous_job(job_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM autonomous_jobs WHERE id=?", (job_id,)).fetchone()
    return _row_to_dict(row) if row else None


def get_autonomous_jobs(limit: int = 20) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM autonomous_jobs ORDER BY started_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def create_autonomous_job_step(job_id: str, step_name: str, step_index: int) -> str:
    step_id = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            "INSERT INTO autonomous_job_steps(id, job_id, step_name, step_index, status)"
            " VALUES(?,?,?,?,?)",
            (step_id, job_id, step_name, step_index, "pending"),
        )
    return step_id


def update_autonomous_job_step(step_id: str, **fields) -> None:
    if not fields:
        return
    with _connect() as conn:
        set_clause = ", ".join(f"{k}=?" for k in fields)
        conn.execute(f"UPDATE autonomous_job_steps SET {set_clause} WHERE id=?",
                     list(fields.values()) + [step_id])


def get_autonomous_job_steps(job_id: str) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM autonomous_job_steps WHERE job_id=? ORDER BY step_index",
            (job_id,),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def save_autonomous_report(data: dict) -> str:
    report_id = str(uuid.uuid4())
    now       = now_syd_iso()
    with _connect() as conn:
        conn.execute(
            """INSERT INTO autonomous_daily_reports
               (id, job_id, report_date, generated_at, candidates_tested,
                candidates_promoted, paper_sessions_updated, degraded_strategies,
                scanner_symbols_found, recommendations_created, summary, error_log,
                dry_run, started_at, finished_at, runtime_seconds,
                gate_failure_breakdown, gate_failure_summary)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                report_id,
                data.get("job_id"),
                data.get("report_date", now[:10]),
                now,
                data.get("candidates_tested", 0),
                data.get("candidates_promoted", 0),
                data.get("paper_sessions_updated", 0),
                data.get("degraded_strategies", 0),
                data.get("scanner_symbols_found", 0),
                data.get("recommendations_created", 0),
                json.dumps(data.get("summary", {})),
                json.dumps(data.get("error_log", [])),
                int(data.get("dry_run", False)),
                data.get("started_at"),
                data.get("finished_at"),
                data.get("runtime_seconds"),
                json.dumps(data.get("gate_failure_breakdown", [])),
                json.dumps(data.get("gate_failure_summary", [])),
            ),
        )
    return report_id


def get_autonomous_reports(limit: int = 10) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM autonomous_daily_reports ORDER BY generated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_latest_autonomous_report() -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM autonomous_daily_reports ORDER BY generated_at DESC LIMIT 1"
        ).fetchone()
    return _row_to_dict(row) if row else None


def get_autonomous_report(report_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM autonomous_daily_reports WHERE id = ?", (report_id,)
        ).fetchone()
    return _row_to_dict(row) if row else None


def save_autonomous_recommendation(data: dict) -> str:
    rec_id = str(uuid.uuid4())
    now    = now_syd_iso()
    with _connect() as conn:
        conn.execute(
            """INSERT INTO autonomous_recommendations
               (id, job_id, created_at, recommendation_type, candidate_id, session_id,
                title, reason, data, status, suspicion_score, auto_executed, dry_run)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                rec_id,
                data.get("job_id"),
                now,
                data["recommendation_type"],
                data.get("candidate_id"),
                data.get("session_id"),
                data["title"],
                data["reason"],
                json.dumps(data.get("data", {})),
                data.get("status", "pending"),
                data.get("suspicion_score"),
                int(data.get("auto_executed", False)),
                int(data.get("dry_run", False)),
            ),
        )
    return rec_id


def get_autonomous_recommendations(status: str | None = None, limit: int = 50) -> list[dict]:
    conditions, params = [], []
    if status:
        conditions.append("status=?"); params.append(status)
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    with _connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM autonomous_recommendations {where} ORDER BY created_at DESC LIMIT ?",
            params + [limit],
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def update_autonomous_recommendation(rec_id: str, **fields) -> None:
    if not fields:
        return
    with _connect() as conn:
        set_clause = ", ".join(f"{k}=?" for k in fields)
        conn.execute(f"UPDATE autonomous_recommendations SET {set_clause} WHERE id=?",
                     list(fields.values()) + [rec_id])


def get_autonomous_recommendation(rec_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM autonomous_recommendations WHERE id=?", (rec_id,)
        ).fetchone()
    return _row_to_dict(row) if row else None


# ── Autonomous OS v2 schema ───────────────────────────────────────────────────

def _upgrade_schema_autonomous_os_v2(conn: sqlite3.Connection) -> None:
    # ── Extend autonomous_jobs ────────────────────────────────────────────────
    for col, defn in (
        ("dry_run",        "INTEGER NOT NULL DEFAULT 0"),
        ("heartbeat_at",   "TEXT"),
        ("timeout_at",     "TEXT"),
        ("skipped_reason", "TEXT"),
    ):
        _add_column_if_missing(conn, "autonomous_jobs", col, defn)

    # ── Extend autonomous_daily_reports ───────────────────────────────────────
    for col, defn in (
        ("dry_run",          "INTEGER NOT NULL DEFAULT 0"),
        ("started_at",       "TEXT"),
        ("finished_at",      "TEXT"),
        ("runtime_seconds",  "REAL"),
        ("report_json",      "TEXT"),
    ):
        _add_column_if_missing(conn, "autonomous_daily_reports", col, defn)

    # ── Extend autonomous_recommendations ─────────────────────────────────────
    _add_column_if_missing(conn, "autonomous_recommendations", "dry_run", "INTEGER NOT NULL DEFAULT 0")

    conn.executescript("""
        CREATE TABLE IF NOT EXISTS autonomous_schedule_config (
            id                    TEXT PRIMARY KEY DEFAULT 'default',
            enabled               INTEGER NOT NULL DEFAULT 1,
            schedule_time         TEXT NOT NULL DEFAULT '06:00',
            timezone              TEXT NOT NULL DEFAULT 'Australia/Sydney',
            max_runtime_minutes   INTEGER NOT NULL DEFAULT 120,
            allow_weekends        INTEGER NOT NULL DEFAULT 0,
            dry_run_default       INTEGER NOT NULL DEFAULT 0,
            updated_at            TEXT,
            updated_by            TEXT,
            last_scheduled_run_at TEXT,
            next_run_at           TEXT,
            last_skipped_at       TEXT,
            last_skip_reason      TEXT
        );

        INSERT OR IGNORE INTO autonomous_schedule_config(id) VALUES('default');

        CREATE TABLE IF NOT EXISTS autonomous_candidate_events (
            id            TEXT PRIMARY KEY,
            candidate_id  TEXT NOT NULL,
            event_type    TEXT NOT NULL,
            from_status   TEXT,
            to_status     TEXT,
            reason        TEXT,
            metadata_json TEXT,
            job_id        TEXT,
            dry_run       INTEGER NOT NULL DEFAULT 0,
            created_at    TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_ace_candidate ON autonomous_candidate_events(candidate_id, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_ace_job ON autonomous_candidate_events(job_id);

        CREATE TABLE IF NOT EXISTS autonomous_threshold_history (
            id                  TEXT PRIMARY KEY,
            changed_at          TEXT NOT NULL,
            changed_by          TEXT NOT NULL DEFAULT 'system',
            reason              TEXT,
            old_thresholds_json TEXT NOT NULL,
            new_thresholds_json TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS autonomous_current_thresholds (
            id          TEXT PRIMARY KEY DEFAULT 'default',
            thresholds  TEXT NOT NULL DEFAULT '{}',
            updated_at  TEXT NOT NULL,
            updated_by  TEXT NOT NULL DEFAULT 'system'
        );
    """)

    conn.execute(
        "INSERT OR IGNORE INTO autonomous_current_thresholds(id, thresholds, updated_at, updated_by) "
        "VALUES('default', '{}', ?, 'system')",
        (now_syd_iso(),),
    )


def _upgrade_schema_hygiene_v1(conn: sqlite3.Connection) -> None:
    """
    Phase 4.5 hygiene — add dry_run tracking to strategy_candidates.

    Existing rows default to dry_run=0 (production).
    Dry-run autonomous pipeline runs will mark their candidates with dry_run=1
    so they can be excluded from production flows and cleaned up separately.
    """
    _add_column_if_missing(conn, "strategy_candidates", "dry_run",               "INTEGER NOT NULL DEFAULT 0")
    _add_column_if_missing(conn, "strategy_candidates", "source_autonomous_job_id", "TEXT")
    _add_column_if_missing(conn, "strategy_candidates", "source_run_type",        "TEXT")


def _upgrade_schema_autonomous_os_v3(conn: sqlite3.Connection) -> None:
    """Full autonomous lifecycle — configurable strategy-generation volume per schedule."""
    _add_column_if_missing(conn, "autonomous_schedule_config", "n_strategies_default", "INTEGER NOT NULL DEFAULT 100")


def _upgrade_schema_autonomous_os_v4(conn: sqlite3.Connection) -> None:
    """
    Gate Failure Breakdown — structured, per-strategy rejection detail for every
    stage a candidate can be filtered out at before reaching shadow mode
    (candidate promotion gate, paper performance gate, duplicate detection,
    human-review-required), plus an aggregated failure-reason summary. Both are
    computed once in report_generation and persisted so the report is
    self-explanatory without needing to inspect logs or the DB directly.
    """
    _add_column_if_missing(conn, "autonomous_daily_reports", "gate_failure_breakdown", "TEXT")
    _add_column_if_missing(conn, "autonomous_daily_reports", "gate_failure_summary",   "TEXT")


def _upgrade_schema_ibkr_paper_v1(conn: sqlite3.Connection) -> None:
    """
    Phase 4.8 — strategy-aware IBKR paper trading operational layer.

    All new tables. One additive column on the existing reconciliation_warnings
    table (NULL = account-level, as before; populated = attributable to one
    strategy under the documented single-strategy-per-symbol assumption).
    """
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS ibkr_paper_decisions (
            id                TEXT PRIMARY KEY,
            strategy_id       TEXT NOT NULL,
            trading_date      TEXT NOT NULL,
            symbol            TEXT NOT NULL,
            signal            TEXT NOT NULL,
            signal_version    TEXT NOT NULL DEFAULT '1',
            target_position   REAL NOT NULL DEFAULT 0,
            current_position  REAL NOT NULL DEFAULT 0,
            order_side        TEXT,
            quantity          REAL NOT NULL DEFAULT 0,
            estimated_price   REAL NOT NULL DEFAULT 0,
            risk_result       TEXT NOT NULL DEFAULT '{}',
            status            TEXT NOT NULL DEFAULT 'generated',
            reason            TEXT NOT NULL DEFAULT '',
            idempotency_key   TEXT NOT NULL UNIQUE,
            created_at        TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_ibkr_decisions_strategy
            ON ibkr_paper_decisions(strategy_id, trading_date);

        -- Strategy-linked order tracking (separate from the account-wide
        -- execution_audit table, which has no strategy/trading_date semantics).
        CREATE TABLE IF NOT EXISTS ibkr_paper_orders (
            id                TEXT PRIMARY KEY,
            decision_id       TEXT NOT NULL,
            strategy_id       TEXT NOT NULL,
            trading_date      TEXT NOT NULL,
            symbol            TEXT NOT NULL,
            signal_version    TEXT NOT NULL DEFAULT '1',
            broker_order_id   TEXT NOT NULL DEFAULT '',
            local_order_id    TEXT NOT NULL,
            status            TEXT NOT NULL DEFAULT 'submitted',
            submitted_at      TEXT NOT NULL,
            raw_response      TEXT NOT NULL DEFAULT '{}',
            UNIQUE(strategy_id, symbol, trading_date, signal_version)
        );
        CREATE INDEX IF NOT EXISTS idx_ibkr_paper_orders_strategy
            ON ibkr_paper_orders(strategy_id, trading_date);

        -- Immutable, append-only broker-state snapshots (written by ibkr_paper_sync).
        CREATE TABLE IF NOT EXISTS ibkr_account_snapshots (
            id                TEXT PRIMARY KEY,
            snapshot_at       TEXT NOT NULL,
            account_id        TEXT NOT NULL DEFAULT '',
            equity            REAL NOT NULL DEFAULT 0,
            cash              REAL NOT NULL DEFAULT 0,
            positions         TEXT NOT NULL DEFAULT '[]',
            open_orders_count INTEGER NOT NULL DEFAULT 0,
            raw               TEXT NOT NULL DEFAULT '{}'
        );
        CREATE INDEX IF NOT EXISTS idx_ibkr_snapshots_ts
            ON ibkr_account_snapshots(snapshot_at DESC);

        -- One row per strategy — incrementally updated running counters consumed
        -- by ibkr_paper_performance_gate (no recompute-from-scratch each run).
        CREATE TABLE IF NOT EXISTS ibkr_paper_strategy_state (
            strategy_id                 TEXT PRIMARY KEY,
            ibkr_paper_days             INTEGER NOT NULL DEFAULT 0,
            ibkr_paper_trades           INTEGER NOT NULL DEFAULT 0,
            ibkr_paper_net_pnl          REAL NOT NULL DEFAULT 0,
            ibkr_paper_sharpe           REAL NOT NULL DEFAULT 0,
            ibkr_paper_max_drawdown     REAL NOT NULL DEFAULT 0,
            ibkr_reconciliation_clean_days INTEGER NOT NULL DEFAULT 0,
            ibkr_order_error_count      INTEGER NOT NULL DEFAULT 0,
            ibkr_fill_slippage_bps      REAL NOT NULL DEFAULT 0,
            updated_at                  TEXT
        );
    """)
    _add_column_if_missing(conn, "reconciliation_warnings", "strategy_id", "TEXT")


# ── IBKR paper decisions ──────────────────────────────────────────────────────

def save_ibkr_paper_decision(data: dict) -> str:
    """INSERT OR IGNORE on idempotency_key — returns the (possibly pre-existing) id."""
    did = data.get("id") or str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT OR IGNORE INTO ibkr_paper_decisions
               (id, strategy_id, trading_date, symbol, signal, signal_version,
                target_position, current_position, order_side, quantity,
                estimated_price, risk_result, status, reason, idempotency_key, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                did, data["strategy_id"], data["trading_date"], data["symbol"],
                data["signal"], data.get("signal_version", "1"),
                data.get("target_position", 0), data.get("current_position", 0),
                data.get("order_side"), data.get("quantity", 0),
                data.get("estimated_price", 0),
                json.dumps(data.get("risk_result", {})),
                data.get("status", "generated"), data.get("reason", ""),
                data["idempotency_key"], now_syd_iso(),
            ),
        )
        row = conn.execute(
            "SELECT id FROM ibkr_paper_decisions WHERE idempotency_key=?",
            (data["idempotency_key"],),
        ).fetchone()
    return row["id"] if row else did


def get_ibkr_paper_decision_by_key(idempotency_key: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM ibkr_paper_decisions WHERE idempotency_key=?", (idempotency_key,)
        ).fetchone()
    return _row_to_dict(row) if row else None


def update_ibkr_paper_decision(decision_id: str, **fields) -> None:
    if not fields:
        return
    with _connect() as conn:
        set_clause = ", ".join(f"{k}=?" for k in fields)
        conn.execute(
            f"UPDATE ibkr_paper_decisions SET {set_clause} WHERE id=?",
            list(fields.values()) + [decision_id],
        )


def get_ibkr_paper_decisions(
    strategy_id: str | None = None, trading_date: str | None = None, limit: int = 200
) -> list[dict]:
    conditions, params = [], []
    if strategy_id:
        conditions.append("strategy_id=?"); params.append(strategy_id)
    if trading_date:
        conditions.append("trading_date=?"); params.append(trading_date)
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    with _connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM ibkr_paper_decisions {where} ORDER BY created_at DESC LIMIT ?",
            params + [limit],
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


# ── IBKR paper orders (strategy-linked) ───────────────────────────────────────

def save_ibkr_paper_order(data: dict) -> str | None:
    """
    INSERT with the (strategy_id, symbol, trading_date, signal_version) UNIQUE
    constraint as the hard duplicate-order guard. Returns None if a matching
    order already existed (duplicate submission blocked at the DB level).
    """
    oid = data.get("id") or str(uuid.uuid4())
    with _connect() as conn:
        existing = conn.execute(
            "SELECT id FROM ibkr_paper_orders WHERE strategy_id=? AND symbol=? "
            "AND trading_date=? AND signal_version=?",
            (data["strategy_id"], data["symbol"], data["trading_date"], data.get("signal_version", "1")),
        ).fetchone()
        if existing:
            return None
        conn.execute(
            """INSERT INTO ibkr_paper_orders
               (id, decision_id, strategy_id, trading_date, symbol, signal_version,
                broker_order_id, local_order_id, status, submitted_at, raw_response)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (
                oid, data["decision_id"], data["strategy_id"], data["trading_date"],
                data["symbol"], data.get("signal_version", "1"),
                data.get("broker_order_id", ""), data["local_order_id"],
                data.get("status", "submitted"), now_syd_iso(),
                json.dumps(data.get("raw_response", {})),
            ),
        )
    return oid


def get_ibkr_paper_order(strategy_id: str, symbol: str, trading_date: str, signal_version: str = "1") -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM ibkr_paper_orders WHERE strategy_id=? AND symbol=? "
            "AND trading_date=? AND signal_version=?",
            (strategy_id, symbol, trading_date, signal_version),
        ).fetchone()
    return _row_to_dict(row) if row else None


def get_ibkr_paper_orders(strategy_id: str | None = None, status: str | None = None, limit: int = 200) -> list[dict]:
    conditions, params = [], []
    if strategy_id:
        conditions.append("strategy_id=?"); params.append(strategy_id)
    if status:
        conditions.append("status=?"); params.append(status)
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    with _connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM ibkr_paper_orders {where} ORDER BY submitted_at DESC LIMIT ?",
            params + [limit],
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def update_ibkr_paper_order_status(
    order_id: str, status: str, raw_response: dict | None = None,
    filled_quantity: float | None = None, avg_fill_price: float | None = None,
    commission: float | None = None,
) -> None:
    fields: dict = {"status": status, "updated_at": now_syd_iso()}
    if raw_response is not None:
        fields["raw_response"] = json.dumps(raw_response)
    if filled_quantity is not None:
        fields["filled_quantity"] = filled_quantity
    if avg_fill_price is not None:
        fields["avg_fill_price"] = avg_fill_price
    if commission is not None:
        fields["commission"] = commission
    set_clause = ", ".join(f"{k}=?" for k in fields)
    with _connect() as conn:
        conn.execute(
            f"UPDATE ibkr_paper_orders SET {set_clause} WHERE id=?",
            list(fields.values()) + [order_id],
        )


def update_ibkr_paper_order_status_by_broker_id(broker_order_id: str, status: str) -> bool:
    """Used by the cancel endpoint, which only has the broker's order id, not
    our local row id. Returns True if a row was updated."""
    with _connect() as conn:
        cur = conn.execute(
            "UPDATE ibkr_paper_orders SET status=?, updated_at=? WHERE broker_order_id=? AND status='submitted'",
            (status, now_syd_iso(), broker_order_id),
        )
        return cur.rowcount > 0


def save_ibkr_gateway_health_snapshot(data: dict) -> str:
    sid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT INTO ibkr_gateway_health_snapshots
               (id, snapshot_at, transport, reachable, authenticated,
                reconnect_attempts, order_submission_available, error)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (sid, now_syd_iso(),
             data.get("transport", ""),
             1 if data.get("reachable") else 0,
             1 if data.get("authenticated") else 0,
             data.get("reconnect_attempts"),
             1 if data.get("order_submission_available") else 0,
             data.get("error", "")),
        )
    return sid


def get_recent_ibkr_gateway_health_snapshots(limit: int = 10) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM ibkr_gateway_health_snapshots ORDER BY snapshot_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


# ── IBKR account snapshots (immutable) ────────────────────────────────────────

def save_ibkr_account_snapshot(data: dict) -> str:
    sid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT INTO ibkr_account_snapshots
               (id, snapshot_at, account_id, equity, cash, positions, open_orders_count, raw)
               VALUES (?,?,?,?,?,?,?,?)""",
            (
                sid, now_syd_iso(), data.get("account_id", ""),
                data.get("equity", 0), data.get("cash", 0),
                json.dumps(data.get("positions", [])),
                data.get("open_orders_count", 0),
                json.dumps(data.get("raw", {})),
            ),
        )
    return sid


def get_latest_ibkr_account_snapshot() -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM ibkr_account_snapshots ORDER BY snapshot_at DESC LIMIT 1"
        ).fetchone()
    return _row_to_dict(row) if row else None


def get_ibkr_account_snapshots(limit: int = 100) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM ibkr_account_snapshots ORDER BY snapshot_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


# ── IBKR paper strategy state (running counters) ──────────────────────────────

def get_ibkr_paper_strategy_state(strategy_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM ibkr_paper_strategy_state WHERE strategy_id=?", (strategy_id,)
        ).fetchone()
    return _row_to_dict(row) if row else None


def upsert_ibkr_paper_strategy_state(strategy_id: str, **fields) -> None:
    now = now_syd_iso()
    with _connect() as conn:
        existing = conn.execute(
            "SELECT strategy_id FROM ibkr_paper_strategy_state WHERE strategy_id=?", (strategy_id,)
        ).fetchone()
        if existing:
            if fields:
                set_clause = ", ".join(f"{k}=?" for k in fields)
                conn.execute(
                    f"UPDATE ibkr_paper_strategy_state SET {set_clause}, updated_at=? WHERE strategy_id=?",
                    list(fields.values()) + [now, strategy_id],
                )
        else:
            cols = ["strategy_id", "updated_at"] + list(fields.keys())
            vals = [strategy_id, now] + list(fields.values())
            ph = ", ".join("?" * len(cols))
            conn.execute(
                f"INSERT INTO ibkr_paper_strategy_state ({', '.join(cols)}) VALUES ({ph})",
                vals,
            )


def get_all_ibkr_paper_strategy_states(limit: int = 200) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM ibkr_paper_strategy_state ORDER BY updated_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


# ── Profitability validation (Phase 4.9) ────────────────────────────────────

def _upgrade_schema_profitability_v1(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS profitability_validations (
            id                   TEXT PRIMARY KEY,
            strategy_id          TEXT NOT NULL,
            trading_date         TEXT NOT NULL,
            source_data_type     TEXT NOT NULL DEFAULT 'NONE',
            passed               INTEGER NOT NULL DEFAULT 0,
            fail_reasons         TEXT NOT NULL DEFAULT '[]',
            gross_metrics        TEXT NOT NULL DEFAULT '{}',
            after_cost_metrics   TEXT NOT NULL DEFAULT '{}',
            walk_forward_metrics TEXT NOT NULL DEFAULT '{}',
            overfitting_metrics  TEXT NOT NULL DEFAULT '{}',
            created_at           TEXT NOT NULL,
            UNIQUE(strategy_id, trading_date)
        );
        CREATE INDEX IF NOT EXISTS idx_profitability_validations_strategy
            ON profitability_validations(strategy_id, trading_date DESC);
    """)


def save_profitability_validation(data: dict) -> str:
    """
    Idempotent by (strategy_id, trading_date): a same-day rerun UPDATEs the
    existing row (via ON CONFLICT) rather than inserting a duplicate — unlike
    readiness_reports, this is not an append-only audit log.
    """
    vid = data.get("id") or str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT INTO profitability_validations
               (id, strategy_id, trading_date, source_data_type, passed, fail_reasons,
                gross_metrics, after_cost_metrics, walk_forward_metrics, overfitting_metrics, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(strategy_id, trading_date) DO UPDATE SET
                 source_data_type=excluded.source_data_type,
                 passed=excluded.passed,
                 fail_reasons=excluded.fail_reasons,
                 gross_metrics=excluded.gross_metrics,
                 after_cost_metrics=excluded.after_cost_metrics,
                 walk_forward_metrics=excluded.walk_forward_metrics,
                 overfitting_metrics=excluded.overfitting_metrics,
                 created_at=excluded.created_at""",
            (
                vid, data["strategy_id"], data["trading_date"], data.get("source_data_type", "NONE"),
                1 if data.get("passed") else 0, json.dumps(data.get("fail_reasons", [])),
                json.dumps(data.get("gross_metrics", {})), json.dumps(data.get("after_cost_metrics", {})),
                json.dumps(data.get("walk_forward_metrics", {})), json.dumps(data.get("overfitting_metrics", {})),
                now_syd_iso(),
            ),
        )
        row = conn.execute(
            "SELECT id FROM profitability_validations WHERE strategy_id=? AND trading_date=?",
            (data["strategy_id"], data["trading_date"]),
        ).fetchone()
    return row["id"] if row else vid


def get_profitability_validation(strategy_id: str, trading_date: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM profitability_validations WHERE strategy_id=? AND trading_date=?",
            (strategy_id, trading_date),
        ).fetchone()
    return _row_to_dict(row) if row else None


def get_latest_profitability_validation(strategy_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM profitability_validations WHERE strategy_id=? ORDER BY trading_date DESC LIMIT 1",
            (strategy_id,),
        ).fetchone()
    return _row_to_dict(row) if row else None


def get_profitability_validations(strategy_id: str, limit: int = 20) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM profitability_validations WHERE strategy_id=? ORDER BY trading_date DESC LIMIT ?",
            (strategy_id, limit),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


# ── Portfolio risk, capital allocation & ledger (Phase 5.0) ─────────────────

def _upgrade_schema_portfolio_risk_v1(conn: sqlite3.Connection) -> None:
    """
    Phase 5.0 — portfolio-level capital allocation, risk limits, and an
    append-only paper-trading ledger. All new tables; no live-trading path.
    """
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS portfolio_allocations (
            id                       TEXT PRIMARY KEY,
            strategy_id              TEXT NOT NULL,
            trading_date             TEXT NOT NULL,
            recommended_capital      REAL NOT NULL DEFAULT 0,
            recommended_weight       REAL NOT NULL DEFAULT 0,
            max_position_notional    REAL NOT NULL DEFAULT 0,
            max_daily_order_notional REAL NOT NULL DEFAULT 0,
            composite_score          REAL NOT NULL DEFAULT 0,
            hard_zero                INTEGER NOT NULL DEFAULT 0,
            hard_zero_reason         TEXT NOT NULL DEFAULT '',
            allocation_reason        TEXT NOT NULL DEFAULT '[]',
            allocation_risk_flags    TEXT NOT NULL DEFAULT '[]',
            job_id                   TEXT NOT NULL DEFAULT '',
            created_at               TEXT NOT NULL,
            UNIQUE(strategy_id, trading_date)
        );
        CREATE INDEX IF NOT EXISTS idx_portfolio_allocations_date
            ON portfolio_allocations(trading_date DESC);

        CREATE TABLE IF NOT EXISTS portfolio_risk_config (
            id                      TEXT PRIMARY KEY DEFAULT 'default',
            limits_json             TEXT NOT NULL DEFAULT '{}',
            allocation_weights_json TEXT NOT NULL DEFAULT '{}',
            cash_reserve_pct        REAL NOT NULL DEFAULT 0.05,
            default_starting_capital REAL NOT NULL DEFAULT 100000.0,
            enabled                 INTEGER NOT NULL DEFAULT 1,
            updated_at              TEXT
        );
        INSERT OR IGNORE INTO portfolio_risk_config(id) VALUES('default');

        CREATE TABLE IF NOT EXISTS portfolio_risk_rejections (
            id                  TEXT PRIMARY KEY,
            job_id              TEXT NOT NULL DEFAULT '',
            trading_date        TEXT NOT NULL,
            strategy_id         TEXT,
            symbol              TEXT NOT NULL DEFAULT '',
            decision_id         TEXT,
            stage               TEXT NOT NULL,
            limit_type          TEXT NOT NULL,
            requested_notional  REAL NOT NULL DEFAULT 0,
            limit_value         REAL NOT NULL DEFAULT 0,
            reason              TEXT NOT NULL DEFAULT '',
            created_at          TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_portfolio_risk_rejections_date
            ON portfolio_risk_rejections(trading_date DESC);
        CREATE INDEX IF NOT EXISTS idx_portfolio_risk_rejections_strategy
            ON portfolio_risk_rejections(strategy_id, trading_date DESC);

        CREATE TABLE IF NOT EXISTS portfolio_ledger_entries (
            id             TEXT PRIMARY KEY,
            entry_type     TEXT NOT NULL,
            trading_date   TEXT NOT NULL,
            strategy_id    TEXT,
            symbol         TEXT NOT NULL DEFAULT '',
            order_id       TEXT,
            quantity       REAL NOT NULL DEFAULT 0,
            price          REAL NOT NULL DEFAULT 0,
            amount         REAL NOT NULL DEFAULT 0,
            dedupe_key     TEXT NOT NULL UNIQUE,
            metadata       TEXT NOT NULL DEFAULT '{}',
            created_at     TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_portfolio_ledger_date_strategy
            ON portfolio_ledger_entries(trading_date, strategy_id);
        CREATE INDEX IF NOT EXISTS idx_portfolio_ledger_order
            ON portfolio_ledger_entries(order_id);

        CREATE TABLE IF NOT EXISTS portfolio_equity_snapshots (
            id                TEXT PRIMARY KEY,
            trading_date      TEXT NOT NULL UNIQUE,
            equity            REAL NOT NULL DEFAULT 0,
            cash              REAL NOT NULL DEFAULT 0,
            gross_exposure    REAL NOT NULL DEFAULT 0,
            net_exposure      REAL NOT NULL DEFAULT 0,
            realized_pnl_cum  REAL NOT NULL DEFAULT 0,
            unrealized_pnl    REAL NOT NULL DEFAULT 0,
            daily_return      REAL NOT NULL DEFAULT 0,
            drawdown          REAL NOT NULL DEFAULT 0,
            created_at        TEXT NOT NULL,
            updated_at        TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_portfolio_equity_date
            ON portfolio_equity_snapshots(trading_date DESC);
    """)


def _upgrade_schema_alpha_gen_v1(conn: sqlite3.Connection) -> None:
    """
    Research Pipeline dashboard — per-stage funnel counts on alpha_gen_jobs
    (structure / signal quality / backtest / walk-forward / overfitting) so
    the pipeline-stage visualisation reflects what AlphaValidationPipeline
    actually did, plus per-candidate stage outcomes and a promotion timestamp.
    """
    for col, defn in (
        ("n_structure_passed",   "INTEGER NOT NULL DEFAULT 0"),
        ("n_signal_passed",      "INTEGER NOT NULL DEFAULT 0"),
        ("n_backtest_passed",    "INTEGER NOT NULL DEFAULT 0"),
        ("n_walkforward_passed", "INTEGER NOT NULL DEFAULT 0"),
        ("n_overfitting_passed", "INTEGER NOT NULL DEFAULT 0"),
        ("runtime_seconds",      "REAL"),
    ):
        _add_column_if_missing(conn, "alpha_gen_jobs", col, defn)

    _add_column_if_missing(conn, "alpha_candidates", "stages",      "TEXT")
    _add_column_if_missing(conn, "alpha_candidates", "promoted_at", "TEXT")


def _upgrade_schema_governance_v1(conn: sqlite3.Connection) -> None:
    """`strategy_lifecycles` gains a `config` JSON column so upsert_lifecycle()
    can actually persist the governance fields StrategyGovernor tracks
    (allocation_pct, max_drawdown_pct, min_sharpe, max_consecutive_losses,
    paper_start_date, paused_reason, ...) — these were being silently dropped
    because the table's original column set only covered status/metrics.
    """
    _add_column_if_missing(conn, "strategy_lifecycles", "config", "TEXT NOT NULL DEFAULT '{}'")


def _upgrade_schema_ibkr_oms_v1(conn: sqlite3.Connection) -> None:
    """Partial-fill tracking + cancellation state for ibkr_paper_orders.

    run_sync() previously inferred "filled" purely from an order's absence in
    get_open_orders(), which can't distinguish a real fill from a cancel or a
    partial fill. These columns let it persist the broker's actual reported
    fill state instead of guessing.
    """
    for col, defn in (
        ("filled_quantity", "REAL"),
        ("avg_fill_price",  "REAL"),
        ("commission",      "REAL"),
        ("updated_at",      "TEXT"),
    ):
        _add_column_if_missing(conn, "ibkr_paper_orders", col, defn)

    # execution_audit already carries commission nested inside the
    # cost_breakdown JSON blob; promote fill-level fields to top-level
    # columns too so it can double as a queryable fill ledger without a new
    # table.
    for col, defn in (
        ("filled_quantity", "REAL"),
        ("avg_fill_price",  "REAL"),
        ("commission",      "REAL"),
    ):
        _add_column_if_missing(conn, "execution_audit", col, defn)


def _upgrade_schema_ibkr_gateway_health_v1(conn: sqlite3.Connection) -> None:
    """Persisted IBKR gateway health snapshots — supervisor state that
    previously existed only in-memory (TWS client's reconnect state machine)
    and was lost on every process restart, with nothing surfaced to an
    operator when the gateway degrades.
    """
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS ibkr_gateway_health_snapshots (
            id                          TEXT PRIMARY KEY,
            snapshot_at                 TEXT NOT NULL,
            transport                   TEXT NOT NULL DEFAULT '',
            reachable                   INTEGER NOT NULL DEFAULT 0,
            authenticated               INTEGER NOT NULL DEFAULT 0,
            reconnect_attempts          INTEGER,
            order_submission_available  INTEGER NOT NULL DEFAULT 0,
            error                       TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_ibkr_gateway_health_ts
            ON ibkr_gateway_health_snapshots(snapshot_at DESC);
    """)


# ── Portfolio allocations ────────────────────────────────────────────────────

def save_portfolio_allocation(data: dict) -> str:
    """Idempotent by (strategy_id, trading_date): same-day rerun UPDATEs in place."""
    aid = data.get("id") or str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT INTO portfolio_allocations
               (id, strategy_id, trading_date, recommended_capital, recommended_weight,
                max_position_notional, max_daily_order_notional, composite_score,
                hard_zero, hard_zero_reason, allocation_reason, allocation_risk_flags,
                job_id, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(strategy_id, trading_date) DO UPDATE SET
                 recommended_capital=excluded.recommended_capital,
                 recommended_weight=excluded.recommended_weight,
                 max_position_notional=excluded.max_position_notional,
                 max_daily_order_notional=excluded.max_daily_order_notional,
                 composite_score=excluded.composite_score,
                 hard_zero=excluded.hard_zero,
                 hard_zero_reason=excluded.hard_zero_reason,
                 allocation_reason=excluded.allocation_reason,
                 allocation_risk_flags=excluded.allocation_risk_flags,
                 job_id=excluded.job_id,
                 created_at=excluded.created_at""",
            (
                aid, data["strategy_id"], data["trading_date"],
                data.get("recommended_capital", 0), data.get("recommended_weight", 0),
                data.get("max_position_notional", 0), data.get("max_daily_order_notional", 0),
                data.get("composite_score", 0),
                1 if data.get("hard_zero") else 0, data.get("hard_zero_reason", ""),
                json.dumps(data.get("allocation_reason", [])),
                json.dumps(data.get("allocation_risk_flags", [])),
                data.get("job_id", ""), now_syd_iso(),
            ),
        )
        row = conn.execute(
            "SELECT id FROM portfolio_allocations WHERE strategy_id=? AND trading_date=?",
            (data["strategy_id"], data["trading_date"]),
        ).fetchone()
    return row["id"] if row else aid


def get_portfolio_allocation(strategy_id: str, trading_date: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM portfolio_allocations WHERE strategy_id=? AND trading_date=?",
            (strategy_id, trading_date),
        ).fetchone()
    return _row_to_dict(row) if row else None


def get_latest_portfolio_allocations(trading_date: str | None = None) -> list[dict]:
    """All strategies' allocations for the given date, or the most recent date on record."""
    with _connect() as conn:
        if trading_date is None:
            row = conn.execute("SELECT MAX(trading_date) AS d FROM portfolio_allocations").fetchone()
            trading_date = row["d"] if row else None
        if trading_date is None:
            return []
        rows = conn.execute(
            "SELECT * FROM portfolio_allocations WHERE trading_date=? ORDER BY recommended_capital DESC",
            (trading_date,),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_portfolio_allocation_history(strategy_id: str, limit: int = 60) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM portfolio_allocations WHERE strategy_id=? ORDER BY trading_date DESC LIMIT ?",
            (strategy_id, limit),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


# ── Portfolio risk config ────────────────────────────────────────────────────

def get_portfolio_risk_config() -> dict:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM portfolio_risk_config WHERE id='default'").fetchone()
    return _row_to_dict(row) if row else {}


def update_portfolio_risk_config(**fields) -> None:
    if not fields:
        return
    values = [json.dumps(v) if isinstance(v, (dict, list)) else v for v in fields.values()]
    with _connect() as conn:
        set_clause = ", ".join(f"{k}=?" for k in fields)
        conn.execute(
            f"UPDATE portfolio_risk_config SET {set_clause}, updated_at=? WHERE id='default'",
            values + [now_syd_iso()],
        )


# ── Portfolio risk rejections (append-only) ─────────────────────────────────

def save_portfolio_risk_rejection(data: dict) -> str:
    rid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            """INSERT INTO portfolio_risk_rejections
               (id, job_id, trading_date, strategy_id, symbol, decision_id, stage,
                limit_type, requested_notional, limit_value, reason, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                rid, data.get("job_id", ""), data["trading_date"], data.get("strategy_id"),
                data.get("symbol", ""), data.get("decision_id"), data["stage"],
                data["limit_type"], data.get("requested_notional", 0),
                data.get("limit_value", 0), data.get("reason", ""),
                now_syd_iso(),
            ),
        )
    return rid


def get_portfolio_risk_rejections(
    strategy_id: str | None = None, trading_date: str | None = None, limit: int = 200
) -> list[dict]:
    conditions, params = [], []
    if strategy_id:
        conditions.append("strategy_id=?"); params.append(strategy_id)
    if trading_date:
        conditions.append("trading_date=?"); params.append(trading_date)
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    with _connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM portfolio_risk_rejections {where} ORDER BY created_at DESC LIMIT ?",
            params + [limit],
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


# ── Portfolio ledger (append-only, with in-place upsert for recomputed types) ─

def save_portfolio_ledger_entry(data: dict) -> str | None:
    """
    INSERT for immutable entry types (FILL/COMMISSION/REALIZED_PNL) — ignored
    (returns None) if dedupe_key already exists. UPSERT for recomputed-in-place
    types (UNREALIZED_PNL/EQUITY_SNAPSHOT-derived rows), keyed by dedupe_key.
    """
    lid = data.get("id") or str(uuid.uuid4())
    entry_type = data["entry_type"]
    recomputed = entry_type in ("UNREALIZED_PNL",)
    with _connect() as conn:
        if recomputed:
            conn.execute(
                """INSERT INTO portfolio_ledger_entries
                   (id, entry_type, trading_date, strategy_id, symbol, order_id,
                    quantity, price, amount, dedupe_key, metadata, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(dedupe_key) DO UPDATE SET
                     quantity=excluded.quantity, price=excluded.price,
                     amount=excluded.amount, metadata=excluded.metadata,
                     created_at=excluded.created_at""",
                (
                    lid, entry_type, data["trading_date"], data.get("strategy_id"),
                    data.get("symbol", ""), data.get("order_id"),
                    data.get("quantity", 0), data.get("price", 0), data.get("amount", 0),
                    data["dedupe_key"], json.dumps(data.get("metadata", {})),
                    now_syd_iso(),
                ),
            )
            row = conn.execute(
                "SELECT id FROM portfolio_ledger_entries WHERE dedupe_key=?", (data["dedupe_key"],)
            ).fetchone()
            return row["id"] if row else lid
        else:
            existing = conn.execute(
                "SELECT id FROM portfolio_ledger_entries WHERE dedupe_key=?", (data["dedupe_key"],)
            ).fetchone()
            if existing:
                return None
            conn.execute(
                """INSERT INTO portfolio_ledger_entries
                   (id, entry_type, trading_date, strategy_id, symbol, order_id,
                    quantity, price, amount, dedupe_key, metadata, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    lid, entry_type, data["trading_date"], data.get("strategy_id"),
                    data.get("symbol", ""), data.get("order_id"),
                    data.get("quantity", 0), data.get("price", 0), data.get("amount", 0),
                    data["dedupe_key"], json.dumps(data.get("metadata", {})),
                    now_syd_iso(),
                ),
            )
            return lid


def get_portfolio_ledger_entries(
    strategy_id: str | None = None, symbol: str | None = None, entry_type: str | None = None,
    start_date: str | None = None, end_date: str | None = None, limit: int = 500,
) -> list[dict]:
    conditions, params = [], []
    if strategy_id:
        conditions.append("strategy_id=?"); params.append(strategy_id)
    if symbol:
        conditions.append("symbol=?"); params.append(symbol)
    if entry_type:
        conditions.append("entry_type=?"); params.append(entry_type)
    if start_date:
        conditions.append("trading_date>=?"); params.append(start_date)
    if end_date:
        conditions.append("trading_date<=?"); params.append(end_date)
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    with _connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM portfolio_ledger_entries {where} ORDER BY trading_date DESC, created_at DESC LIMIT ?",
            params + [limit],
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_ledger_processed_order_ids() -> set[str]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT DISTINCT order_id FROM portfolio_ledger_entries "
            "WHERE entry_type='FILL' AND order_id IS NOT NULL"
        ).fetchall()
    return {r["order_id"] for r in rows}


# ── Portfolio equity snapshots ───────────────────────────────────────────────

def save_portfolio_equity_snapshot(data: dict) -> str:
    """Idempotent by trading_date: safe to recompute/overwrite same-day."""
    sid = data.get("id") or str(uuid.uuid4())
    now = now_syd_iso()
    with _connect() as conn:
        conn.execute(
            """INSERT INTO portfolio_equity_snapshots
               (id, trading_date, equity, cash, gross_exposure, net_exposure,
                realized_pnl_cum, unrealized_pnl, daily_return, drawdown, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(trading_date) DO UPDATE SET
                 equity=excluded.equity, cash=excluded.cash,
                 gross_exposure=excluded.gross_exposure, net_exposure=excluded.net_exposure,
                 realized_pnl_cum=excluded.realized_pnl_cum, unrealized_pnl=excluded.unrealized_pnl,
                 daily_return=excluded.daily_return, drawdown=excluded.drawdown,
                 updated_at=excluded.updated_at""",
            (
                sid, data["trading_date"], data.get("equity", 0), data.get("cash", 0),
                data.get("gross_exposure", 0), data.get("net_exposure", 0),
                data.get("realized_pnl_cum", 0), data.get("unrealized_pnl", 0),
                data.get("daily_return", 0), data.get("drawdown", 0), now, now,
            ),
        )
        row = conn.execute(
            "SELECT id FROM portfolio_equity_snapshots WHERE trading_date=?", (data["trading_date"],)
        ).fetchone()
    return row["id"] if row else sid


def get_latest_portfolio_equity_snapshot() -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM portfolio_equity_snapshots ORDER BY trading_date DESC LIMIT 1"
        ).fetchone()
    return _row_to_dict(row) if row else None


def get_portfolio_equity_snapshots(
    start_date: str | None = None, end_date: str | None = None, limit: int = 500,
) -> list[dict]:
    conditions, params = [], []
    if start_date:
        conditions.append("trading_date>=?"); params.append(start_date)
    if end_date:
        conditions.append("trading_date<=?"); params.append(end_date)
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    with _connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM portfolio_equity_snapshots {where} ORDER BY trading_date ASC LIMIT ?",
            params + [limit],
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


# ── Schedule config ───────────────────────────────────────────────────────────

def get_schedule_config() -> dict:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM autonomous_schedule_config WHERE id='default'").fetchone()
    return _row_to_dict(row) if row else {}


def update_schedule_config(**fields) -> None:
    if not fields:
        return
    with _connect() as conn:
        set_clause = ", ".join(f"{k}=?" for k in fields)
        conn.execute(
            f"UPDATE autonomous_schedule_config SET {set_clause} WHERE id='default'",
            list(fields.values()),
        )


# ── Candidate lifecycle events ────────────────────────────────────────────────

def save_candidate_event(data: dict) -> str:
    event_id = str(uuid.uuid4())
    now = now_syd_iso()
    with _connect() as conn:
        conn.execute(
            """INSERT INTO autonomous_candidate_events
               (id, candidate_id, event_type, from_status, to_status, reason,
                metadata_json, job_id, dry_run, created_at)
               VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (
                event_id,
                data["candidate_id"],
                data["event_type"],
                data.get("from_status"),
                data.get("to_status"),
                data.get("reason"),
                json.dumps(data.get("metadata", {})),
                data.get("job_id"),
                int(data.get("dry_run", False)),
                now,
            ),
        )
    return event_id


def get_candidate_events(candidate_id: str, limit: int = 50) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM autonomous_candidate_events WHERE candidate_id=? "
            "ORDER BY created_at DESC LIMIT ?",
            (candidate_id, limit),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def event_exists_today(candidate_id: str, event_type: str) -> bool:
    """True if a candidate event of this type was already recorded today (UTC)."""
    today = today_syd().isoformat()
    with _connect() as conn:
        row = conn.execute(
            "SELECT id FROM autonomous_candidate_events "
            "WHERE candidate_id=? AND event_type=? AND created_at LIKE ? LIMIT 1",
            (candidate_id, event_type, f"{today}%"),
        ).fetchone()
    return row is not None


def count_candidate_events(candidate_id: str, event_type: str) -> int:
    with _connect() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM autonomous_candidate_events "
            "WHERE candidate_id=? AND event_type=?",
            (candidate_id, event_type),
        ).fetchone()
    return int(row["n"]) if row else 0


def recommendation_exists_today(candidate_id: str | None, recommendation_type: str) -> bool:
    """True if a recommendation of this type for this candidate was created today (UTC).

    Unlike recommendation_exists(), this is NOT scoped to a single job_id — it guards
    against duplicate recommendations across repeated same-day pipeline runs.
    """
    today = today_syd().isoformat()
    with _connect() as conn:
        conditions = ["recommendation_type=?", "created_at LIKE ?"]
        params: list = [recommendation_type, f"{today}%"]
        if candidate_id:
            conditions.append("candidate_id=?")
            params.append(candidate_id)
        where = " AND ".join(conditions)
        row = conn.execute(
            f"SELECT id FROM autonomous_recommendations WHERE {where} LIMIT 1",
            params,
        ).fetchone()
    return row is not None


def get_strategy_candidates_created_today(
    exclude_run_id: str | None = None, exclude_dry_run: bool = True
) -> list[dict]:
    """All strategy_candidates created today (Sydney calendar date), for same-day duplicate-signature checks.

    created_at may be stored as a Sydney-offset ISO string (normal path, via
    now_syd_iso()) or as a naive UTC string (legacy rows / raw inserts, same
    ambiguity parse_syd() already exists to resolve). A raw `created_at LIKE
    'YYYY-MM-DD%'` prefix match against today_syd() silently misses rows
    whenever the naive-UTC and Sydney calendar dates diverge (i.e. every day,
    for the ~10-11 hours Sydney is ahead of UTC), so we parse each timestamp
    with parse_syd() instead of comparing raw string prefixes.
    """
    today = today_syd()
    conditions = []
    params: list = []
    if exclude_run_id:
        conditions.append("run_id != ?")
        params.append(exclude_run_id)
    if exclude_dry_run:
        conditions.append("(dry_run=0 OR dry_run IS NULL)")
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    with _connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM strategy_candidates {where}", params
        ).fetchall()
    candidates = [_row_to_dict(r) for r in rows]
    return [
        c for c in candidates
        if c.get("created_at") and parse_syd(c["created_at"]).date() == today
    ]


def get_shadow_sessions_for_strategy(strategy_id: str, status: str | None = None) -> list[dict]:
    with _connect() as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM shadow_sessions WHERE strategy_id=? AND status=? "
                "ORDER BY created_at DESC",
                (strategy_id, status),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM shadow_sessions WHERE strategy_id=? ORDER BY created_at DESC",
                (strategy_id,),
            ).fetchall()
    return [_row_to_dict(r) for r in rows]


# ── Threshold history ─────────────────────────────────────────────────────────

def get_current_thresholds() -> dict:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM autonomous_current_thresholds WHERE id='default'"
        ).fetchone()
    if not row:
        return {}
    d = _row_to_dict(row)
    # _row_to_dict auto-parses JSON strings — handle both str and already-parsed dict
    thresholds_val = d.get("thresholds") or {}
    if isinstance(thresholds_val, dict):
        return thresholds_val
    try:
        return json.loads(thresholds_val)
    except (json.JSONDecodeError, TypeError):
        return {}


def save_current_thresholds(thresholds: dict, changed_by: str = "system") -> None:
    now = now_syd_iso()
    with _connect() as conn:
        conn.execute(
            "UPDATE autonomous_current_thresholds SET thresholds=?, updated_at=?, updated_by=? WHERE id='default'",
            (json.dumps(thresholds), now, changed_by),
        )


def save_threshold_history(
    old_thresholds: dict,
    new_thresholds: dict,
    changed_by: str = "system",
    reason: str = "",
) -> str:
    history_id = str(uuid.uuid4())
    now = now_syd_iso()
    with _connect() as conn:
        conn.execute(
            """INSERT INTO autonomous_threshold_history
               (id, changed_at, changed_by, reason, old_thresholds_json, new_thresholds_json)
               VALUES(?,?,?,?,?,?)""",
            (history_id, now, changed_by, reason,
             json.dumps(old_thresholds), json.dumps(new_thresholds)),
        )
    return history_id


def get_threshold_history(limit: int = 20) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM autonomous_threshold_history ORDER BY changed_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


# ── Idempotency helpers ───────────────────────────────────────────────────────

def get_paper_sessions_for_candidate(candidate_id: str,
                                     include_deleted: bool = False) -> list[dict]:
    """Return ALL sessions (any status) for a candidate (for idempotency checks).

    Soft-deleted sessions are excluded by default: a deleted (necessarily
    unreferenced) demo session should neither block pipeline re-creation nor
    feed readiness/profitability metrics.
    """
    deleted_clause = "" if include_deleted else "AND deleted_at IS NULL "
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM paper_trading_sessions WHERE strategy_candidate_id=? "
            f"{deleted_clause}ORDER BY started_at DESC",
            (candidate_id,),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def recommendation_exists(
    job_id: str, candidate_id: str | None, recommendation_type: str
) -> bool:
    """True if a recommendation with same job+candidate+type already exists."""
    with _connect() as conn:
        conditions = ["job_id=?", "recommendation_type=?"]
        params: list = [job_id, recommendation_type]
        if candidate_id:
            conditions.append("candidate_id=?")
            params.append(candidate_id)
        where = " AND ".join(conditions)
        row = conn.execute(
            f"SELECT id FROM autonomous_recommendations WHERE {where} LIMIT 1",
            params,
        ).fetchone()
    return row is not None


# ── Heartbeat + stale recovery ────────────────────────────────────────────────

def touch_job_heartbeat(job_id: str) -> None:
    with _connect() as conn:
        conn.execute(
            "UPDATE autonomous_jobs SET heartbeat_at=? WHERE id=?",
            (now_syd_iso(), job_id),
        )


def recover_stale_jobs(max_minutes: int = 240) -> int:
    """
    Find jobs stuck in RUNNING with no heartbeat for >max_minutes.
    Mark them STALE_FAILED. Returns the number recovered.
    """
    cutoff = now_syd()
    from datetime import timedelta
    threshold_dt = (cutoff - timedelta(minutes=max_minutes)).isoformat()

    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, started_at, heartbeat_at FROM autonomous_jobs WHERE status='running'"
        ).fetchall()

    recovered = 0
    for row in rows:
        check_at = row["heartbeat_at"] or row["started_at"] or ""
        if check_at < threshold_dt:
            database_update_stale(row["id"])
            recovered += 1
    return recovered


def database_update_stale(job_id: str) -> None:
    with _connect() as conn:
        conn.execute(
            "UPDATE autonomous_jobs SET status='stale_failed', "
            "completed_at=?, error='Stale: no heartbeat within allowed window' WHERE id=?",
            (now_syd_iso(), job_id),
        )
