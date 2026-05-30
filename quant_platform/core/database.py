"""SQLite persistence layer for all platform state."""

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

_DB_PATH: Path | None = None


def init(path: str | Path) -> None:
    global _DB_PATH
    _DB_PATH = Path(path)
    _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _connect() as conn:
        _create_schema(conn)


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


# ── Strategies ────────────────────────────────────────────────────────────────

def upsert_strategy(name: str, strategy_type: str, parameters: dict, status: str = "research") -> str:
    sid = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO strategies(id,name,type,parameters,created_at,status) VALUES(?,?,?,?,?,?)",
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
    return rid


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
    return tid


# ── Helpers ───────────────────────────────────────────────────────────────────

def _row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    for key, val in d.items():
        if isinstance(val, str) and val.startswith(("{", "[")):
            try:
                d[key] = json.loads(val)
            except json.JSONDecodeError:
                pass
    return d
