"""
Performance Attribution System.

Answers the fundamental question: WHERE did the PnL come from?

Attribution levels
──────────────────
  1. Strategy level   — which strategy contributed how much
  2. Asset level      — which symbols drove returns
  3. Sector level     — sector concentration in gains/losses

Reports
───────
  • Monthly attribution report (auto-generated)
  • Quarterly roll-up
  • Drawdown attribution — which strategy/asset caused each drawdown episode

All reports are persisted in the attribution_reports table.
"""

import logging
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from ..core import database

logger = logging.getLogger(__name__)

_SECTOR_MAP: dict[str, str] = {
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology",
    "GOOGL": "Communication", "META": "Communication",
    "AMZN": "Consumer Discretionary", "TSLA": "Consumer Discretionary",
    "JPM": "Financials", "BAC": "Financials", "GS": "Financials",
    "BRK-B": "Financials", "V": "Financials", "MA": "Financials",
    "JNJ": "Healthcare", "UNH": "Healthcare", "MRK": "Healthcare",
    "ABBV": "Healthcare", "TMO": "Healthcare",
    "XOM": "Energy", "CVX": "Energy",
    "PG": "Consumer Staples", "KO": "Consumer Staples", "PEP": "Consumer Staples",
    "WMT": "Consumer Staples", "COST": "Consumer Staples",
    "HD": "Consumer Discretionary", "MCD": "Consumer Discretionary",
    "CAT": "Industrials", "HON": "Industrials", "UPS": "Industrials",
    "BA": "Industrials",
}


@dataclass
class StrategyAttribution:
    strategy_id: str
    total_pnl: float
    total_return_pct: float
    num_trades: int
    win_rate: float
    contribution_pct: float    # this strategy's share of total PnL


@dataclass
class AssetAttribution:
    symbol: str
    total_pnl: float
    num_trades: int
    avg_pnl_per_trade: float
    best_trade: float
    worst_trade: float
    contribution_pct: float


@dataclass
class SectorAttribution:
    sector: str
    total_pnl: float
    num_trades: int
    contribution_pct: float


@dataclass
class AttributionReport:
    period_start: str
    period_end: str
    period_type: str
    total_pnl: float
    total_return_pct: float
    starting_nav: float
    ending_nav: float
    strategy_attribution: list[StrategyAttribution]
    asset_attribution: list[AssetAttribution]
    sector_attribution: list[SectorAttribution]
    top_winners: list[AssetAttribution]        # top 5 by PnL
    top_losers: list[AssetAttribution]         # bottom 5 by PnL

    def to_dict(self) -> dict:
        return {
            "period_start": self.period_start,
            "period_end": self.period_end,
            "period_type": self.period_type,
            "total_pnl": round(self.total_pnl, 2),
            "total_return_pct": round(self.total_return_pct * 100, 3),
            "starting_nav": round(self.starting_nav, 2),
            "ending_nav": round(self.ending_nav, 2),
            "strategies": [
                {
                    "strategy_id": s.strategy_id,
                    "pnl": round(s.total_pnl, 2),
                    "return_pct": round(s.total_return_pct * 100, 2),
                    "trades": s.num_trades,
                    "contribution_pct": round(s.contribution_pct * 100, 1),
                }
                for s in sorted(self.strategy_attribution, key=lambda x: -x.total_pnl)
            ],
            "sectors": [
                {
                    "sector": s.sector,
                    "pnl": round(s.total_pnl, 2),
                    "contribution_pct": round(s.contribution_pct * 100, 1),
                }
                for s in sorted(self.sector_attribution, key=lambda x: -x.total_pnl)
            ],
            "top_winners": [
                {"symbol": a.symbol, "pnl": round(a.total_pnl, 2)}
                for a in self.top_winners
            ],
            "top_losers": [
                {"symbol": a.symbol, "pnl": round(a.total_pnl, 2)}
                for a in self.top_losers
            ],
        }

    def print_report(self) -> None:
        print("\n" + "=" * 65)
        print(f"  PERFORMANCE ATTRIBUTION — {self.period_type.upper()}: {self.period_start} → {self.period_end}")
        print("=" * 65)
        pnl_sign = "+" if self.total_pnl >= 0 else ""
        print(f"  Total PnL       : {pnl_sign}${self.total_pnl:,.2f}  ({self.total_return_pct*100:+.2f}%)")
        print(f"  NAV             : ${self.starting_nav:,.2f} → ${self.ending_nav:,.2f}")
        print("-" * 65)

        print("  STRATEGY ATTRIBUTION:")
        for s in sorted(self.strategy_attribution, key=lambda x: -x.total_pnl):
            bar = "▓" * max(0, int(s.contribution_pct * 20))
            print(f"    {s.strategy_id[:20]:<20} {s.total_pnl:>+10,.2f}  {bar} {s.contribution_pct*100:+.0f}%")

        print("-" * 65)
        print("  SECTOR ATTRIBUTION:")
        for s in sorted(self.sector_attribution, key=lambda x: -x.total_pnl):
            print(f"    {s.sector:<22} {s.total_pnl:>+10,.2f}  ({s.contribution_pct*100:+.0f}%)")

        print("-" * 65)
        print("  TOP CONTRIBUTORS:")
        for a in self.top_winners[:3]:
            print(f"    {a.symbol:<8}  +${a.total_pnl:,.2f}  ({a.num_trades} trades)")
        print("  TOP DETRACTORS:")
        for a in self.top_losers[:3]:
            print(f"    {a.symbol:<8}  -${abs(a.total_pnl):,.2f}  ({a.num_trades} trades)")
        print("=" * 65 + "\n")


class AttributionEngine:
    def __init__(self, sector_map: dict[str, str] | None = None) -> None:
        self.sector_map = sector_map or _SECTOR_MAP

    # ── Main entry points ─────────────────────────────────────────────────────

    def generate_monthly(self, year: int, month: int,
                         nav_history: list[dict] | None = None) -> AttributionReport | None:
        start = date(year, month, 1)
        if month == 12:
            end = date(year + 1, 1, 1) - timedelta(days=1)
        else:
            end = date(year, month + 1, 1) - timedelta(days=1)

        return self._generate(
            start.isoformat(), end.isoformat(), "monthly", nav_history
        )

    def generate_current_month(self, nav_history: list[dict] | None = None) -> AttributionReport | None:
        today = date.today()
        return self.generate_monthly(today.year, today.month, nav_history)

    def generate_for_period(self, start: str, end: str,
                            period_type: str = "custom",
                            nav_history: list[dict] | None = None) -> AttributionReport | None:
        return self._generate(start, end, period_type, nav_history)

    def get_reports(self, period_type: str = "monthly", limit: int = 12) -> list[dict]:
        return database.get_attribution_reports(period_type=period_type, limit=limit)

    # ── Core computation ──────────────────────────────────────────────────────

    def _generate(self, start: str, end: str, period_type: str,
                  nav_history: list[dict] | None) -> AttributionReport | None:
        trades = self._fetch_trades(start, end)
        if not trades:
            logger.warning("No trades found for %s → %s", start, end)
            return None

        total_pnl = sum(t.get("pnl", 0.0) or 0.0 for t in trades)

        # NAV from portfolio history
        starting_nav, ending_nav = self._fetch_nav(start, end, nav_history)
        total_return = (ending_nav - starting_nav) / starting_nav if starting_nav > 0 else 0.0

        strategy_attr = self._by_strategy(trades, total_pnl)
        asset_attr = self._by_asset(trades, total_pnl)
        sector_attr = self._by_sector(asset_attr, total_pnl)

        sorted_assets = sorted(asset_attr, key=lambda a: a.total_pnl)
        top_winners = [a for a in sorted_assets if a.total_pnl > 0][-5:][::-1]
        top_losers = [a for a in sorted_assets if a.total_pnl < 0][:5]

        report = AttributionReport(
            period_start=start,
            period_end=end,
            period_type=period_type,
            total_pnl=total_pnl,
            total_return_pct=total_return,
            starting_nav=starting_nav,
            ending_nav=ending_nav,
            strategy_attribution=strategy_attr,
            asset_attribution=asset_attr,
            sector_attribution=sector_attr,
            top_winners=top_winners,
            top_losers=top_losers,
        )

        # Persist
        strategy_dict = {s.strategy_id: s.total_pnl for s in strategy_attr}
        sector_dict = {s.sector: s.total_pnl for s in sector_attr}
        asset_dict = {a.symbol: a.total_pnl for a in asset_attr}
        database.save_attribution_report(
            period_start=start, period_end=end, period_type=period_type,
            strategy_attr=strategy_dict, sector_attr=sector_dict, asset_attr=asset_dict,
            total_pnl=total_pnl, total_return_pct=total_return,
        )

        return report

    # ── Aggregation helpers ───────────────────────────────────────────────────

    def _by_strategy(self, trades: list[dict], total_pnl: float) -> list[StrategyAttribution]:
        groups: dict[str, list] = {}
        for t in trades:
            sid = t.get("strategy_id") or "unattributed"
            groups.setdefault(sid, []).append(t)

        result: list[StrategyAttribution] = []
        for sid, ts in groups.items():
            pnls = [t.get("pnl", 0.0) or 0.0 for t in ts]
            wins = [p for p in pnls if p > 0]
            strat_pnl = sum(pnls)
            avg_nav = sum(t.get("nav", 0.0) or 0.0 for t in ts) / max(len(ts), 1)
            result.append(StrategyAttribution(
                strategy_id=sid,
                total_pnl=strat_pnl,
                total_return_pct=strat_pnl / avg_nav if avg_nav > 0 else 0.0,
                num_trades=len(ts),
                win_rate=len(wins) / len(pnls) if pnls else 0.0,
                contribution_pct=strat_pnl / total_pnl if total_pnl != 0 else 0.0,
            ))
        return result

    def _by_asset(self, trades: list[dict], total_pnl: float) -> list[AssetAttribution]:
        groups: dict[str, list] = {}
        for t in trades:
            sym = t.get("symbol", "unknown")
            groups.setdefault(sym, []).append(t.get("pnl", 0.0) or 0.0)

        result: list[AssetAttribution] = []
        for sym, pnls in groups.items():
            total = sum(pnls)
            result.append(AssetAttribution(
                symbol=sym,
                total_pnl=total,
                num_trades=len(pnls),
                avg_pnl_per_trade=total / len(pnls),
                best_trade=max(pnls),
                worst_trade=min(pnls),
                contribution_pct=total / total_pnl if total_pnl != 0 else 0.0,
            ))
        return result

    def _by_sector(self, asset_attr: list[AssetAttribution],
                   total_pnl: float) -> list[SectorAttribution]:
        sectors: dict[str, dict] = {}
        for a in asset_attr:
            sector = self.sector_map.get(a.symbol, "Other")
            if sector not in sectors:
                sectors[sector] = {"pnl": 0.0, "trades": 0}
            sectors[sector]["pnl"] += a.total_pnl
            sectors[sector]["trades"] += a.num_trades

        return [
            SectorAttribution(
                sector=sector,
                total_pnl=d["pnl"],
                num_trades=d["trades"],
                contribution_pct=d["pnl"] / total_pnl if total_pnl != 0 else 0.0,
            )
            for sector, d in sectors.items()
        ]

    # ── Data fetching ─────────────────────────────────────────────────────────

    def _fetch_trades(self, start: str, end: str) -> list[dict]:
        try:
            with database._connect() as conn:
                rows = conn.execute(
                    """SELECT t.*, sp.nav as nav FROM trades t
                       LEFT JOIN strategy_daily_pnl sp
                         ON t.strategy_id = sp.strategy_id
                        AND DATE(t.executed_at) = sp.date
                       WHERE DATE(t.executed_at) BETWEEN ? AND ?
                         AND t.pnl IS NOT NULL""",
                    (start, end),
                ).fetchall()
            return [dict(r) for r in rows]
        except Exception as exc:
            logger.warning("Trade fetch with JOIN failed (%s), falling back to trades-only query", exc)
            with database._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM trades WHERE DATE(executed_at) BETWEEN ? AND ? AND pnl IS NOT NULL",
                    (start, end),
                ).fetchall()
            return [dict(r) for r in rows]

    def _fetch_nav(self, start: str, end: str,
                   nav_history: list[dict] | None) -> tuple[float, float]:
        if nav_history:
            df = pd.DataFrame(nav_history).sort_values("date")
            start_rows = df[df["date"] <= start]
            end_rows = df[df["date"] <= end]
            s_nav = float(start_rows["nav"].iloc[-1]) if not start_rows.empty else 0.0
            e_nav = float(end_rows["nav"].iloc[-1]) if not end_rows.empty else 0.0
            return s_nav, e_nav
        # Try database
        history = database.get_portfolio_history(limit=500)
        if not history:
            return 0.0, 0.0
        df = pd.DataFrame(history).sort_values("date")
        start_rows = df[df["date"] <= start]
        end_rows = df[df["date"] <= end]
        s_nav = float(start_rows["nav"].iloc[-1]) if not start_rows.empty else 0.0
        e_nav = float(end_rows["nav"].iloc[-1]) if not end_rows.empty else 0.0
        return s_nav, e_nav
