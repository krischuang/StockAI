"""Strategy Discovery Pipeline — full generate → backtest → filter → rank cycle."""
from __future__ import annotations

import asyncio
import json
import logging

from ..core import database
from ..core.timeutils import now_syd_iso
from ..research.metrics import compute_metrics
from .backtest_runner import (
    _PRICE_CACHE,
    aggregate_across_stocks,
    download_universe_data,
    run_strategy_on_stock,
)
from .definitions import UNIVERSES, StrategyDefinition, StrategyStatus
from .filter_engine import apply_filters
from .generator import generate_candidates
from .ranker import rank_candidates, score_candidate

logger = logging.getLogger(__name__)

_COMMISSION = 0.001   # 0.10%
_SLIPPAGE   = 0.0005  # 0.05%


class StrategyDiscoveryPipeline:
    def __init__(
        self,
        filter_config:    dict | None = None,
        ranking_weights:  dict | None = None,
    ) -> None:
        self.filter_config   = filter_config
        self.ranking_weights = ranking_weights
        self._universe_map:  dict[str, list[str]] = UNIVERSES

    # ── Public entry point ────────────────────────────────────────────────────

    async def run(
        self,
        run_id:           str,
        n_strategies:     int | None = 100,
        universes:        list[str] | None = None,
        templates:        list[str] | None = None,
        universe_symbols: dict[str, list[str]] | None = None,
    ) -> None:
        database.update_sd_run(run_id, status="running", n_generated=0, n_passed=0)
        try:
            await self._run(run_id, n_strategies, universes, templates, universe_symbols)
        except Exception as exc:
            logger.exception("Pipeline %s failed: %s", run_id, exc)
            database.update_sd_run(run_id, status="failed", error=str(exc))

    # ── Internal pipeline ─────────────────────────────────────────────────────

    async def _run(
        self,
        run_id:           str,
        n_strategies:     int | None,
        universes:        list[str] | None,
        templates:        list[str] | None,
        universe_symbols: dict[str, list[str]] | None = None,
    ) -> None:
        # Dynamic universes (e.g. the daily scanner's ranked symbols) are merged
        # on top of the static UNIVERSES registry for this run only, so callers
        # can pass e.g. universes=["SCANNER_TOP"] without mutating global state.
        self._universe_map = {**UNIVERSES, **(universe_symbols or {})}

        # 1. Generate candidates
        candidates = generate_candidates(
            n=n_strategies, universes=universes, templates=templates
        )
        logger.info("[pipeline %s] Generated %d candidates", run_id, len(candidates))
        database.update_sd_run(run_id, n_generated=len(candidates))

        # 2. Download all symbol data once
        all_symbols: set[str] = set()
        for c in candidates:
            all_symbols.update(self._universe_map.get(c.universe, []))
        logger.info("[pipeline %s] Fetching data for %d symbols", run_id, len(all_symbols))
        await asyncio.to_thread(download_universe_data, list(all_symbols))

        # 3. Process each candidate (in thread pool to avoid blocking event loop)
        n_passed = 0
        passed_candidates: list[dict] = []

        for idx, strategy in enumerate(candidates):
            if idx % 20 == 0:
                logger.info(
                    "[pipeline %s] %d/%d processed, %d passed",
                    run_id, idx, len(candidates), n_passed,
                )
            row = await asyncio.to_thread(self._process_one, strategy, run_id)
            if row:
                database.save_strategy_candidate(row)
                if row.get("filter_passed"):
                    n_passed += 1
                    passed_candidates.append(row)
                    database.update_sd_run(run_id, n_passed=n_passed)

        # 4. Rank passed strategies and write ranks back to DB
        if passed_candidates:
            ranked = rank_candidates(passed_candidates, self.ranking_weights)
            for c in ranked:
                database.update_strategy_candidate_rank(
                    c["id"], c.get("rank"), c.get("ranking_score")
                )
            # Only PASSED_FILTER (no warnings) candidates can be auto-promoted.
            # PASSED_WITH_WARNINGS requires human review first.
            clean_ranked = [
                c for c in ranked
                if c.get("candidate_classification") == "PASSED_FILTER"
            ]
            for c in clean_ranked[:10]:
                database.set_strategy_candidate_status(
                    c["id"], StrategyStatus.PAPER_TRADING_CANDIDATE.value
                )

        database.update_sd_run(
            run_id,
            status="completed",
            completed_at=now_syd_iso(),
            n_passed=n_passed,
        )
        logger.info(
            "[pipeline %s] Complete — %d/%d passed",
            run_id, n_passed, len(candidates),
        )

    # ── Single-strategy processing ────────────────────────────────────────────

    def _process_one(self, strategy: StrategyDefinition, run_id: str) -> dict | None:
        symbols = self._universe_map.get(strategy.universe, [])
        if not symbols:
            return None

        # Run on each stock that has cached data
        stock_results: dict = {}
        for sym in symbols:
            ohlcv = _PRICE_CACHE.get(sym)
            if ohlcv is None or len(ohlcv) < 100:
                continue
            per = run_strategy_on_stock(sym, ohlcv, strategy)
            if per:
                stock_results[sym] = per

        if not stock_results:
            return self._make_row(
                strategy, run_id,
                period_results={}, full_equity=None, all_trades=[],
                recent_3m=0.0, passing_stocks=[],
                rejection_reasons=["No price data available for universe"],
            )

        period_results, full_equity, all_trades, recent_3m, passing_stocks = (
            aggregate_across_stocks(stock_results)
        )

        # Full-period metrics from combined equity + trade list
        from ..research.metrics import compute_metrics
        import pandas as pd
        if len(full_equity) >= 5 and all_trades:
            full_m     = compute_metrics(full_equity, all_trades)
            full_dict  = full_m.to_dict()
        else:
            full_dict  = {}

        n_stocks = len(passing_stocks)

        filter_res = apply_filters(
            full_metrics    = full_dict,
            period_results  = period_results,
            n_stocks_tested = n_stocks,
            recent_3m_return = recent_3m,
            config          = self.filter_config,
        )

        return self._make_row(
            strategy, run_id,
            period_results         = period_results,
            full_equity            = full_equity,
            all_trades             = all_trades,
            recent_3m              = recent_3m,
            passing_stocks         = passing_stocks,
            full_dict              = full_dict,
            filter_passed          = filter_res.passed,
            rejection_reasons      = filter_res.rejection_reasons,
            pass_reasons           = filter_res.pass_reasons,
            filter_diagnostics     = filter_res.filter_diagnostics,
            candidate_classification = filter_res.classification,
            warning_reasons        = filter_res.warning_reasons,
        )

    def _make_row(
        self,
        strategy:                StrategyDefinition,
        run_id:                  str,
        period_results:          dict,
        full_equity,
        all_trades:              list,
        recent_3m:               float,
        passing_stocks:          list[str],
        full_dict:               dict | None = None,
        filter_passed:           bool = False,
        rejection_reasons:       list[str] | None = None,
        pass_reasons:            list[str] | None = None,
        filter_diagnostics:      list | None = None,
        candidate_classification: str = "FAILED_FILTER",
        warning_reasons:         list[str] | None = None,
    ) -> dict:
        import pandas as pd

        full_dict          = full_dict or {}
        rejection_reasons  = rejection_reasons or []
        pass_reasons       = pass_reasons or []
        filter_diagnostics = filter_diagnostics or []
        warning_reasons    = warning_reasons or []

        score = score_candidate(
            full_metrics    = full_dict,
            period_results  = period_results,
            recent_3m_return = recent_3m,
            weights         = self.ranking_weights,
        )

        if candidate_classification == "PASSED_FILTER":
            status = StrategyStatus.PASSED_BACKTEST.value
        elif candidate_classification == "PASSED_WITH_WARNINGS":
            status = StrategyStatus.PASSED_WITH_WARNINGS.value
        else:
            status = StrategyStatus.FAILED_FILTER.value

        # Equity curve — downsample to ≤120 points
        eq_points: list[dict] = []
        if full_equity is not None and isinstance(full_equity, pd.Series) and len(full_equity) > 0:
            step = max(1, len(full_equity) // 120)
            eq_points = [
                {
                    "date":  str(d.date()) if hasattr(d, "date") else str(d),
                    "value": round(float(v), 2),
                }
                for d, v in zip(full_equity.index[::step], full_equity.values[::step])
                if not (v != v)  # filter NaN
            ]

        return {
            "id":            strategy.id,
            "run_id":        run_id,
            "name":          strategy.name,
            "universe":      strategy.universe,
            "factors":       json.dumps([f.value for f in strategy.factors]),
            "rules":         json.dumps(strategy.rules.to_dict()),
            "template":      strategy.template,
            "params":        json.dumps(strategy.params),
            "status":        status,
            "created_at":    now_syd_iso(),
            # Full-period aggregate metrics
            "total_return":      full_dict.get("total_return"),
            "cagr":              full_dict.get("cagr"),
            "max_drawdown":      full_dict.get("max_drawdown"),
            "sharpe":            full_dict.get("sharpe"),
            "sortino":           full_dict.get("sortino"),
            "win_rate":          full_dict.get("win_rate"),
            "profit_factor":     full_dict.get("profit_factor"),
            "num_trades":        full_dict.get("total_trades"),
            "avg_trade_duration": full_dict.get("avg_trade_duration"),
            # Per-period results (JSON blobs)
            "train_metrics": json.dumps(
                period_results["train"].to_dict()      if "train"      in period_results else {}
            ),
            "val_metrics":   json.dumps(
                period_results["validation"].to_dict() if "validation" in period_results else {}
            ),
            "oos_metrics":   json.dumps(
                period_results["oos"].to_dict()        if "oos"        in period_results else {}
            ),
            # Convenience blobs for reporting / future phases
            "full_metrics": json.dumps(full_dict) if full_dict else None,
            "period_metrics": json.dumps({
                "train":      period_results["train"].to_dict()      if "train"      in period_results else {},
                "validation": period_results["validation"].to_dict() if "validation" in period_results else {},
                "oos":        period_results["oos"].to_dict()        if "oos"        in period_results else {},
            }),
            # Filter
            "filter_passed":          int(filter_passed),
            "rejection_reasons":      json.dumps(rejection_reasons),
            "pass_reasons":           json.dumps(pass_reasons),
            "filter_failure_reasons": json.dumps(
                [r.to_dict() for r in filter_diagnostics]
            ),
            "candidate_classification": candidate_classification,
            "filter_warnings":        json.dumps(warning_reasons),
            "has_warnings":           int(bool(warning_reasons)),
            # Ranking
            "ranking_score":  score.total,
            "score_breakdown": json.dumps(score.to_dict()),
            "rank":           None,
            # Charts
            "equity_curve":   json.dumps(eq_points),
            # Multi-stock
            "n_stocks_tested":  len(passing_stocks),
            "passing_stocks":   json.dumps(passing_stocks),
            "recent_3m_return": recent_3m,
        }
