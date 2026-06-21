"""
P5 - Automated Research Reporter.

Generates structured research reports after each autonomous cycle.

Report sections
───────────────
  summary         : cycle stats (generated, accepted, rejected)
  top_new_alphas  : best newly discovered alphas with metrics
  worst_alphas    : decayed/retired alphas
  regime_analysis : current regime + strategy routing impact
  portfolio_impact: how top alphas affect portfolio metrics
  risk_summary    : aggregate risk across accepted alphas
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from ..core import database

logger = logging.getLogger(__name__)


@dataclass
class ResearchReport:
    report_id: str
    cycle_id: str
    generated_at: str
    summary: dict
    top_new_alphas: list[dict]
    worst_alphas: list[dict]
    regime_analysis: dict
    portfolio_impact: dict
    risk_summary: dict
    recommendations: list[str]

    def to_dict(self) -> dict:
        return {
            "report_id": self.report_id,
            "cycle_id": self.cycle_id,
            "generated_at": self.generated_at,
            "summary": self.summary,
            "top_new_alphas": self.top_new_alphas,
            "worst_alphas": self.worst_alphas,
            "regime_analysis": self.regime_analysis,
            "portfolio_impact": self.portfolio_impact,
            "risk_summary": self.risk_summary,
            "recommendations": self.recommendations,
        }


class ResearchReporter:
    """
    Assembles automated research reports from cycle results.

    Usage
    -----
    reporter = ResearchReporter()
    report = reporter.generate(cycle_job, decay_report, regime_state)
    database.save_research_report(report)
    """

    def __init__(self, top_n: int = 10) -> None:
        self.top_n = top_n

    def generate(
        self,
        cycle_job: Any,             # DiscoveryJob
        decay_report: Any | None,   # DecayReport
        regime_state: Any | None,   # RegimeState
    ) -> ResearchReport:
        report_id = str(uuid.uuid4())
        now = datetime.utcnow().isoformat()

        summary = self._build_summary(cycle_job, decay_report)
        top_new = self._build_top_alphas(cycle_job)
        worst = self._build_worst_alphas(decay_report)
        regime_analysis = self._build_regime_analysis(regime_state)
        portfolio_impact = self._build_portfolio_impact(top_new)
        risk_summary = self._build_risk_summary(cycle_job, decay_report)
        recommendations = self._build_recommendations(
            cycle_job, decay_report, regime_state
        )

        report = ResearchReport(
            report_id=report_id,
            cycle_id=getattr(cycle_job, "job_id", "unknown"),
            generated_at=now,
            summary=summary,
            top_new_alphas=top_new,
            worst_alphas=worst,
            regime_analysis=regime_analysis,
            portfolio_impact=portfolio_impact,
            risk_summary=risk_summary,
            recommendations=recommendations,
        )

        database.save_research_report(report.to_dict())
        logger.info("Research report %s generated", report_id)
        return report

    # ── Sections ───────────────────────────────────────────────────────────────

    def _build_summary(self, cycle_job: Any, decay_report: Any | None) -> dict:
        return {
            "cycle_id": getattr(cycle_job, "job_id", ""),
            "started_at": getattr(cycle_job, "started_at", ""),
            "completed_at": getattr(cycle_job, "completed_at", ""),
            "n_generated": getattr(cycle_job, "n_generated", 0),
            "n_accepted": getattr(cycle_job, "n_accepted", 0),
            "n_rejected": getattr(cycle_job, "n_rejected", 0),
            "acceptance_rate_pct": round(
                getattr(cycle_job, "n_accepted", 0)
                / max(1, getattr(cycle_job, "n_generated", 1)) * 100, 2
            ),
            "n_decaying": decay_report.n_warning if decay_report else 0,
            "n_retired_this_cycle": len(decay_report.retired_ids) if decay_report else 0,
        }

    def _build_top_alphas(self, cycle_job: Any) -> list[dict]:
        top = getattr(cycle_job, "top_alphas", [])
        return top[:self.top_n]

    def _build_worst_alphas(self, decay_report: Any | None) -> list[dict]:
        if decay_report is None:
            return []
        critical = [s for s in decay_report.signals if s.severity == "critical"]
        # Deduplicate by alpha_id
        seen: set[str] = set()
        worst: list[dict] = []
        for s in sorted(critical, key=lambda x: x.current_value):
            if s.alpha_id not in seen:
                seen.add(s.alpha_id)
                worst.append({
                    "alpha_id": s.alpha_id,
                    "signal_type": s.signal_type,
                    "current_value": round(s.current_value, 4),
                    "threshold": round(s.threshold, 4),
                    "recommendation": s.recommendation,
                })
        return worst[:self.top_n]

    def _build_regime_analysis(self, regime_state: Any | None) -> dict:
        if regime_state is None:
            return {"regime": "unknown", "confidence": 0.0}
        return {
            "regime": getattr(regime_state.regime, "value", str(regime_state.regime)),
            "confidence": round(getattr(regime_state, "confidence", 0.0), 4),
            "method": getattr(regime_state, "method", ""),
            "detected_at": getattr(regime_state, "detected_at", ""),
            "key_features": regime_state.features if hasattr(regime_state, "features") else {},
            "recent_history": (regime_state.history[-5:]
                               if hasattr(regime_state, "history") else []),
        }

    def _build_portfolio_impact(self, top_alphas: list[dict]) -> dict:
        if not top_alphas:
            return {"n_candidates": 0}

        sharpes = [a.get("sharpe", 0) or 0 for a in top_alphas]
        cagrs   = [a.get("cagr", 0) or 0 for a in top_alphas]
        dds     = [a.get("max_drawdown_pct", -100) or -100 for a in top_alphas]

        return {
            "n_candidates": len(top_alphas),
            "mean_sharpe": round(sum(sharpes) / len(sharpes), 3),
            "max_sharpe": round(max(sharpes), 3),
            "mean_cagr_pct": round(sum(cagrs) / len(cagrs), 2),
            "mean_max_drawdown_pct": round(sum(dds) / len(dds), 2),
            "top_formula": top_alphas[0].get("formula", "") if top_alphas else "",
            "top_ranking_score": top_alphas[0].get("ranking_score", 0) if top_alphas else 0,
        }

    def _build_risk_summary(
        self, cycle_job: Any, decay_report: Any | None
    ) -> dict:
        top = getattr(cycle_job, "top_alphas", [])
        mc_ruins = [a.get("mc_ruin_prob", 0) or 0 for a in top]
        wfo_passed = sum(1 for a in top if a.get("wfo_passed", False))

        return {
            "mean_mc_ruin_prob": round(sum(mc_ruins) / len(mc_ruins), 4) if mc_ruins else 0.0,
            "pct_wfo_passed": round(wfo_passed / max(1, len(top)) * 100, 2),
            "n_critical_decay_signals": (
                sum(1 for s in decay_report.signals if s.severity == "critical")
                if decay_report else 0
            ),
            "n_warning_decay_signals": (
                sum(1 for s in decay_report.signals if s.severity == "warning")
                if decay_report else 0
            ),
        }

    def _build_recommendations(
        self,
        cycle_job: Any,
        decay_report: Any | None,
        regime_state: Any | None,
    ) -> list[str]:
        recs: list[str] = []

        n_accepted = getattr(cycle_job, "n_accepted", 0)
        n_generated = getattr(cycle_job, "n_generated", 1)
        acceptance_rate = n_accepted / max(1, n_generated)

        if acceptance_rate < 0.02:
            recs.append(
                "Low acceptance rate (<2%). Consider relaxing validation thresholds "
                "or expanding the factor universe."
            )
        if n_accepted >= 5:
            recs.append(
                f"{n_accepted} new alphas passed validation. "
                "Review top candidates for portfolio inclusion."
            )

        if decay_report and decay_report.n_critical > 0:
            recs.append(
                f"{decay_report.n_critical} alphas show critical decay signals. "
                "Immediate review recommended."
            )
        if decay_report and len(decay_report.retired_ids) > 0:
            recs.append(
                f"{len(decay_report.retired_ids)} alphas auto-retired this cycle."
            )

        if regime_state is not None:
            regime_val = getattr(regime_state.regime, "value", str(regime_state.regime))
            recs.append(
                f"Current regime: {regime_val} "
                f"(confidence {regime_state.confidence:.0%}). "
                "Verify active strategies match regime routing."
            )

        if not recs:
            recs.append("All systems nominal. Continue monitoring.")

        return recs
