"""
WorkerAI Integration.

WorkerAI is the autonomous research and improvement agent.

WorkerAI MAY:
  - Create research tasks
  - Generate performance reports
  - Suggest alpha improvements
  - Create implementation proposals
  - Submit governance approval requests

WorkerAI MAY NOT:
  - Bypass governance controls
  - Deploy unapproved code directly
  - Execute trades without approval
  - Modify risk limits unilaterally
  - Auto-approve its own proposals

All WorkerAI outputs pass through the GovernanceFramework before execution.
"""

from __future__ import annotations

import uuid
import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

from ..core import database
from ..governance.framework import GovernanceFramework, ActionType, get_framework

logger = logging.getLogger(__name__)


# ── Enums ─────────────────────────────────────────────────────────────────────

class TaskType(StrEnum):
    ALPHA_RESEARCH       = "alpha_research"
    ALPHA_IMPROVEMENT    = "alpha_improvement"
    REGIME_ANALYSIS      = "regime_analysis"
    DECAY_INVESTIGATION  = "decay_investigation"
    PORTFOLIO_REVIEW     = "portfolio_review"
    RISK_ASSESSMENT      = "risk_assessment"
    FACTOR_DISCOVERY     = "factor_discovery"
    STRATEGY_REVIEW      = "strategy_review"
    IMPLEMENTATION_PROPOSAL = "implementation_proposal"


class TaskStatus(StrEnum):
    QUEUED      = "queued"
    RUNNING     = "running"
    COMPLETED   = "completed"
    FAILED      = "failed"
    CANCELLED   = "cancelled"


class ProposalStatus(StrEnum):
    DRAFT    = "draft"
    PENDING  = "pending"    # waiting for governance approval
    APPROVED = "approved"
    REJECTED = "rejected"
    EXECUTED = "executed"


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class WorkerTask:
    task_id: str
    task_type: TaskType
    title: str
    description: str
    status: TaskStatus
    created_by: str
    assigned_to: str
    priority: int                   # 1=low, 2=medium, 3=high
    created_at: str
    started_at: str = ""
    completed_at: str = ""
    output: dict = field(default_factory=dict)
    error: str = ""
    governance_item_id: str = ""    # linked governance approval item

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "task_type": self.task_type.value,
            "title": self.title,
            "description": self.description,
            "status": self.status.value,
            "created_by": self.created_by,
            "assigned_to": self.assigned_to,
            "priority": self.priority,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "output": self.output,
            "error": self.error,
            "governance_item_id": self.governance_item_id,
        }


@dataclass
class ImplementationProposal:
    proposal_id: str
    task_id: str
    title: str
    description: str
    proposed_changes: list[dict]    # list of {component, change, rationale}
    expected_impact: dict           # {sharpe_delta, risk_delta, cost}
    status: ProposalStatus
    created_at: str
    governance_item_id: str = ""

    def to_dict(self) -> dict:
        return {
            "proposal_id": self.proposal_id,
            "task_id": self.task_id,
            "title": self.title,
            "description": self.description,
            "proposed_changes": self.proposed_changes,
            "expected_impact": self.expected_impact,
            "status": self.status.value,
            "created_at": self.created_at,
            "governance_item_id": self.governance_item_id,
        }


# ── WorkerAI ──────────────────────────────────────────────────────────────────

class WorkerAI:
    """
    Autonomous research and improvement agent.

    All outputs are routed through GovernanceFramework — WorkerAI cannot
    execute changes directly.
    """

    def __init__(
        self,
        governance: GovernanceFramework | None = None,
        agent_id: str = "worker_ai_v1",
    ) -> None:
        self._gov = governance or get_framework()
        self.agent_id = agent_id

    # ── Task management ────────────────────────────────────────────────────────

    def create_task(
        self,
        task_type: TaskType | str,
        title: str,
        description: str,
        priority: int = 2,
        created_by: str = "system",
        assigned_to: str = "worker_ai",
    ) -> WorkerTask:
        task = WorkerTask(
            task_id=str(uuid.uuid4()),
            task_type=TaskType(task_type),
            title=title,
            description=description,
            status=TaskStatus.QUEUED,
            created_by=created_by,
            assigned_to=assigned_to,
            priority=priority,
            created_at=datetime.utcnow().isoformat(),
        )
        database.save_worker_task(task.to_dict())
        logger.info("WorkerAI task created: %s (%s)", task.task_id, task.title)
        return task

    def start_task(self, task_id: str) -> WorkerTask | None:
        raw = database.get_worker_task(task_id)
        if not raw:
            return None
        raw["status"] = TaskStatus.RUNNING.value
        raw["started_at"] = datetime.utcnow().isoformat()
        database.update_worker_task(task_id, raw)
        return self._task_from_dict(raw)

    def complete_task(
        self, task_id: str, output: dict, error: str = ""
    ) -> WorkerTask | None:
        raw = database.get_worker_task(task_id)
        if not raw:
            return None
        raw["status"] = (TaskStatus.COMPLETED if not error else TaskStatus.FAILED).value
        raw["completed_at"] = datetime.utcnow().isoformat()
        raw["output"] = output
        raw["error"] = error
        database.update_worker_task(task_id, raw)
        logger.info("WorkerAI task %s completed (error=%s)", task_id, bool(error))
        return self._task_from_dict(raw)

    def list_tasks(
        self, status: str | None = None, limit: int = 50
    ) -> list[dict]:
        return database.get_worker_tasks(status=status, limit=limit)

    # ── Research outputs ───────────────────────────────────────────────────────

    def generate_alpha_research_report(
        self,
        alphas: list[dict],
        regime: str = "unknown",
        cycle_id: str = "",
    ) -> dict:
        """Produce a structured alpha research report — does NOT execute anything."""
        top = sorted(alphas, key=lambda a: a.get("quality_score", 0), reverse=True)[:10]
        worst = sorted(alphas, key=lambda a: a.get("quality_score", 0))[:5]

        promotion_candidates = [
            a["id"] for a in top if (a.get("quality_score", 0) or 0) >= 0.6
        ]
        retirement_candidates = [
            a["id"] for a in worst if (a.get("sharpe_ratio", 0) or 0) < 0
        ]

        report = {
            "report_id": str(uuid.uuid4()),
            "generated_at": datetime.utcnow().isoformat(),
            "cycle_id": cycle_id,
            "current_regime": regime,
            "total_alphas_reviewed": len(alphas),
            "top_performers": [{"id": a.get("id"), "formula": a.get("formula_str"),
                                 "score": a.get("quality_score")} for a in top],
            "promotion_candidates": promotion_candidates,
            "retirement_candidates": retirement_candidates,
            "recommendations": self._alpha_recommendations(top, worst, regime),
            "produced_by": self.agent_id,
        }
        return report

    def create_implementation_proposal(
        self,
        task_id: str,
        title: str,
        description: str,
        proposed_changes: list[dict],
        expected_impact: dict,
    ) -> ImplementationProposal:
        """
        Create an implementation proposal.

        Automatically submits to governance — WorkerAI cannot self-approve.
        """
        proposal_id = str(uuid.uuid4())
        proposal = ImplementationProposal(
            proposal_id=proposal_id,
            task_id=task_id,
            title=title,
            description=description,
            proposed_changes=proposed_changes,
            expected_impact=expected_impact,
            status=ProposalStatus.PENDING,
            created_at=datetime.utcnow().isoformat(),
        )

        # Route through governance — cannot be self-approved
        gov_item = self._gov.submit(
            action_type=ActionType.ALPHA_PROMOTION,
            payload=proposal.to_dict(),
            requested_by=self.agent_id,
        )
        proposal.governance_item_id = gov_item.item_id

        database.save_implementation_proposal(proposal.to_dict())
        logger.info(
            "Implementation proposal %s submitted (governance=%s, status=%s)",
            proposal_id, gov_item.item_id, gov_item.status,
        )
        return proposal

    def submit_alpha_promotion_request(
        self, alpha_id: str, justification: str
    ) -> str:
        """Request promotion of an alpha — routed through governance."""
        item = self._gov.submit(
            action_type=ActionType.ALPHA_PROMOTION,
            payload={"alpha_id": alpha_id, "justification": justification},
            requested_by=self.agent_id,
        )
        return item.item_id

    def submit_alpha_retirement_request(
        self, alpha_id: str, reason: str
    ) -> str:
        """Request retirement of an alpha — routed through governance."""
        item = self._gov.submit(
            action_type=ActionType.ALPHA_RETIREMENT,
            payload={"alpha_id": alpha_id, "reason": reason},
            requested_by=self.agent_id,
        )
        return item.item_id

    # ── Internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _alpha_recommendations(
        top: list[dict], worst: list[dict], regime: str
    ) -> list[str]:
        recs: list[str] = []
        if top:
            recs.append(
                f"Consider promoting {len(top)} top-performing alphas to paper trading."
            )
        if worst:
            recs.append(
                f"Review {len(worst)} underperforming alphas — {len([w for w in worst if (w.get('sharpe_ratio') or 0) < 0])} have negative Sharpe."
            )
        recs.append(f"Current regime: {regime}. Prefer regime-matched strategies.")
        return recs

    @staticmethod
    def _task_from_dict(d: dict) -> WorkerTask:
        return WorkerTask(
            task_id=d["task_id"],
            task_type=TaskType(d["task_type"]),
            title=d.get("title", ""),
            description=d.get("description", ""),
            status=TaskStatus(d["status"]),
            created_by=d.get("created_by", ""),
            assigned_to=d.get("assigned_to", ""),
            priority=d.get("priority", 2),
            created_at=d.get("created_at", ""),
            started_at=d.get("started_at", ""),
            completed_at=d.get("completed_at", ""),
            output=d.get("output", {}),
            error=d.get("error", ""),
            governance_item_id=d.get("governance_item_id", ""),
        )
