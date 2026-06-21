"""
Governance & Approval Framework.

Controls what the autonomous system is permitted to do without human approval.

Governance modes
─────────────────
  MANUAL           : every action requires explicit human approval
  SEMI_AUTONOMOUS  : routine operations run automatically; major actions queued
  FULLY_AUTONOMOUS : all actions within risk limits execute automatically

Approval workflow
─────────────────
  1. Action requested → submit_for_approval()
  2. Framework checks GovernanceMode → auto-approve or queue
  3. Queued items surface in UI for human review
  4. Human calls approve() or reject()
  5. Executor acts on approved item

What each mode auto-approves
─────────────────────────────
  MANUAL:           nothing
  SEMI_AUTONOMOUS:  small_rebalance, alpha_promotion, alpha_retirement,
                    decay_watchlist, decay_degraded
  FULLY_AUTONOMOUS: all of the above + live_deployment, major_rebalance,
                    large_capital_increase, retire_live_strategy
"""

from __future__ import annotations

import uuid
import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

from ..core import database

logger = logging.getLogger(__name__)


# ── Enums ─────────────────────────────────────────────────────────────────────

class GovernanceMode(StrEnum):
    MANUAL           = "manual"
    SEMI_AUTONOMOUS  = "semi_autonomous"
    FULLY_AUTONOMOUS = "fully_autonomous"


class ActionType(StrEnum):
    # Low risk — auto-approved in SEMI_AUTONOMOUS+
    ALPHA_PROMOTION       = "alpha_promotion"
    ALPHA_RETIREMENT      = "alpha_retirement"
    SMALL_REBALANCE       = "small_rebalance"      # turnover < 10%
    DECAY_WATCHLIST       = "decay_watchlist"
    DECAY_DEGRADED        = "decay_degraded"
    DECAY_PAUSE           = "decay_pause"

    # Medium risk — auto-approved in FULLY_AUTONOMOUS only
    LIVE_DEPLOYMENT       = "live_deployment"
    LARGE_CAPITAL_INCREASE = "large_capital_increase"   # > 20% increase
    MAJOR_REBALANCE       = "major_rebalance"           # turnover > 10%

    # High risk — always requires human approval
    EMERGENCY_SHUTDOWN    = "emergency_shutdown"
    RETIRE_LIVE_STRATEGY  = "retire_live_strategy"
    CONFIG_CHANGE         = "config_change"
    KILL_SWITCH           = "kill_switch"


class ApprovalStatus(StrEnum):
    PENDING   = "pending"
    APPROVED  = "approved"
    REJECTED  = "rejected"
    EXPIRED   = "expired"
    AUTO      = "auto"           # auto-approved by governance mode


# Auto-approval sets per mode
_SEMI_AUTO_ACTIONS: frozenset[ActionType] = frozenset({
    ActionType.ALPHA_PROMOTION,
    ActionType.ALPHA_RETIREMENT,
    ActionType.SMALL_REBALANCE,
    ActionType.DECAY_WATCHLIST,
    ActionType.DECAY_DEGRADED,
    ActionType.DECAY_PAUSE,
})

_FULL_AUTO_ACTIONS: frozenset[ActionType] = _SEMI_AUTO_ACTIONS | frozenset({
    ActionType.LIVE_DEPLOYMENT,
    ActionType.LARGE_CAPITAL_INCREASE,
    ActionType.MAJOR_REBALANCE,
    ActionType.RETIRE_LIVE_STRATEGY,
})

_ALWAYS_MANUAL: frozenset[ActionType] = frozenset({
    ActionType.EMERGENCY_SHUTDOWN,
    ActionType.KILL_SWITCH,
    ActionType.CONFIG_CHANGE,
})


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class ApprovalItem:
    item_id: str
    action_type: ActionType
    status: ApprovalStatus
    payload: dict                # action-specific data
    requested_by: str
    requested_at: str
    reviewed_by: str = ""
    reviewed_at: str = ""
    review_notes: str = ""

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "action_type": self.action_type.value,
            "status": self.status.value,
            "payload": self.payload,
            "requested_by": self.requested_by,
            "requested_at": self.requested_at,
            "reviewed_by": self.reviewed_by,
            "reviewed_at": self.reviewed_at,
            "review_notes": self.review_notes,
        }


# ── Framework ─────────────────────────────────────────────────────────────────

class GovernanceFramework:
    """
    Central governance authority.

    Usage
    ─────
    gf = GovernanceFramework(mode=GovernanceMode.SEMI_AUTONOMOUS)
    item = gf.submit(ActionType.ALPHA_PROMOTION, payload={...})
    if item.status == ApprovalStatus.APPROVED:
        # execute immediately
    """

    def __init__(self, mode: GovernanceMode | str = GovernanceMode.SEMI_AUTONOMOUS) -> None:
        self._mode = GovernanceMode(mode)
        logger.info("GovernanceFramework initialised in %s mode", self._mode)

    @property
    def mode(self) -> GovernanceMode:
        return self._mode

    def set_mode(self, mode: GovernanceMode | str, changed_by: str = "operator") -> None:
        old = self._mode
        self._mode = GovernanceMode(mode)
        database.save_governance_event({
            "event_type": "mode_change",
            "from_mode": old.value,
            "to_mode": self._mode.value,
            "changed_by": changed_by,
            "occurred_at": datetime.utcnow().isoformat(),
        })
        logger.info("Governance mode changed %s → %s by %s", old, self._mode, changed_by)

    def submit(
        self,
        action_type: ActionType | str,
        payload: dict,
        requested_by: str = "system",
    ) -> ApprovalItem:
        """
        Submit an action for governance review.

        Returns an ApprovalItem.  If the action is auto-approved, its status
        is APPROVED (or AUTO) and the caller can execute immediately.
        """
        at = ActionType(action_type)
        item_id = str(uuid.uuid4())
        now = datetime.utcnow().isoformat()

        auto_approved = self._should_auto_approve(at)
        status = ApprovalStatus.AUTO if auto_approved else ApprovalStatus.PENDING

        item = ApprovalItem(
            item_id=item_id,
            action_type=at,
            status=status,
            payload=payload,
            requested_by=requested_by,
            requested_at=now,
            reviewed_by="system" if auto_approved else "",
            reviewed_at=now if auto_approved else "",
            review_notes="Auto-approved by governance mode" if auto_approved else "",
        )

        database.save_governance_item(item.to_dict())

        if auto_approved:
            logger.info("Auto-approved [%s] %s", self._mode, at.value)
        else:
            logger.info("Queued for approval: %s (item_id=%s)", at.value, item_id)

        return item

    def approve(self, item_id: str, reviewed_by: str, notes: str = "") -> ApprovalItem | None:
        """Human operator approves a pending item."""
        raw = database.get_governance_item(item_id)
        if not raw:
            return None
        raw["status"] = ApprovalStatus.APPROVED.value
        raw["reviewed_by"] = reviewed_by
        raw["reviewed_at"] = datetime.utcnow().isoformat()
        raw["review_notes"] = notes
        database.update_governance_item(item_id, raw)
        logger.info("Governance item %s approved by %s", item_id, reviewed_by)
        return self._item_from_dict(raw)

    def reject(self, item_id: str, reviewed_by: str, notes: str = "") -> ApprovalItem | None:
        """Human operator rejects a pending item."""
        raw = database.get_governance_item(item_id)
        if not raw:
            return None
        raw["status"] = ApprovalStatus.REJECTED.value
        raw["reviewed_by"] = reviewed_by
        raw["reviewed_at"] = datetime.utcnow().isoformat()
        raw["review_notes"] = notes
        database.update_governance_item(item_id, raw)
        logger.info("Governance item %s rejected by %s", item_id, reviewed_by)
        return self._item_from_dict(raw)

    def pending_items(self) -> list[ApprovalItem]:
        rows = database.get_governance_items(status=ApprovalStatus.PENDING.value)
        return [self._item_from_dict(r) for r in rows]

    def recent_items(self, limit: int = 50) -> list[dict]:
        return database.get_governance_items(limit=limit)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _should_auto_approve(self, action: ActionType) -> bool:
        if action in _ALWAYS_MANUAL:
            return False
        if self._mode == GovernanceMode.FULLY_AUTONOMOUS:
            return action in _FULL_AUTO_ACTIONS
        if self._mode == GovernanceMode.SEMI_AUTONOMOUS:
            return action in _SEMI_AUTO_ACTIONS
        return False   # MANUAL: nothing auto-approved

    @staticmethod
    def _item_from_dict(d: dict) -> ApprovalItem:
        return ApprovalItem(
            item_id=d["item_id"],
            action_type=ActionType(d["action_type"]),
            status=ApprovalStatus(d["status"]),
            payload=d.get("payload", {}),
            requested_by=d.get("requested_by", ""),
            requested_at=d.get("requested_at", ""),
            reviewed_by=d.get("reviewed_by", ""),
            reviewed_at=d.get("reviewed_at", ""),
            review_notes=d.get("review_notes", ""),
        )


# ── Module-level singleton ────────────────────────────────────────────────────

_FRAMEWORK = GovernanceFramework()


def get_framework() -> GovernanceFramework:
    return _FRAMEWORK


def set_governance_mode(mode: str, by: str = "operator") -> None:
    _FRAMEWORK.set_mode(mode, by)
