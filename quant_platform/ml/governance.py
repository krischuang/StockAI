"""
ML Model Governance — versioning, drift detection, and retraining schedule.

Model versioning
────────────────
  Every trained model gets a monotonically increasing version number.
  Old versions are retired (not deleted) when a new version is activated.
  Versions are persisted in ml_model_versions table.

Drift detection
───────────────
  Population Stability Index (PSI):
    PSI = Σ (actual% - expected%) × ln(actual% / expected%)
    PSI < 0.10 → no drift
    PSI 0.10–0.25 → moderate drift, monitor
    PSI > 0.25 → significant drift, retrain

  Kolmogorov-Smirnov test (continuous distributions):
    KS p-value < 0.05 → distribution has shifted

Feature importance tracking
────────────────────────────
  Stored per model version. Alerts if importance of top features changes > 20%.

Retraining schedule
────────────────────
  Trigger retraining if any of:
    • PSI > 0.25 on any feature
    • Days since last train > retrain_interval_days
    • Validation AUC dropped > 0.05 vs previous version
"""

import logging
import pickle
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ..core import database

logger = logging.getLogger(__name__)


# ── Drift detection ───────────────────────────────────────────────────────────

@dataclass
class DriftResult:
    feature_name: str
    psi: float
    ks_statistic: float
    ks_p_value: float
    drift_detected: bool
    severity: str           # 'none' | 'moderate' | 'significant'


@dataclass
class DriftReport:
    model_id: str
    check_date: str
    overall_psi: float
    features: list[DriftResult]
    retraining_recommended: bool
    reason: str


def compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index between two distributions."""
    if len(expected) < 10 or len(actual) < 10:
        return 0.0

    bins = np.percentile(expected, np.linspace(0, 100, n_bins + 1))
    bins[0] = -np.inf
    bins[-1] = np.inf
    bins = np.unique(bins)

    exp_counts, _ = np.histogram(expected, bins=bins)
    act_counts, _ = np.histogram(actual, bins=bins)

    exp_pct = exp_counts / exp_counts.sum() + 1e-9
    act_pct = act_counts / act_counts.sum() + 1e-9

    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


class DriftDetector:
    def __init__(self, psi_warn: float = 0.10, psi_alert: float = 0.25) -> None:
        self.psi_warn = psi_warn
        self.psi_alert = psi_alert

    def check(
        self,
        model_id: str,
        reference_features: pd.DataFrame,    # training data distribution
        current_features: pd.DataFrame,       # recent inference data
    ) -> DriftReport:
        """
        Compare feature distributions between training (reference) and recent inference.
        """
        common_cols = list(set(reference_features.columns) & set(current_features.columns))
        results: list[DriftResult] = []
        psi_values: list[float] = []

        for col in common_cols:
            ref = reference_features[col].dropna().values
            cur = current_features[col].dropna().values
            if len(ref) < 10 or len(cur) < 10:
                continue

            psi = compute_psi(ref, cur)
            ks_stat, ks_p = stats.ks_2samp(ref, cur)
            psi_values.append(psi)

            severity = "none"
            if psi >= self.psi_alert:
                severity = "significant"
            elif psi >= self.psi_warn:
                severity = "moderate"

            results.append(DriftResult(
                feature_name=col,
                psi=round(psi, 4),
                ks_statistic=round(float(ks_stat), 4),
                ks_p_value=round(float(ks_p), 4),
                drift_detected=psi >= self.psi_warn,
                severity=severity,
            ))

        overall_psi = float(np.mean(psi_values)) if psi_values else 0.0
        n_significant = sum(1 for r in results if r.severity == "significant")
        retraining = overall_psi >= self.psi_alert or n_significant >= 2

        reason = "No significant drift"
        if n_significant >= 2:
            drifted = [r.feature_name for r in results if r.severity == "significant"]
            reason = f"Significant drift in {n_significant} features: {drifted[:3]}"
        elif overall_psi >= self.psi_alert:
            reason = f"Overall PSI={overall_psi:.3f} exceeds threshold {self.psi_alert}"

        report = DriftReport(
            model_id=model_id,
            check_date=datetime.utcnow().isoformat(),
            overall_psi=round(overall_psi, 4),
            features=results,
            retraining_recommended=retraining,
            reason=reason,
        )

        # Persist drift score
        try:
            database.update_model_drift(model_id, overall_psi)
        except Exception as e:
            logger.warning("Could not persist drift score: %s", e)

        if retraining:
            logger.warning("MODEL DRIFT DETECTED — %s — %s", model_id, reason)
        else:
            logger.info("Drift check OK — overall PSI=%.4f", overall_psi)

        return report


# ── Model version manager ─────────────────────────────────────────────────────

@dataclass
class ModelVersion:
    version_id: str
    model_name: str
    version_number: int
    train_start: str
    train_end: str
    val_auc: float
    feature_importance: dict[str, float]
    status: str


class MLModelRegistry:
    """
    Manages model versioning, storage, and lifecycle.
    All models saved here are addressable by name + version.
    """

    def __init__(self, model_dir: str | Path = "quant_platform/state/models") -> None:
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.drift_detector = DriftDetector()

    def save_version(
        self,
        model_name: str,
        model_object: object,
        scaler: object,
        train_start: str,
        train_end: str,
        val_auc: float,
        feature_importance: dict[str, float],
    ) -> ModelVersion:
        # Get next version number
        active = database.get_active_model(model_name)
        next_version = (active["version"] + 1) if active else 1

        # Save artifacts
        artifact_path = self.model_dir / f"{model_name}_v{next_version}.pkl"
        with open(artifact_path, "wb") as f:
            pickle.dump({"model": model_object, "scaler": scaler,
                         "version": next_version, "trained_at": datetime.utcnow().isoformat()}, f)

        # Register in DB
        version_id = database.save_model_version(
            model_name=model_name,
            version=next_version,
            train_start=train_start,
            train_end=train_end,
            val_auc=val_auc,
            feature_importance=feature_importance,
        )

        mv = ModelVersion(
            version_id=version_id,
            model_name=model_name,
            version_number=next_version,
            train_start=train_start,
            train_end=train_end,
            val_auc=val_auc,
            feature_importance=feature_importance,
            status="active",
        )

        logger.info("Model %s v%d saved — AUC=%.4f", model_name, next_version, val_auc)
        return mv

    def load_active(self, model_name: str) -> tuple[object, object] | None:
        """Load the active model version. Returns (model, scaler) or None."""
        active = database.get_active_model(model_name)
        if not active:
            return None
        version = active["version"]
        path = self.model_dir / f"{model_name}_v{version}.pkl"
        if not path.exists():
            logger.error("Model artifact not found: %s", path)
            return None
        with open(path, "rb") as f:
            state = pickle.load(f)
        return state["model"], state["scaler"]

    def should_retrain(
        self,
        model_name: str,
        retrain_interval_days: int = 30,
        _auc_drop_threshold: float = 0.05,
    ) -> tuple[bool, str]:
        """Check if retraining is warranted. Returns (should_retrain, reason)."""
        active = database.get_active_model(model_name)
        if not active:
            return True, "No active model found"

        # Days since training
        try:
            train_end = datetime.fromisoformat(active["train_end"])
            days_since = (datetime.utcnow() - train_end).days
            if days_since > retrain_interval_days:
                return True, f"Model is {days_since} days old (limit {retrain_interval_days})"
        except Exception:
            pass

        # Drift-triggered
        drift_score = active.get("drift_score") or 0.0
        if drift_score > 0.25:
            return True, f"PSI drift score {drift_score:.3f} exceeds threshold 0.25"

        # AUC degradation (compare current version to the previous version)
        if active.get("status") == "degraded":
            return True, "Model marked as degraded"

        try:
            with database._connect() as conn:
                rows = conn.execute(
                    """SELECT val_auc FROM ml_model_versions
                       WHERE model_name=? ORDER BY version DESC LIMIT 2""",
                    (model_name,),
                ).fetchall()
            if len(rows) == 2:
                current_auc = float(rows[0]["val_auc"] or 0)
                previous_auc = float(rows[1]["val_auc"] or 0)
                drop = previous_auc - current_auc
                if drop > _auc_drop_threshold:
                    return True, (
                        f"AUC dropped {drop:.3f} (prev={previous_auc:.3f}, "
                        f"current={current_auc:.3f}, threshold={_auc_drop_threshold})"
                    )
        except Exception as e:
            logger.warning("AUC comparison query failed: %s", e)

        return False, "Model healthy"

    def check_drift(
        self,
        model_name: str,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
    ) -> DriftReport:
        active = database.get_active_model(model_name)
        if not active:
            raise ValueError(f"No active model for {model_name}")
        return self.drift_detector.check(active["id"], reference_df, current_df)

    def get_feature_importance_trend(
        self, model_name: str, top_n: int = 10
    ) -> dict[str, list[float]]:
        """Track how feature importance has evolved across versions."""
        with database._connect() as conn:
            rows = conn.execute(
                """SELECT version, feature_importance FROM ml_model_versions
                   WHERE model_name=? ORDER BY version""",
                (model_name,),
            ).fetchall()

        import json
        trend: dict[str, list[float]] = {}
        for row in rows:
            try:
                fi = json.loads(row["feature_importance"]) if isinstance(row["feature_importance"], str) \
                    else (row["feature_importance"] or {})
                for feat, imp in fi.items():
                    trend.setdefault(feat, []).append(float(imp))
            except Exception:
                pass

        # Return top N by latest importance
        if trend:
            latest_importance = {f: vals[-1] for f, vals in trend.items() if vals}
            top_features = sorted(latest_importance, key=lambda k: -latest_importance[k])[:top_n]
            return {f: trend[f] for f in top_features if f in trend}
        return {}
