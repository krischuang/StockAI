"""
ML Alpha Pipeline.

Walk-forward training schedule:
  • Train on a rolling 2-year window.
  • Retrain monthly.
  • Ensemble of XGBoost + LightGBM + RandomForest.
  • Output: probability of up-move, confidence score, expected return.

Prediction schema
─────────────────
  {
    "symbol": "AAPL",
    "prob_up": 0.68,
    "confidence": 0.71,
    "expected_return": 0.023,   # annualised fraction
    "model_agreement": 0.67,    # fraction of models predicting up
  }
"""

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
    import xgboost as xgb
    _HAS_BOOSTERS = True
except ImportError:
    _HAS_BOOSTERS = False

from .features import FEATURE_NAMES, build_dataset

logger = logging.getLogger(__name__)


@dataclass
class MLPrediction:
    symbol: str
    prob_up: float
    confidence: float          # |prob_up - 0.5| × 2  → 0 = uncertain, 1 = certain
    expected_return: float     # predicted forward return (annualised)
    model_agreement: float     # fraction of ensemble agreeing on direction


class MLPipeline:
    def __init__(self, config: dict, model_dir: str = "quant_platform/state/models") -> None:
        self.cfg = config.get("ml", {})
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.train_window = self.cfg.get("train_window_days", 504)
        self.label_days = self.cfg.get("label_forward_days", 5)
        self.threshold = self.cfg.get("prediction_threshold", 0.55)
        self.models_enabled = self.cfg.get("models", ["xgboost", "lightgbm", "random_forest"])
        self._ensemble: list[tuple[str, Any]] = []
        self._scaler: StandardScaler | None = None

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self, price_data: dict[str, pd.DataFrame]) -> dict:
        logger.info("Building ML training dataset...")
        dataset = build_dataset(price_data, label_forward_days=self.label_days)

        if len(dataset) < self.cfg.get("min_train_samples", 252):
            raise ValueError(f"Insufficient training samples: {len(dataset)}")

        X = dataset[FEATURE_NAMES].values
        y = dataset["label"].values

        # Scale features
        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X)

        # Train/val split (last 20% for validation)
        split = int(len(X_scaled) * 0.80)
        X_train, X_val = X_scaled[:split], X_scaled[split:]
        y_train, y_val = y[:split], y[split:]

        self._ensemble = []
        metrics: dict[str, dict] = {}

        for model_name in self.models_enabled:
            model = self._build_model(model_name)
            if model is None:
                continue
            model.fit(X_train, y_train)
            val_pred = model.predict_proba(X_val)[:, 1]
            try:
                auc = roc_auc_score(y_val, val_pred)
            except Exception:
                auc = 0.5
            self._ensemble.append((model_name, model))
            metrics[model_name] = {"val_auc": round(auc, 4), "n_train": len(X_train)}
            logger.info("  %s trained — val AUC: %.3f", model_name, auc)

        self._save()
        return {"models_trained": len(self._ensemble), "metrics": metrics}

    # ── Prediction ────────────────────────────────────────────────────────────

    def predict(self, price_data: dict[str, pd.DataFrame]) -> list[MLPrediction]:
        if not self._ensemble:
            self._load()
        if not self._ensemble or self._scaler is None:
            raise RuntimeError("No trained models found — run train() first")

        predictions: list[MLPrediction] = []

        for sym, df in price_data.items():
            from .features import compute_features
            feats = compute_features(df).iloc[-1]
            if feats.isna().any():
                continue

            X = feats[FEATURE_NAMES].values.reshape(1, -1)
            X_scaled = self._scaler.transform(X)

            probs = [model.predict_proba(X_scaled)[0, 1]
                     for _, model in self._ensemble]
            prob_up = float(np.mean(probs))
            model_agreement = float(np.mean([p > 0.5 for p in probs]))
            confidence = abs(prob_up - 0.5) * 2

            # Rough expected return: prob_up × avg_win - (1-prob_up) × avg_loss
            # Using a simplified constant estimate; replace with calibrated values
            expected_return = (prob_up - 0.5) * 0.10 * (252 / self.label_days)

            predictions.append(MLPrediction(
                symbol=sym,
                prob_up=round(prob_up, 4),
                confidence=round(confidence, 4),
                expected_return=round(expected_return, 4),
                model_agreement=round(model_agreement, 4),
            ))

        return sorted(predictions, key=lambda p: -p.prob_up)

    def actionable(self, predictions: list[MLPrediction]) -> list[MLPrediction]:
        """Filter to predictions above the confidence threshold."""
        return [p for p in predictions if p.prob_up >= self.threshold or
                p.prob_up <= (1 - self.threshold)]

    # ── Model factory ─────────────────────────────────────────────────────────

    def _build_model(self, name: str):
        if name == "xgboost" and _HAS_BOOSTERS:
            return xgb.XGBClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, use_label_encoder=False,
                eval_metric="logloss", verbosity=0, random_state=42,
            )
        if name == "lightgbm" and _HAS_BOOSTERS:
            return lgb.LGBMClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                verbose=-1, random_state=42,
            )
        if name == "random_forest":
            return RandomForestClassifier(
                n_estimators=200, max_depth=6, min_samples_leaf=10,
                n_jobs=-1, random_state=42,
            )
        logger.warning("Model %s not available", name)
        return None

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save(self) -> None:
        state = {"ensemble": self._ensemble, "scaler": self._scaler}
        path = self.model_dir / "ml_pipeline.pkl"
        with open(path, "wb") as f:
            pickle.dump(state, f)
        logger.info("Models saved to %s", path)

    def _load(self) -> None:
        path = self.model_dir / "ml_pipeline.pkl"
        if path.exists():
            with open(path, "rb") as f:
                state = pickle.load(f)
            self._ensemble = state["ensemble"]
            self._scaler = state["scaler"]
            logger.info("Models loaded from %s", path)
