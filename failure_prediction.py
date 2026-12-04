"""Associational failure-risk model (XGBoost). Output is MODEL-PREDICTED, never a causal claim."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import RANDOM_SEED

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:                                            # pragma: no cover
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAS_XGB = False


def _make_model(pos_rate: float):
    if HAS_XGB:
        return XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                             min_child_weight=3, reg_lambda=2.0, eval_metric="logloss", random_state=RANDOM_SEED,
                             n_jobs=1, verbosity=0)
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=250, random_state=RANDOM_SEED)


@dataclass
class FailurePredictor:
    target: str
    features: list = field(default_factory=list)
    model: object = None
    metrics: dict = field(default_factory=dict)
    importance: pd.DataFrame = None
    oof_risk: pd.Series = None

    def fit(self, df: pd.DataFrame, features: list | None = None) -> "FailurePredictor":
        self.features = features or [c for c in df.columns if c != self.target]
        X, y = df[self.features], df[self.target].astype(int)
        if y.sum() < 10 or (1 - y).sum() < 10:
            raise ValueError("Need at least 10 failure and 10 non-failure rows to train the predictor.")
        # blocked 5-fold: out-of-fold risk for honest historical risk curve + metrics
        n = len(df)
        edges = np.linspace(0, n, 6, dtype=int)
        oof = np.full(n, np.nan)
        for a, b in zip(edges[:-1], edges[1:]):
            te = np.arange(a, b)
            tr = np.setdiff1d(np.arange(n), te)
            if y.iloc[tr].sum() < 5:
                continue
            m = _make_model(y.mean()).fit(X.iloc[tr], y.iloc[tr])
            oof[te] = m.predict_proba(X.iloc[te])[:, 1]
        self.oof_risk = pd.Series(oof, index=df.index, name="predicted_failure_prob")
        ok = ~np.isnan(oof)
        # baseline: plain logistic regression, same folds
        lr_oof = np.full(n, np.nan)
        for a, b in zip(edges[:-1], edges[1:]):
            te = np.arange(a, b); tr = np.setdiff1d(np.arange(n), te)
            lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(X.iloc[tr], y.iloc[tr])
            lr_oof[te] = lr.predict_proba(X.iloc[te])[:, 1]
        top = oof[ok] >= np.quantile(oof[ok], 0.9)
        self.metrics = dict(
            roc_auc=float(roc_auc_score(y[ok], oof[ok])), pr_auc=float(average_precision_score(y[ok], oof[ok])),
            brier=float(brier_score_loss(y[ok], oof[ok])), base_rate=float(y.mean()),
            lift_top10=float(y[ok].values[top].mean() / max(y.mean(), 1e-9)),
            logistic_auc=float(roc_auc_score(y[ok], lr_oof[ok])), n_failures=int(y.sum()), n_rows=n,
            validation="blocked 5-fold (contiguous time blocks held out)", algo="XGBoost" if HAS_XGB else "HistGradientBoosting")
        self.model = _make_model(y.mean()).fit(X, y)
        self.importance = self._importance()
        return self

    def _importance(self) -> pd.DataFrame:
        if HAS_XGB:
            imp = self.model.get_booster().get_score(importance_type="total_gain")
            v = np.array([imp.get(f, 0.0) for f in self.features])
        else:
            v = np.zeros(len(self.features))
        v = v / v.sum() if v.sum() else v
        return pd.DataFrame(dict(variable=self.features, importance=v)).sort_values("importance", ascending=False).reset_index(drop=True)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(df[self.features])[:, 1]

    def contributions(self, row: pd.DataFrame) -> pd.DataFrame:
        """Per-feature SHAP-style contributions (log-odds) for one row. Associational, NOT causal."""
        if not HAS_XGB:
            return pd.DataFrame(columns=["variable", "contribution"])
        import xgboost as xgb
        c = self.model.get_booster().predict(xgb.DMatrix(row[self.features]), pred_contribs=True)[0]
        return pd.DataFrame(dict(variable=self.features, contribution=c[:-1])).sort_values(
            "contribution", key=abs, ascending=False).reset_index(drop=True)
