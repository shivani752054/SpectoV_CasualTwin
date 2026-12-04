"""CausalTwinEngine: one object that owns every fitted component and exposes the backend API used by the UI."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import DISCOVERY_DEFAULTS, EFFECT_BOOTSTRAP, ENSEMBLE_SIZE, RANDOM_SEED, TARGET_COL
from models.causal_discovery import DiscoveryResult, compare_to_truth, diff_graphs, discover
from models.causal_inference import CausalEffectAnalyzer, scm_effect_table
from models.failure_prediction import FailurePredictor
from models.intervention_simulator import (Intervention, SimulationResult, SimulatorEnsemble, StructuralCausalModel,
                                           run_simulation)
from models.recommendation_engine import RecommendationEngine, RecommendationResult

WINDOWS = {
    "high_risk": "Highest-risk 10% of hours (stress conditions)",
    "latest_24h": "Latest 24 hours",
    "latest_7d": "Latest 7 days",
    "all": "Entire history",
}


@dataclass
class TwinParams:
    alpha: float = DISCOVERY_DEFAULTS["alpha"]
    max_depth: int = DISCOVERY_DEFAULTS["max_depth"]
    n_bootstrap: int = DISCOVERY_DEFAULTS["n_bootstrap"]
    min_stability: float = DISCOVERY_DEFAULTS["min_stability"]
    ensemble_size: int = ENSEMBLE_SIZE
    effect_boot: int = 30
    tiers: dict | None = None

    def key(self) -> tuple:
        return (self.alpha, self.max_depth, self.n_bootstrap, self.min_stability, self.ensemble_size, self.effect_boot,
                tuple(sorted((self.tiers or {}).items())))


class CausalTwinEngine:
    def __init__(self, df: pd.DataFrame, target: str = TARGET_COL, params: TwinParams | None = None,
                 events: pd.DataFrame | None = None, synthetic: bool = False):
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' is missing.")
        self.df, self.target, self.params = df.copy(), target, params or TwinParams()
        self.events, self.synthetic = events, synthetic
        self.predictor = self.discovery = self.scm = self.ensemble = self.analyzer = None
        self.effects: pd.DataFrame | None = None
        self.timings: dict = {}
        self.graph_history: list = []
        self._rec_cache: dict = {}

    # ------------------------------------------------------------------ fitting
    def fit(self, progress=None) -> "CausalTwinEngine":
        def step(msg, frac):
            if progress:
                progress(msg, frac)
        p, t0 = self.params, time.time()
        step("Training failure-risk model (XGBoost, blocked CV)…", 0.05)
        self.predictor = FailurePredictor(self.target).fit(self.df)
        self.timings["predictor"] = time.time() - t0
        step("Discovering causal graph (tiered PC + block bootstrap)…", 0.25)
        t1 = time.time()
        prev = self.discovery
        self.discovery = discover(self.df, self.target, p.tiers, p.alpha, p.max_depth, p.n_bootstrap,
                                  min_stability=p.min_stability)
        self.last_diff = diff_graphs(prev, self.discovery)
        self.graph_history.append(dict(rows=len(self.df), edges=self.discovery.edges.copy(), at=pd.Timestamp.now()))
        self.timings["discovery"] = time.time() - t1
        if not list(self.discovery.graph.predecessors(self.target)):
            raise ValueError("Causal discovery found no causes of the target. Check the target column and data volume.")
        step("Fitting structural causal model…", 0.55)
        t2 = time.time()
        self.scm = StructuralCausalModel(self.discovery.graph, self.target).fit(self.df)
        step("Fitting bootstrap simulator ensemble…", 0.65)
        self.ensemble = SimulatorEnsemble(self.scm, self.df, p.ensemble_size)
        self.timings["scm"] = time.time() - t2
        step("Estimating causal effects (backdoor + g-formula)…", 0.8)
        t3 = time.time()
        self.analyzer = CausalEffectAnalyzer(self.df, self.discovery.graph)
        tab = self.analyzer.effect_table(self.target, n_boot=p.effect_boot)
        self.effects = scm_effect_table(tab, self.scm, self.ensemble, self.df, self.target)
        self.timings["effects"] = time.time() - t3
        self.timings["total"] = time.time() - t0
        self._rec_cache.clear()
        step("Done", 1.0)
        return self

    def update(self, new_df: pd.DataFrame, progress=None) -> dict:
        """Append new observations, re-learn the graph and return the edge-level change log."""
        merged = pd.concat([self.df, new_df[[c for c in self.df.columns if c in new_df.columns]]])
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        missing = [c for c in self.df.columns if c not in merged.columns or merged[c].isna().all()]
        if missing:
            raise ValueError(f"New data lacks columns: {missing}")
        self.df = merged.dropna()
        self.fit(progress)
        return self.last_diff

    # ------------------------------------------------------------------ states / windows
    @property
    def risk(self) -> pd.Series:
        return self.predictor.oof_risk.fillna(pd.Series(self.predictor.predict_proba(self.df), index=self.df.index))

    def window(self, kind: str = "high_risk") -> pd.DataFrame:
        d = self.df
        if kind == "latest_24h":
            return d.iloc[-24:]
        if kind == "latest_7d":
            return d.iloc[-168:]
        if kind == "all":
            return d
        r = self.risk
        return d[r >= r.quantile(0.90)]

    # ------------------------------------------------------------------ what-if
    def simulate(self, interventions: list[Intervention], window: str = "latest_7d", with_ci: bool = True) -> SimulationResult:
        state = self.window(window)
        return run_simulation(self.scm, state, interventions, self.ensemble if with_ci else None)

    def recommend(self, window: str = "high_risk", target_rel: float = 0.25, min_prob: float = 0.8,
                  include_pairs: bool = True, candidates: list | None = None) -> RecommendationResult:
        key = (window, target_rel, min_prob, include_pairs, repr(candidates), len(self.df))
        if key not in self._rec_cache:
            self._rec_cache[key] = RecommendationEngine(self.scm, self.ensemble, candidates).recommend(
                self.window(window), target_rel, min_prob, include_pairs)
        return self._rec_cache[key]

    # ------------------------------------------------------------------ dashboard helpers
    def status(self, at: int | None = None) -> dict:
        """Operating snapshot at row position `at` (default: latest). Values are OBSERVED; risks are MODEL-PREDICTED."""
        d = self.df
        i = len(d) - 1 if at is None else int(np.clip(at, 0, len(d) - 1))
        last24 = d.iloc[max(0, i - 23): i + 1]
        risk_now = float(self.predictor.predict_proba(d.iloc[[i]])[0])
        risk24 = float(self.predictor.predict_proba(last24).mean())
        base = float(d[self.target].mean())
        s = dict(risk_now=risk_now, risk_24h=risk24, base_rate=base, as_of=d.index[i], pos=i, n_rows=len(d),
                 health=float(d["equipment_health"].iloc[i]) if "equipment_health" in d else np.nan,
                 current=d.iloc[i].drop(self.target))
        s["zscores"] = ((last24.mean() - d.mean()) / d.std(ddof=0).replace(0, 1)).drop(self.target)
        return s

    def peak_risk_position(self, last_n: int = 24 * 14) -> int:
        r = self.risk.iloc[-last_n:]
        return int(len(self.df) - last_n + np.argmax(r.values)) if len(r) else len(self.df) - 1

    def alerts(self, at: int | None = None) -> list[dict]:
        st, d = self.status(at), self.df
        out = []
        if st["risk_24h"] > 2 * st["base_rate"]:
            out.append(dict(level="critical", text=f"Model-predicted 24 h failure probability {st['risk_24h']:.1%} is "
                                                    f"{st['risk_24h'] / max(st['base_rate'], 1e-9):.1f}x the historical base rate."))
        elif st["risk_24h"] > 1.3 * st["base_rate"]:
            out.append(dict(level="warning", text=f"Predicted failure probability ({st['risk_24h']:.1%}) is above the base rate ({st['base_rate']:.1%})."))
        for v, z in st["zscores"].items():
            if abs(z) >= 1.5:
                out.append(dict(level="warning", text=f"{v.replace('_', ' ').title()} is {z:+.1f} SD from its historical mean (last 24 h)."))
        if "equipment_health" in d and st["health"] < d["equipment_health"].quantile(0.05):
            out.append(dict(level="critical", text="Equipment health is in the lowest 5% of its history."))
        if not out:
            out.append(dict(level="ok", text="No active alerts: all monitored signals are within their usual range."))
        return out

    # ------------------------------------------------------------------ validation against known truth (synthetic only)
    def validate_against_truth(self, truth: dict, window: str = "high_risk") -> dict:
        disc = compare_to_truth(self.discovery.edges, truth["edges"])
        rows = []
        state = self.window(window)
        for name, spec in truth["scenarios"].items():
            ivs = [Intervention(v, m, float(val)) for v, (m, val) in spec.items()]
            try:
                sim = run_simulation(self.scm, state, ivs, self.ensemble)
            except Exception:
                continue
            t = truth["true_effects"][name]
            rows.append(dict(scenario=name, estimated_rel=sim.rel_change, ci_low=sim.ci["rel"][0] if sim.ci else np.nan,
                             ci_high=sim.ci["rel"][1] if sim.ci else np.nan, true_rel=t["high_risk_rel"],
                             abs_error=abs(sim.rel_change - t["high_risk_rel"])))
        return dict(discovery=disc, effects=pd.DataFrame(rows))
