"""Structural causal model (SCM) fitted on the discovered graph + do()-style intervention simulator.

Simulation uses abduction-action-prediction:
  1. abduction  : per-row residual of every non-root node under the fitted mechanism
  2. action     : overwrite intervened variables (graph surgery)
  3. prediction : propagate through descendants in topological order (+ the row's own residual)
Failure probability comes from a probabilistic classifier on the *graph parents* of the target.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from config import ENSEMBLE_SIZE, RANDOM_SEED, VARIABLE_META
from utils.preprocessing import block_bootstrap_idx


@dataclass
class Intervention:
    variable: str
    mode: str          # 'set' | 'shift' | 'scale'
    value: float

    def apply(self, current: pd.Series, bounds=(None, None)) -> pd.Series:
        v = {"set": lambda: pd.Series(self.value, index=current.index, dtype=float),
             "shift": lambda: current + self.value, "scale": lambda: current * self.value}[self.mode]()
        lo, hi = bounds
        return v.clip(lower=lo, upper=hi)

    def describe(self) -> str:
        return {"set": f"do({self.variable} = {self.value:g})", "shift": f"do({self.variable} {self.value:+g})",
                "scale": f"do({self.variable} x {self.value:g})"}[self.mode]


def _reg_pipe(deg: int):
    return make_pipeline(StandardScaler(), PolynomialFeatures(deg, include_bias=False), Ridge(alpha=1e-2))


def _clf_pipe(deg: int):
    return make_pipeline(StandardScaler(), PolynomialFeatures(deg, include_bias=False), StandardScaler(),
                         LogisticRegression(C=2.0, max_iter=2000))



class _Fast:
    """Pure-numpy re-implementation of a fitted (scaler -> poly -> ridge | scaler -> poly -> scaler -> logit) pipeline.
    ~20x faster than sklearn's validated predict for the thousands of tiny calls made during simulation."""

    def __init__(self, pipe, clf: bool):
        self.clf = clf
        self.mu, self.sd, self.pw = pipe[0].mean_, pipe[0].scale_, pipe[1].powers_
        if clf:
            self.mu2, self.sd2 = pipe[2].mean_, pipe[2].scale_
            self.w, self.b = pipe[3].coef_[0], float(pipe[3].intercept_[0])
        else:
            self.w, self.b = pipe[2].coef_, float(pipe[2].intercept_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mu) / self.sd
        F = np.prod(Z[:, None, :] ** self.pw[None, :, :], axis=2)
        if self.clf:
            F = (F - self.mu2) / self.sd2
        z = F @ self.w + self.b
        return 1 / (1 + np.exp(-np.clip(z, -30, 30))) if self.clf else z


@dataclass
class SimulationResult:
    interventions: list
    baseline: pd.DataFrame
    scenario: pd.DataFrame
    summary: pd.DataFrame
    risk_baseline: float
    risk_scenario: float
    ci: tuple | None = None
    extrapolation: list = field(default_factory=list)

    @property
    def abs_change(self):
        return self.risk_scenario - self.risk_baseline

    @property
    def rel_change(self):
        return self.abs_change / max(self.risk_baseline, 1e-12)


class StructuralCausalModel:
    def __init__(self, graph: nx.DiGraph, target: str, bounds: dict | None = None):
        self.G, self.target = graph, target
        self.order = list(nx.topological_sort(graph))
        self.models: dict = {}
        self.fast: dict = {}
        self.degrees: dict = {}
        self.r2: dict = {}
        self.bounds = {c: VARIABLE_META.get(c, {}).get("bounds", (None, None)) for c in graph.nodes}
        self.bounds.update(bounds or {})
        self.support: dict = {}

    # ------------------------------------------------------------------ fit
    def fit(self, df: pd.DataFrame, degrees: dict | None = None) -> "StructuralCausalModel":
        self.support = {c: (float(df[c].quantile(0.001)), float(df[c].quantile(0.999))) for c in df.columns}
        for node in self.order:
            par = list(self.G.predecessors(node))
            if not par:
                self.models[node] = None
                continue
            X, y = df[par], df[node]
            if node == self.target:
                deg = (degrees or {}).get(node) or self._pick_deg(X, y, clf=True)
                self.models[node] = _clf_pipe(deg).fit(X, y.astype(int))
                self.fast[node] = _Fast(self.models[node], True)
            else:
                deg = (degrees or {}).get(node) or self._pick_deg(X, y, clf=False)
                self.models[node] = _reg_pipe(deg).fit(X, y)
                self.fast[node] = _Fast(self.models[node], False)
                resid = y - self.models[node].predict(X)
                self.r2[node] = float(1 - resid.var() / max(y.var(), 1e-12))
            self.degrees[node] = deg
        return self

    def _pick_deg(self, X, y, clf: bool) -> int:
        if X.shape[1] == 1 and not clf:
            return 2 if self._cv(X, y, 2, clf) < self._cv(X, y, 1, clf) * 0.97 else 1
        s1, s2 = self._cv(X, y, 1, clf), self._cv(X, y, 2, clf)
        return 2 if s2 < s1 * (0.995 if clf else 0.97) else 1

    @staticmethod
    def _cv(X, y, deg, clf) -> float:
        errs = []
        for tr, te in KFold(4, shuffle=False).split(X):
            if clf:
                m = _clf_pipe(deg).fit(X.iloc[tr], y.iloc[tr].astype(int))
                p = np.clip(m.predict_proba(X.iloc[te])[:, 1], 1e-6, 1 - 1e-6)
                yy = y.iloc[te].values
                errs.append(-np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p)))
            else:
                m = _reg_pipe(deg).fit(X.iloc[tr], y.iloc[tr])
                errs.append(np.mean((y.iloc[te] - m.predict(X.iloc[te])) ** 2))
        return float(np.mean(errs))

    # ------------------------------------------------------------------ simulate
    def simulate(self, state: pd.DataFrame, interventions: list[Intervention] | None = None) -> pd.DataFrame:
        """Return DataFrame of node values + 'failure_prob' under the interventions (empty list = baseline)."""
        iv = {i.variable: i for i in (interventions or [])}
        if self.target in iv:
            raise ValueError("Cannot intervene directly on the failure outcome.")
        cur: dict = {}
        for node in self.order:
            if node == self.target:
                break
            obs = state[node].to_numpy(float)
            par = list(self.G.predecessors(node))
            lo, hi = self.bounds.get(node, (None, None))
            lo = -np.inf if lo is None else lo
            hi = np.inf if hi is None else hi
            if node in iv:
                i = iv[node]
                v = {"set": np.full_like(obs, i.value), "shift": obs + i.value, "scale": obs * i.value}[i.mode]
                cur[node] = np.clip(v, lo, hi)
            elif not par:
                cur[node] = obs
            else:
                f = self.fast[node]
                resid = obs - f.predict(state[par].to_numpy(float))
                cur[node] = np.clip(f.predict(np.column_stack([cur[p] for p in par])) + resid, lo, hi)
        out = pd.DataFrame(cur, index=state.index)
        par = list(self.G.predecessors(self.target))
        out["failure_prob"] = self.fast[self.target].predict(out[par].to_numpy(float)) if par else state[self.target].mean()
        return out

    def baseline_prob(self, state: pd.DataFrame) -> pd.Series:
        par = list(self.G.predecessors(self.target))
        return pd.Series(self.fast[self.target].predict(state[par].to_numpy(float)), index=state.index)

    def extrapolation_flags(self, interventions: list[Intervention], sim: pd.DataFrame) -> list[str]:
        flags = []
        for i in interventions:
            lo, hi = self.support.get(i.variable, (None, None))
            if lo is None:
                continue
            v = sim[i.variable]
            share = float(((v < lo) | (v > hi)).mean())
            if share > 0.05:
                flags.append(f"{i.describe()} places {share:.0%} of hours outside the observed range "
                             f"[{lo:.3g}, {hi:.3g}] of {i.variable} - estimate relies on extrapolation.")
        return flags


class SimulatorEnsemble:
    """Block-bootstrap ensemble of SCMs -> uncertainty on every simulated quantity."""

    def __init__(self, scm: StructuralCausalModel, df: pd.DataFrame, n_models: int = ENSEMBLE_SIZE, block: int = 24,
                 seed: int = RANDOM_SEED):
        rng = np.random.default_rng(seed)
        self.models = []
        for _ in range(n_models):
            idx = block_bootstrap_idx(len(df), block, rng)
            m = StructuralCausalModel(scm.G, scm.target, scm.bounds)
            try:
                m.fit(df.iloc[idx].reset_index(drop=True), degrees=scm.degrees)
                self.models.append(m)
            except Exception:
                continue

    def risk_change(self, state: pd.DataFrame, interventions: list[Intervention]) -> np.ndarray:
        """Per-model (scenario_risk, baseline_risk) arrays: shape (n_models, 2)."""
        key = (id(state), len(state))
        if getattr(self, "_bkey", None) != key:
            self._bkey, self._bval = key, [m.baseline_prob(state).mean() for m in self.models]
        return np.array([(m.simulate(state, interventions)["failure_prob"].mean(), b)
                         for m, b in zip(self.models, self._bval)])


def run_simulation(scm: StructuralCausalModel, state: pd.DataFrame, interventions: list[Intervention],
                   ensemble: SimulatorEnsemble | None = None) -> SimulationResult:
    base = scm.simulate(state, [])
    scen = scm.simulate(state, interventions)
    base["failure_prob"] = scm.baseline_prob(state)
    rows = []
    desc = nx.descendants
    iv_vars = {i.variable for i in interventions}
    downstream = set().union(*[desc(scm.G, v) for v in iv_vars]) if iv_vars else set()
    for c in scen.columns:
        b, s = float(base[c].mean()), float(scen[c].mean())
        rows.append(dict(variable=c, baseline_mean=b, scenario_mean=s, change=s - b,
                         change_pct=(s - b) / abs(b) * 100 if abs(b) > 1e-12 else np.nan,
                         role="intervened" if c in iv_vars else ("downstream" if c in downstream or c == "failure_prob" and downstream else "unaffected")))
    summ = pd.DataFrame(rows)
    ci = None
    if ensemble is not None and ensemble.models:
        arr = ensemble.risk_change(state, interventions)
        rel = (arr[:, 0] - arr[:, 1]) / np.maximum(arr[:, 1], 1e-12)
        ab = arr[:, 0] - arr[:, 1]
        ci = dict(abs=(float(np.percentile(ab, 5)), float(np.percentile(ab, 95))),
                  rel=(float(np.percentile(rel, 5)), float(np.percentile(rel, 95))), rel_samples=rel, abs_samples=ab)
    return SimulationResult(interventions, base, scen, summ, float(base["failure_prob"].mean()),
                            float(scen["failure_prob"].mean()), ci, scm.extrapolation_flags(interventions, scen))
