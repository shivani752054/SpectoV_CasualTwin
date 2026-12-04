"""Intervention recommendation: simulate every candidate action (and pairs), estimate failure-risk reduction with
bootstrap uncertainty, price it, and pick the *smallest effective* intervention.

Effective  := relative reduction in mean failure probability >= target AND >= MIN_PROB_EFFECTIVE of bootstrap
              models agree. Smallest := lowest cost among effective candidates.
All reductions are SIMULATED, causal-graph-conditional estimates, not observed outcomes.
"""
from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import INTERVENTION_CANDIDATES, MIN_PROB_EFFECTIVE, TARGET_RELATIVE_REDUCTION
from models.intervention_simulator import Intervention, SimulatorEnsemble, StructuralCausalModel


def _magnitude_text(c: dict, level: float) -> str:
    if c["mode"] == "set":
        return f"set to {level:g}"
    return f"{'+' if c['sign'] > 0 else '-'}{level:g} {c['unit']}"


def _cost(c: dict, level: float, state: pd.DataFrame) -> float:
    if c["mode"] == "set":
        gap = float((state[c["variable"]] - level).abs().mean()) if c["variable"] in state else 0.0
        return c["fixed_cost"] + c["unit_cost"] * gap
    return c["fixed_cost"] + c["unit_cost"] * level


def _to_iv(c: dict, level: float) -> Intervention:
    if c["mode"] == "set":
        return Intervention(c["variable"], "set", level)
    return Intervention(c["variable"], "shift", c["sign"] * level)


@dataclass
class RecommendationResult:
    table: pd.DataFrame            # all single + combined candidates, ranked
    best: pd.Series | None
    smallest_per_variable: pd.DataFrame
    pareto: pd.DataFrame
    target_rel: float
    baseline_risk: float
    note: str


class RecommendationEngine:
    def __init__(self, scm: StructuralCausalModel, ensemble: SimulatorEnsemble | None, candidates: list | None = None):
        self.scm, self.ens = scm, ensemble
        self.candidates = copy.deepcopy(candidates or INTERVENTION_CANDIDATES)

    def _evaluate(self, state, ivs: list, target_rel: float):
        scen = self.scm.simulate(state, ivs)
        base = float(self.scm.baseline_prob(state).mean())
        new = float(scen["failure_prob"].mean())
        rel = (new - base) / max(base, 1e-12)
        if self.ens is not None and self.ens.models:
            arr = self.ens.risk_change(state, ivs)
            r = (arr[:, 0] - arr[:, 1]) / np.maximum(arr[:, 1], 1e-12)
            lo, hi, p_eff = float(np.percentile(r, 5)), float(np.percentile(r, 95)), float((r <= -target_rel).mean())
        else:
            lo = hi = rel
            p_eff = float(rel <= -target_rel)
        flags = self.scm.extrapolation_flags(ivs, scen)
        return base, new, rel, lo, hi, p_eff, flags

    def recommend(self, state: pd.DataFrame, target_rel: float = TARGET_RELATIVE_REDUCTION,
                  min_prob: float = MIN_PROB_EFFECTIVE, include_pairs: bool = True, max_rows: int = 300) -> RecommendationResult:
        if len(state) == 0:
            raise ValueError("The selected operating window contains no rows.")
        if len(state) > max_rows:
            state = state.iloc[np.linspace(0, len(state) - 1, max_rows).astype(int)].copy()
        rows = []
        base_risk = float(self.scm.baseline_prob(state).mean())
        for c in self.candidates:
            for lv in c["levels"]:
                iv = _to_iv(c, lv)
                base, new, rel, lo, hi, p_eff, flags = self._evaluate(state, [iv], target_rel)
                cost = _cost(c, lv, state)
                rows.append(dict(kind="single", id=c["id"], label=c["label"], variable=c["variable"],
                                 action=f"{c['label']} ({_magnitude_text(c, lv)})", level=lv, cost=cost,
                                 risk_baseline=base, risk_after=new, abs_reduction=base - new, rel_reduction=-rel,
                                 rel_ci_low=-hi, rel_ci_high=-lo, prob_effective=p_eff, extrapolation="; ".join(flags),
                                 _ivs=[iv], _cands=[(c, lv)]))
        singles = pd.DataFrame(rows)
        if include_pairs:
            best_lvl = {}
            for c in self.candidates:                       # for each lever use its 2 smallest levels + largest
                lv = c["levels"]
                best_lvl[c["id"]] = sorted(set([lv[min(1, len(lv) - 1)], lv[len(lv) // 2]]))
            pair_rows = []
            for a, b in itertools.combinations(self.candidates, 2):
                if a["variable"] == b["variable"]:
                    continue
                for la, lb in itertools.product(best_lvl[a["id"]], best_lvl[b["id"]]):
                    ivs = [_to_iv(a, la), _to_iv(b, lb)]
                    base, new, rel, lo, hi, p_eff, flags = self._evaluate(state, ivs, target_rel)
                    cost = _cost(a, la, state) + _cost(b, lb, state)
                    pair_rows.append(dict(kind="combo", id=f"{a['id']}+{b['id']}", label=f"{a['label']} + {b['label']}",
                                          variable=f"{a['variable']} & {b['variable']}",
                                          action=f"{a['label']} ({_magnitude_text(a, la)}) + {b['label']} ({_magnitude_text(b, lb)})",
                                          level=np.nan, cost=cost, risk_baseline=base, risk_after=new,
                                          abs_reduction=base - new, rel_reduction=-rel, rel_ci_low=-hi, rel_ci_high=-lo,
                                          prob_effective=p_eff, extrapolation="; ".join(flags), _ivs=ivs,
                                          _cands=[(a, la), (b, lb)]))
            allr = pd.concat([singles, pd.DataFrame(pair_rows)], ignore_index=True)
        else:
            allr = singles
        allr["efficiency"] = allr.abs_reduction * 1000 / allr.cost.replace(0, np.nan)   # avoided failures / 1000 h / CU
        allr["effective"] = (allr.rel_reduction >= target_rel) & (allr.prob_effective >= min_prob)
        allr["within_support"] = allr.extrapolation == ""
        eff = allr[allr.effective].sort_values(["cost", "abs_reduction"], ascending=[True, False])
        # Prefer singles over combos when costs are comparable: combos only win when strictly cheaper
        best = eff.iloc[0] if len(eff) else None
        note = ""
        if best is None:
            fallback = allr.sort_values("efficiency", ascending=False)
            best = fallback.iloc[0] if len(fallback) else None
            note = (f"No candidate reaches the target ({target_rel:.0%} relative reduction with >= {min_prob:.0%} "
                    "bootstrap agreement). The best cost-efficiency option is shown instead.")
        # ranking: effective first (cheapest first), then by efficiency
        allr["_eff_rank"] = (~allr.effective).astype(int)
        allr = allr.sort_values(["_eff_rank", "cost"], ascending=[True, True]).drop(columns="_eff_rank")
        allr.insert(0, "rank", range(1, len(allr) + 1))
        allr = allr.reset_index(drop=True)
        singles_eff = allr[(allr.kind == "single") & allr.effective]
        smallest = (singles_eff.sort_values("cost").groupby("variable", as_index=False).first()
                    if len(singles_eff) else pd.DataFrame(columns=allr.columns))
        pareto = self._pareto(allr)
        if best is not None:
            best = allr[allr.action == best.action].iloc[0]
        return RecommendationResult(allr, best, smallest, pareto, target_rel, base_risk, note)

    @staticmethod
    def _pareto(df: pd.DataFrame) -> pd.DataFrame:
        d = df.sort_values(["cost", "abs_reduction"], ascending=[True, False])
        keep, best = [], -np.inf
        for i, r in d.iterrows():
            if r.abs_reduction > best + 1e-12:
                keep.append(i)
                best = r.abs_reduction
        return d.loc[keep]


def display_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["rank", "action", "cost", "risk_baseline", "risk_after", "abs_reduction", "rel_reduction", "rel_ci_low",
            "rel_ci_high", "prob_effective", "efficiency", "effective", "within_support", "kind"]
    return df[[c for c in cols if c in df.columns]]
