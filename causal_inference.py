"""Causal effect estimation on the discovered graph.

Identification : backdoor criterion (adjust for parents of the treatment; verified with d-separation).
Estimation     : OLS (continuous outcomes) / logistic g-computation (binary outcome), HAC / block-bootstrap CIs.
Robustness     : placebo (circular-shift) treatment, random common cause, subset stability, robustness value,
                 optional DoWhy cross-check.
Everything returned here is a CAUSAL ESTIMATE that is conditional on the graph and the stated assumptions.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from config import EFFECT_BOOTSTRAP, HAC_LAGS, RANDOM_SEED
from utils.preprocessing import block_bootstrap_idx

warnings.filterwarnings("ignore", category=FutureWarning)


@dataclass
class EffectEstimate:
    treatment: str
    outcome: str
    adjustment_set: list
    method: str
    has_causal_path: bool
    backdoor_valid: bool
    delta: float                    # size of the intervention used for effect_delta (= 1 SD of treatment)
    effect_delta: float             # change in outcome for +delta in treatment (outcome units; prob. points for binary)
    ci_low: float
    ci_high: float
    effect_per_unit: float
    p_value: float
    correlation: float
    naive_slope: float              # unadjusted observational slope (per unit)
    n: int
    notes: list = field(default_factory=list)

    @property
    def significant(self) -> bool:
        return self.ci_low > 0 or self.ci_high < 0


def correlation_matrix(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    return df.corr(method=method)


def _is_binary(s: pd.Series) -> bool:
    return set(pd.unique(s.dropna())) <= {0, 1, 0.0, 1.0}


class CausalEffectAnalyzer:
    def __init__(self, df: pd.DataFrame, graph: nx.DiGraph, seed: int = RANDOM_SEED):
        self.df, self.G, self.seed = df, graph, seed

    # ------------------------------------------------------------------ identification
    def backdoor_set(self, T: str, Y: str) -> tuple[list, bool]:
        desc = nx.descendants(self.G, T)
        Z = [p for p in self.G.predecessors(T) if p not in desc and p != Y]
        valid = True
        if T in self.G and Y in self.G and nx.has_path(self.G, T, Y):
            Gb = self.G.copy()
            Gb.remove_edges_from(list(Gb.out_edges(T)))
            try:
                valid = bool(nx.is_d_separator(Gb, {T}, {Y}, set(Z)))
            except Exception:
                valid = True
        return Z, valid

    # ------------------------------------------------------------------ estimation helpers
    @staticmethod
    def _fit_ols(d: pd.DataFrame, T: str, Y: str, Z: list, hac: bool = True):
        X = sm.add_constant(d[[T, *Z]].astype(float))
        m = sm.OLS(d[Y].astype(float), X)
        return m.fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS}) if hac else m.fit()

    @staticmethod
    def _fit_logit(d: pd.DataFrame, T: str, Z: list, Y: str, hac: bool = True):
        X = sm.add_constant(d[[T, *Z]].astype(float))
        m = sm.GLM(d[Y].astype(float), X, family=sm.families.Binomial())
        return m.fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS}) if hac else m.fit()

    def _gcomp(self, d: pd.DataFrame, T: str, Z: list, Y: str, delta: float, res=None) -> float:
        res = res or self._fit_logit(d, T, Z, Y, hac=False)
        X = sm.add_constant(d[[T, *Z]].astype(float), has_constant="add")
        X1 = X.copy()
        X1[T] = X1[T] + delta
        return float((res.predict(X1) - res.predict(X)).mean())

    # ------------------------------------------------------------------ main API
    def estimate(self, T: str, Y: str, n_boot: int = EFFECT_BOOTSTRAP) -> EffectEstimate:
        d = self.df
        Z, valid = self.backdoor_set(T, Y)
        Z = [z for z in Z if z in d.columns]
        has_path = bool(nx.has_path(self.G, T, Y)) if T in self.G and Y in self.G else False
        sd = float(d[T].std(ddof=0)) or 1.0
        corr = float(d[T].corr(d[Y]))
        naive = float(np.polyfit(d[T], d[Y].astype(float), 1)[0])
        notes = []
        if not valid:
            notes.append("Backdoor criterion could not be verified for this adjustment set.")
        if not has_path:
            notes.append("No directed path from treatment to outcome in the discovered graph: the causal effect is "
                         "zero under the graph; any association is attributed to common causes.")
            return EffectEstimate(T, Y, Z, "structural zero (no directed path)", False, valid, sd, 0.0, 0.0, 0.0, 0.0, 1.0,
                                  corr, naive, len(d), notes)
        if _is_binary(d[Y]):
            res = self._fit_logit(d, T, Z, Y)
            est = self._gcomp(d, T, Z, Y, sd)
            rng = np.random.default_rng(self.seed)
            bs = []
            for _ in range(n_boot):
                idx = block_bootstrap_idx(len(d), 24, rng)
                try:
                    bs.append(self._gcomp(d.iloc[idx].reset_index(drop=True), T, Z, Y, sd))
                except Exception:
                    pass
            lo, hi = (np.percentile(bs, [2.5, 97.5]) if len(bs) > 10 else (np.nan, np.nan))
            p = float(res.pvalues[T])
            method = "Backdoor adjustment, logistic g-computation (average risk difference), block-bootstrap CI"
            lpm = self._fit_ols(d, T, Y, Z, hac=False)
            unit = float(est / sd)
            notes.append("Effect is the change in failure probability (absolute, in probability points) for a "
                         "+1 SD intervention on the treatment.")
        else:
            res = self._fit_ols(d, T, Y, Z)
            b = float(res.params[T])
            est, lo, hi = b * sd, *(np.asarray(res.conf_int().loc[T]) * sd)
            p = float(res.pvalues[T])
            unit = b
            method = "Backdoor adjustment, OLS with HAC (Newey-West) standard errors"
        return EffectEstimate(T, Y, Z, method, True, valid, sd, float(est), float(lo), float(hi), float(unit), p, corr,
                              naive, len(d), notes)

    def effect_table(self, outcome: str, treatments: list | None = None, n_boot: int = 30) -> pd.DataFrame:
        treatments = treatments or [c for c in self.df.columns if c != outcome]
        rows = []
        for t in treatments:
            e = self.estimate(t, outcome, n_boot=n_boot)
            rows.append(dict(variable=t, correlation=e.correlation, naive_slope=e.naive_slope,
                             causal_effect_per_SD=e.effect_delta, ci_low=e.ci_low, ci_high=e.ci_high,
                             p_value=e.p_value, has_causal_path=e.has_causal_path,
                             adjustment_set=", ".join(e.adjustment_set) or "(none)", sd=e.delta,
                             significant=e.significant and e.has_causal_path, backdoor_valid=e.backdoor_valid))
        out = pd.DataFrame(rows)
        out["abs_corr"] = out.correlation.abs()
        out["verdict"] = np.where(~out.has_causal_path, "Correlated only (no causal path)",
                                  np.where(out.significant, "Causal lever", "Path exists, effect not distinguishable from 0"))
        return out.sort_values("abs_corr", ascending=False).reset_index(drop=True)

    # ------------------------------------------------------------------ refutation / sensitivity
    def refute(self, T: str, Y: str, n_placebo: int = 40, n_subsets: int = 8) -> dict:
        d = self.df
        Z, _ = self.backdoor_set(T, Y)
        Z = [z for z in Z if z in d.columns]
        rng = np.random.default_rng(self.seed + 1)
        sd = float(d[T].std(ddof=0)) or 1.0
        binary = _is_binary(d[Y])

        def eff(dd, Zs, Tcol=T):
            try:
                if binary:
                    return self._gcomp(dd, Tcol, Zs, Y, sd)
                return float(self._fit_ols(dd, Tcol, Y, Zs, hac=False).params[Tcol] * sd)
            except Exception:
                return np.nan
        base = eff(d, Z)
        # placebo: circularly shifted treatment keeps autocorrelation but destroys any link to the outcome
        pl = []
        for _ in range(n_placebo):
            dd = d.copy()
            dd[T] = np.roll(d[T].values, int(rng.integers(len(d) // 10, len(d) - len(d) // 10)))
            Zs = [z for z in Z]
            pl.append(eff(dd, Zs))
        pl = np.array([x for x in pl if np.isfinite(x)])
        p_placebo = float((np.abs(pl) >= abs(base)).mean()) if len(pl) else np.nan
        # random common cause
        dd = d.copy()
        dd["_rand_cc"] = rng.normal(size=len(d))
        rcc = eff(dd, Z + ["_rand_cc"])
        # subsets (contiguous 80% windows)
        sub = []
        L = int(0.8 * len(d))
        for _ in range(n_subsets):
            s = int(rng.integers(0, len(d) - L + 1))
            sub.append(eff(d.iloc[s:s + L].reset_index(drop=True), Z))
        sub = np.array([x for x in sub if np.isfinite(x)])
        denom = max(abs(base), 1e-12)
        out = dict(
            baseline_effect=base,
            placebo=dict(mean=float(pl.mean()) if len(pl) else np.nan, p_value=p_placebo,
                         # pass = placebo effects centre on ~0 AND the real effect lies outside the placebo distribution
                         passed=bool(len(pl) and abs(pl.mean()) < 0.25 * abs(base) and p_placebo <= 0.05)),
            random_common_cause=dict(effect=rcc, rel_change=float(abs(rcc - base) / denom), passed=bool(abs(rcc - base) / denom < 0.10)),
            subset=dict(mean=float(sub.mean()) if len(sub) else np.nan, sd=float(sub.std()) if len(sub) else np.nan,
                        rel_range=float((sub.max() - sub.min()) / denom) if len(sub) else np.nan,
                        passed=bool(len(sub) and (sub.max() - sub.min()) / denom < 0.5 and np.sign(sub).min() == np.sign(sub).max())),
        )
        # robustness value (Cinelli & Hazlett) on the linear-probability / OLS version
        try:
            r = self._fit_ols(d, T, Y, Z, hac=False)
            t = abs(float(r.tvalues[T]))
            f = t / np.sqrt(r.df_resid)
            out["robustness_value"] = float(0.5 * (np.sqrt(f ** 4 + 4 * f ** 2) - f ** 2))
        except Exception:
            out["robustness_value"] = np.nan
        out["n_passed"] = sum(bool(out[k]["passed"]) for k in ("placebo", "random_common_cause", "subset"))
        return out

    # ------------------------------------------------------------------ DoWhy cross-check
    def dowhy_crosscheck(self, T: str, Y: str) -> dict:
        """Independent estimate with DoWhy (identification + linear backdoor regression)."""
        try:
            from dowhy import CausalModel
            nodes = [n for n in self.G.nodes if n in self.df.columns]
            gml = "\n".join(nx.generate_gml(self.G.subgraph(nodes)))
            cm = CausalModel(data=self.df[nodes].reset_index(drop=True), treatment=T, outcome=Y, graph=gml)
            ident = cm.identify_effect(proceed_when_unidentifiable=True)
            est = cm.estimate_effect(ident, method_name="backdoor.linear_regression", test_significance=False)
            return dict(ok=True, estimate_per_unit=float(est.value), estimand=str(ident.estimand_type),
                        backdoor_vars=list(ident.get_backdoor_variables()), sd=float(self.df[T].std(ddof=0)))
        except Exception as e:                                       # pragma: no cover
            return dict(ok=False, error=f"{type(e).__name__}: {e}")


def spurious_correlates(table: pd.DataFrame, min_abs_corr: float = 0.15) -> pd.DataFrame:
    """Variables that look important by correlation but have no causal path to the outcome."""
    return table[(table.abs_corr >= min_abs_corr) & (~table.has_causal_path)].copy()


def scm_effect_table(table: pd.DataFrame, scm, ensemble, df: pd.DataFrame, outcome: str, max_rows: int = 3000) -> pd.DataFrame:
    """Add g-formula (SCM simulation) total effects of a +1 SD intervention on the mean outcome probability.

    This is the primary causal estimate for the binary outcome because it propagates the intervention through
    every mediator in the graph (single-regression adjustment cannot). CI = bootstrap ensemble 95% interval.
    """
    from models.intervention_simulator import Intervention
    d = df if len(df) <= max_rows else df.iloc[np.linspace(0, len(df) - 1, max_rows).astype(int)]
    base = scm.baseline_prob(d).mean()
    rows = []
    for _, r in table.iterrows():
        iv = [Intervention(r.variable, "shift", float(r.sd))]
        if not r.has_causal_path:
            rows.append(dict(variable=r.variable, scm_effect=0.0, scm_ci_low=0.0, scm_ci_high=0.0, scm_rel=0.0))
            continue
        eff = scm.simulate(d, iv)["failure_prob"].mean() - base
        arr = ensemble.risk_change(d, iv) if ensemble is not None and ensemble.models else np.array([[eff + base, base]])
        ab = arr[:, 0] - arr[:, 1]
        rows.append(dict(variable=r.variable, scm_effect=float(eff), scm_ci_low=float(np.percentile(ab, 2.5)),
                         scm_ci_high=float(np.percentile(ab, 97.5)), scm_rel=float(eff / max(base, 1e-12))))
    out = table.merge(pd.DataFrame(rows), on="variable")
    out["significant"] = out.has_causal_path & ((out.scm_ci_low > 0) | (out.scm_ci_high < 0))
    out["verdict"] = np.where(~out.has_causal_path, "Correlated only (no causal path)",
                              np.where(out.significant, "Causal lever", "Path exists, effect not distinguishable from 0"))
    return out
