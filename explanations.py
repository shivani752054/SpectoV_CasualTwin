"""Confidence + explanation layer: evidence grading, causal-path narration, assumption checks, standing disclaimers."""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

from config import DATA_KINDS, VARIABLE_META

ASSUMPTIONS = [
    ("Causal sufficiency", "All important common causes of the analysed variables are measured. Unmeasured confounders "
                           "(e.g. ambient dust, operator behaviour) would bias effect estimates."),
    ("Causal Markov + faithfulness", "Conditional independences in the data reflect the graph structure; exact "
                                     "cancellations of effects are assumed absent."),
    ("Acyclicity / process order", "The system is a DAG at the sampling resolution; the coarse physical process order "
                                   "(drivers -> electrical -> thermal -> mechanical -> condition -> failure) is used as a domain prior."),
    ("Stable mechanisms", "Causal mechanisms are stationary and are not changed by the intervention itself (modularity)."),
    ("Positivity / overlap", "Simulated intervention values lie within the range of values seen in the data; "
                             "outside it the answer is extrapolation."),
    ("Functional form", "Mechanisms are low-order polynomial (degree <= 2) with additive noise; failure risk is logistic "
                        "in the parents of the failure node."),
    ("Interventions are idealised", "do(X=x) is assumed to be surgically precise; real actuators have side effects and delays."),
    ("Cost model", "Intervention costs are user-editable relative cost units, not measured prices."),
]

LIMITATIONS = [
    "Observational data alone cannot always orient every edge. Edges oriented by the domain prior or the ANM heuristic are flagged.",
    "Time-series dependence is handled with block bootstrap and HAC errors, but lagged causal effects are not modelled explicitly.",
    "Binary failure labels are rare events; confidence intervals widen sharply when there are few failures.",
    "Fisher-z conditional independence tests assume approximately linear-Gaussian relations; strong nonlinearity can hide edges.",
    "Correlation, feature importance and model-predicted risk are associational. Only the intervention estimates use the causal graph.",
    "Results on synthetic data validate the method; real deployments require expert review of the graph before acting.",
]


def badge_html(kind: str, text: str | None = None) -> str:
    k = DATA_KINDS[kind]
    return (f"<span style='background:{k['color']};color:white;padding:2px 8px;border-radius:10px;"
            f"font-size:0.72rem;font-weight:600;letter-spacing:0.03em'>{text or k['label']}</span>")


def legend_html() -> str:
    return " &nbsp; ".join(f"{badge_html(k)} <span style='font-size:0.78rem;color:#555'>{v['desc']}</span>"
                           for k, v in DATA_KINDS.items())


def label(v: str) -> str:
    return VARIABLE_META.get(v, {}).get("label", v.replace("_", " ").title())


def causal_paths(G: nx.DiGraph, edges: pd.DataFrame, source: str, target: str, top: int = 4) -> list[dict]:
    if source not in G or target not in G or not nx.has_path(G, source, target):
        return []
    beta = {(r.source, r.target): r.strength for r in edges.itertuples()}
    out = []
    for p in nx.all_simple_paths(G, source, target, cutoff=8):
        s = float(np.prod([beta.get((a, b), 0.0) for a, b in zip(p[:-1], p[1:])]))
        out.append(dict(path=" → ".join(label(x) for x in p), strength=s, nodes=p))
    return sorted(out, key=lambda d: -abs(d["strength"]))[:top]


def evidence_grade(prob_effective: float, rel_ci: tuple, edge_stabilities: list, refute: dict | None,
                   within_support: bool) -> tuple[str, list[str]]:
    pts, why = 0, []
    if prob_effective >= 0.9:
        pts += 2; why.append(f"{prob_effective:.0%} of bootstrap models reach the target reduction.")
    elif prob_effective >= 0.7:
        pts += 1; why.append(f"Only {prob_effective:.0%} of bootstrap models reach the target reduction.")
    else:
        why.append(f"Weak agreement across bootstrap models ({prob_effective:.0%}).")
    if rel_ci and rel_ci[0] > 0:
        pts += 1; why.append("The 90% interval for the risk reduction excludes zero.")
    ms = min(edge_stabilities) if edge_stabilities else np.nan
    if edge_stabilities and ms >= 0.8:
        pts += 1; why.append(f"All causal edges on the path are stable (min bootstrap stability {ms:.0%}).")
    elif edge_stabilities:
        why.append(f"At least one edge on the causal path is unstable (min stability {ms:.0%}).")
    if refute:
        n = refute.get("n_passed", 0)
        pts += 1 if n >= 2 else 0
        why.append(f"{n}/3 refutation tests passed (placebo, random common cause, subset).")
    if within_support:
        pts += 1
    else:
        why.append("Intervention extends beyond the observed range (extrapolation).")
    grade = "High" if pts >= 5 else ("Moderate" if pts >= 3 else "Low")
    return grade, why


def recommendation_narrative(row: pd.Series, paths: list[dict], baseline_risk: float, target_rel: float) -> str:
    txt = (f"**{row.action}** is recommended because, under the discovered causal graph, intervening on "
           f"{row.variable.replace('_', ' ')} lowers the mean failure probability from {row.risk_baseline:.1%} to "
           f"{row.risk_after:.1%} (a {row.rel_reduction:.0%} relative reduction, 90% interval "
           f"{row.rel_ci_low:.0%}–{row.rel_ci_high:.0%}) at a cost of {row.cost:.1f} cost units. ")
    if row.effective:
        txt += (f"It meets the target of ≥{target_rel:.0%} reduction and is the cheapest candidate that does so "
                f"({row.prob_effective:.0%} of bootstrap models agree). ")
    if paths:
        txt += f"The strongest causal pathway is: {paths[0]['path']}. "
    txt += "This is a simulated, assumption-dependent estimate, not an observed outcome."
    return txt


def assumption_checks(df: pd.DataFrame, graph: nx.DiGraph, target: str, scm=None, discovery=None) -> pd.DataFrame:
    rows = []
    n_pos = int(df[target].sum())
    rows.append(("Sample size", "pass" if len(df) >= 1000 else ("warn" if len(df) >= 300 else "fail"),
                 f"{len(df)} rows"))
    rows.append(("Enough failure events", "pass" if n_pos >= 100 else ("warn" if n_pos >= 30 else "fail"),
                 f"{n_pos} failure rows ({df[target].mean():.2%})"))
    rows.append(("Graph is acyclic", "pass" if nx.is_directed_acyclic_graph(graph) else "fail",
                 f"{graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges"))
    half = len(df) // 2
    shifts = []
    for c in df.columns:
        if c == target or df[c].std() == 0:
            continue
        a, b = df[c].iloc[:half], df[c].iloc[half:]
        shifts.append((c, abs(a.mean() - b.mean()) / df[c].std()))
    worst = max(shifts, key=lambda x: x[1]) if shifts else ("-", 0)
    rows.append(("Stationarity (1st vs 2nd half)", "pass" if worst[1] < 0.3 else ("warn" if worst[1] < 0.6 else "fail"),
                 f"largest mean shift: {worst[0]} ({worst[1]:.2f} SD)"))
    ac = df.drop(columns=[target]).apply(lambda s: s.autocorr(1)).abs().mean()
    rows.append(("Serial dependence handled", "warn" if ac > 0.5 else "pass",
                 f"mean |lag-1 autocorrelation| = {ac:.2f}; block bootstrap + HAC errors used"))
    if discovery is not None and len(discovery.edges):
        non_data = (discovery.edges.orientation != "data").sum()
        rows.append(("Edges oriented by data", "pass" if non_data == 0 else "warn",
                     f"{len(discovery.edges) - non_data}/{len(discovery.edges)} by data, {non_data} by domain prior / heuristic"))
        ms = discovery.edges.adjacency_stability.min()
        rows.append(("Edge stability", "pass" if ms >= 0.8 else ("warn" if ms >= 0.5 else "fail"),
                     f"weakest edge present in {ms:.0%} of block-bootstrap resamples" if not np.isnan(ms) else "n/a"))
    if scm is not None:
        low = {k: v for k, v in scm.r2.items() if v < 0.3}
        rows.append(("Mechanism fit (R²)", "pass" if not low else "warn",
                     "all node models R² ≥ 0.30" if not low else "low R²: " + ", ".join(f"{k} ({v:.2f})" for k, v in low.items())))
    rows.append(("Causal sufficiency", "warn", "Cannot be tested from data: unmeasured confounders may exist."))
    return pd.DataFrame(rows, columns=["check", "status", "detail"])
