"""Interactive Plotly rendering of the causal graph (layered layout, arrows, strength-scaled edges)."""
from __future__ import annotations

import networkx as nx
import numpy as np
import plotly.graph_objects as go

from config import INTERVENTION_CANDIDATES, VARIABLE_META

ACTIONABLE = {c["variable"] for c in INTERVENTION_CANDIDATES}


def layered_layout(G: nx.DiGraph, tiers: dict | None = None) -> dict:
    """x = process layer (tier rank, falls back to topological generation); y spread evenly inside a layer."""
    if tiers:
        ranks = {v: r for r, v in enumerate(sorted(set(tiers.values())))}
        layer = {n: ranks.get(tiers.get(n, 1), 1) for n in G.nodes}
    else:
        layer = {}
        for i, gen in enumerate(nx.topological_generations(G)):
            for n in gen:
                layer[n] = i
    by = {}
    for n, l in layer.items():
        by.setdefault(l, []).append(n)
    pos = {}
    for l, nodes in by.items():
        nodes = sorted(nodes)
        for k, n in enumerate(nodes):
            pos[n] = (l, (len(nodes) - 1) / 2 - k)
    return pos


def _label(n):
    return VARIABLE_META.get(n, {}).get("label", n.replace("_", " ").title())


def plot_causal_graph(result, target: str | None = None, highlight: str | None = None, diff: dict | None = None,
                      height: int = 560, show_weak: bool = True) -> go.Figure:
    G, edges = result.graph, result.edges
    pos = layered_layout(G, result.tiers)
    up = set(nx.ancestors(G, highlight)) if highlight in G else set()
    down = set(nx.descendants(G, highlight)) if highlight in G else set()
    fig = go.Figure()
    wmax = max([abs(r.strength) for r in edges.itertuples()] + [0.01])
    added = {tuple(e) for e in (diff or {}).get("added", [])}
    for r in edges.itertuples():
        (x0, y0), (x1, y1) = pos[r.source], pos[r.target]
        w = 1.2 + 5.0 * abs(r.strength) / wmax
        col = "#2e8b57" if r.strength > 0 else "#c0392b"
        dash = "solid" if r.orientation == "data" else ("dash" if r.orientation == "domain_prior" else "dot")
        op = 0.85
        if highlight:
            inpath = (r.source == highlight and r.target in down) or (r.target == highlight and r.source in up) or \
                     (r.source in up | {highlight} and r.target in up | {highlight}) or \
                     (r.source in down | {highlight} and r.target in down | {highlight})
            op = 0.95 if inpath else 0.12
        if (r.source, r.target) in added:
            col = "#1f77b4"
        fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", line=dict(width=w, color=col, dash=dash),
                                 opacity=op, hoverinfo="skip", showlegend=False))
        fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                           arrowhead=3, arrowsize=1.3, arrowwidth=max(w * 0.6, 1.2), arrowcolor=col, opacity=op,
                           standoff=22, startstandoff=22)
        stab = "n/a" if np.isnan(r.stability) else f"{r.stability:.0%}"
        fig.add_trace(go.Scatter(
            x=[(x0 + x1) / 2], y=[(y0 + y1) / 2], mode="markers", marker=dict(size=14, opacity=0), showlegend=False,
            hovertemplate=(f"<b>{_label(r.source)} → {_label(r.target)}</b><br>strength (std. coef.): {r.strength:+.3f}"
                           f"<br>correlation: {r.correlation:+.3f}<br>bootstrap stability: {stab}"
                           f"<br>orientation evidence: {r.orientation}<extra></extra>")))
    xs, ys, txt, cols, lines, hov = [], [], [], [], [], []
    for n in G.nodes:
        x, y = pos[n]
        xs.append(x); ys.append(y); txt.append(_label(n))
        role = "outcome" if n == target else ("exogenous" if G.in_degree(n) == 0 else "intermediate")
        cols.append({"outcome": "#c0392b", "exogenous": "#2b6cb0", "intermediate": "#6c7a89"}[role])
        lines.append("#f5a623" if n in ACTIONABLE else "#ffffff")
        hov.append(f"<b>{_label(n)}</b> ({role})<br>parents: {', '.join(G.predecessors(n)) or '-'}"
                   f"<br>children: {', '.join(G.successors(n)) or '-'}"
                   f"{'<br><b>actionable lever</b>' if n in ACTIONABLE else ''}")
    nop = [1.0 if (not highlight or n == highlight or n in up or n in down) else 0.25 for n in G.nodes]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers+text", text=txt, textposition="bottom center",
                             marker=dict(size=34, color=cols, line=dict(width=4, color=lines), opacity=nop),
                             hovertext=hov, hoverinfo="text", showlegend=False, textfont=dict(size=12)))
    for name, c in [("Outcome", "#c0392b"), ("Exogenous / root", "#2b6cb0"), ("Intermediate", "#6c7a89")]:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=12, color=c), name=name))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=12, color="white", line=dict(width=3, color="#f5a623")),
                             name="Actionable lever (orange ring)"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color="#2e8b57", width=3), name="Positive effect"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color="#c0392b", width=3), name="Negative effect"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color="#555", dash="dash", width=2),
                             name="Direction from domain prior"))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                      xaxis=dict(visible=False, range=[-0.6, max(x for x, _ in pos.values()) + 0.6]),
                      yaxis=dict(visible=False, range=[min(y for _, y in pos.values()) - 0.9, max(y for _, y in pos.values()) + 0.7]),
                      legend=dict(orientation="h", y=-0.02, x=0, font=dict(size=11)), hoverlabel=dict(font_size=12))
    return fig
