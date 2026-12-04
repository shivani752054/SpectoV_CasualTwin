"""Causal discovery: PC-stable (Fisher-z) + Meek rules + domain-tier priors + ANM fallback + block-bootstrap stability.

Orientation evidence is tracked per edge:
    'data'          - collider (v-structure) test or Meek propagation
    'domain_prior'  - coarse physical process order (tiers); never used to *add* edges, only to orient
    'anm_heuristic' - additive-noise-model residual-independence heuristic (low confidence)
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

from config import DEFAULT_TIER, DISCOVERY_DEFAULTS, RANDOM_SEED, TARGET_TIER, VARIABLE_META
from utils.preprocessing import block_bootstrap_idx


# ----------------------------------------------------------------------------- statistics
def _fisher_z_p(C: np.ndarray, n: int, i: int, j: int, S: tuple) -> float:
    idx = [i, j, *S]
    P = np.linalg.pinv(C[np.ix_(idx, idx)])
    r = -P[0, 1] / np.sqrt(abs(P[0, 0] * P[1, 1]) + 1e-12)
    r = float(np.clip(r, -0.999999, 0.999999))
    z = 0.5 * np.log((1 + r) / (1 - r))
    return float(2 * stats.norm.sf(np.sqrt(max(n - len(S) - 3, 1)) * abs(z)))


def _dcor(x: np.ndarray, y: np.ndarray) -> float:
    a = np.abs(x[:, None] - x[None, :])
    b = np.abs(y[:, None] - y[None, :])
    A = a - a.mean(0) - a.mean(1)[:, None] + a.mean()
    B = b - b.mean(0) - b.mean(1)[:, None] + b.mean()
    dxy, dxx, dyy = (A * B).mean(), (A * A).mean(), (B * B).mean()
    return float(np.sqrt(max(dxy, 0) / np.sqrt(dxx * dyy))) if dxx * dyy > 0 else 0.0


def _anm_direction(x: np.ndarray, y: np.ndarray, rng, m: int = 500) -> int:
    """+1 if x->y is more plausible, -1 otherwise (lower residual/regressor dependence wins)."""
    if len(x) > m:
        k = rng.choice(len(x), m, replace=False)
        x, y = x[k], y[k]
    def score(a, b):
        res = b - np.polyval(np.polyfit(a, b, 3), a)
        return _dcor(a, res)
    return 1 if score(x, y) <= score(y, x) else -1



def _logit_ll(X: np.ndarray, y: np.ndarray, ridge: float = 1e-3, iters: int = 30) -> float:
    X1 = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(X1.shape[1])
    for _ in range(iters):
        z = np.clip(X1 @ w, -30, 30)
        pr = 1 / (1 + np.exp(-z))
        g = X1.T @ (y - pr) - ridge * w
        H = (X1 * (pr * (1 - pr))[:, None]).T @ X1 + ridge * np.eye(len(w)) + 1e-8 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w += step
        if np.abs(step).max() < 1e-6:
            break
    z = X1 @ w
    return float(np.sum(y * z - np.logaddexp(0, z)))


def _design(X: np.ndarray, cols: list) -> np.ndarray:
    if not cols:
        return np.zeros((len(X), 0))
    return np.column_stack([np.column_stack([X[:, c], X[:, c] ** 2]) for c in cols])


def refine_target_parents(X: np.ndarray, t: int, parents: set, alpha: float, tier: list, pool: set | None = None) -> set:
    """Binary outcomes violate Fisher-z assumptions, so the parent set of the target is re-selected with
    logistic likelihood-ratio tests (linear + quadratic term per candidate), forward then backward."""
    y = (X[:, t] > X[:, t].min()).astype(float)
    cands = [c for c in range(X.shape[1]) if c != t and tier[c] <= tier[t] and (pool is None or c in pool or c in parents)]
    S = [c for c in parents if c in cands]

    def lrt(full, red):
        ll_f = _logit_ll(_design(X, full), y)
        ll_r = _logit_ll(_design(X, red), y)
        return float(stats.chi2.sf(max(2 * (ll_f - ll_r), 0), 2 * (len(full) - len(red))))
    for _ in range(len(cands)):                                   # forward
        best = min(((lrt(S + [c], S), c) for c in cands if c not in S), default=(1.0, None))
        if best[0] < alpha:
            S.append(best[1])
        else:
            break
    for s in list(S):                                             # backward
        if len(S) > 1 and lrt(S, [x for x in S if x != s]) > alpha:
            S.remove(s)
    return set(S)

# ----------------------------------------------------------------------------- PC algorithm
def pc_skeleton(C: np.ndarray, n: int, alpha: float, max_depth: int, tier: list | None = None):
    p = C.shape[0]
    adj = {i: set(range(p)) - {i} for i in range(p)}
    sepset: dict = {}
    pval: dict = {}
    for depth in range(max_depth + 1):
        snap = {i: set(a) for i, a in adj.items()}          # PC-stable: adjacency fixed within a level
        removed_any = False
        for i in range(p):
            for j in sorted(snap[i]):
                if j < i or j not in adj[i]:
                    continue
                found = False
                lim = max(tier[i], tier[j]) if tier is not None else None
                for base in (snap[i] - {j}, snap[j] - {i}):
                    if lim is not None:
                        # tiered PC: variables from a later process stage than both endpoints cannot be ancestors,
                        # and conditioning on such descendants / colliders can only distort the test.
                        base = {k for k in base if tier[k] <= lim}
                    if len(base) < depth:
                        continue
                    for S in itertools.combinations(sorted(base), depth):
                        pv = _fisher_z_p(C, n, i, j, S)
                        if pv > alpha:
                            adj[i].discard(j)
                            adj[j].discard(i)
                            sepset[(i, j)] = sepset[(j, i)] = set(S)
                            pval[(i, j)] = pv
                            found = removed_any = True
                            break
                    if found:
                        break
        if not removed_any and depth > 0:
            break
    return adj, sepset, pval


def _meek(directed: set, undirected: set, adj: dict) -> None:
    def adjacent(a, b):
        return b in adj[a]
    changed = True
    while changed:
        changed = False
        for u in list(undirected):
            a, b = tuple(u)
            for x, y in ((a, b), (b, a)):               # try orienting x -> y
                if frozenset((x, y)) not in undirected:
                    continue
                r1 = any((w, x) in directed and not adjacent(w, y) for w in adj[x] if w != y)
                r2 = any((x, w) in directed and (w, y) in directed for w in adj[x] if w != y)
                r3 = False
                ws = [w for w in adj[x] if frozenset((x, w)) in undirected and (w, y) in directed]
                for w1, w2 in itertools.combinations(ws, 2):
                    if not adjacent(w1, w2):
                        r3 = True
                if r1 or r2 or r3:
                    undirected.discard(frozenset((x, y)))
                    directed.add((x, y))
                    changed = True
                    break


def orient(adj: dict, sepset: dict, tier: list, X: np.ndarray, rng, use_anm: bool = True):
    p = len(adj)
    directed: set = set()
    undirected = {frozenset((i, j)) for i in range(p) for j in adj[i] if i < j}
    source: dict = {}

    def allowed(a, b):
        return tier[a] <= tier[b]                      # never orient from a later tier to an earlier one

    # 1. colliders
    for k in range(p):
        for i, j in itertools.combinations(sorted(adj[k]), 2):
            if j in adj[i] or k in sepset.get((i, j), {k}):
                continue
            for a, b in ((i, k), (j, k)):
                if (b, a) in directed or not allowed(a, b):
                    continue
                if frozenset((a, b)) in undirected:
                    undirected.discard(frozenset((a, b)))
                    directed.add((a, b))
                    source[(a, b)] = "data"
    _meek(directed, undirected, adj)
    for e in directed:
        source.setdefault(e, "data")
    # 2. domain tiers for the rest
    for u in list(undirected):
        a, b = tuple(u)
        if tier[a] < tier[b]:
            undirected.discard(u); directed.add((a, b)); source[(a, b)] = "domain_prior"
        elif tier[b] < tier[a]:
            undirected.discard(u); directed.add((b, a)); source[(b, a)] = "domain_prior"
    before = set(directed)
    _meek(directed, undirected, adj)
    for e in directed - before:
        source[e] = "data"
    # 3. ANM fallback
    for u in list(undirected):
        a, b = sorted(tuple(u))
        if use_anm:
            d = _anm_direction(X[:, a], X[:, b], rng)
            e = (a, b) if d == 1 else (b, a)
        else:
            e = (a, b)
        undirected.discard(u); directed.add(e); source[e] = "anm_heuristic"
    return directed, source


def _break_cycles(directed: set, strengths: dict) -> set:
    G = nx.DiGraph(list(directed))
    while not nx.is_directed_acyclic_graph(G):
        cyc = nx.find_cycle(G)
        weakest = min(cyc, key=lambda e: strengths.get((e[0], e[1]), 0))
        G.remove_edge(weakest[0], weakest[1])
    return set(G.edges())


def _run_pc(X: np.ndarray, tier: list, alpha: float, max_depth: int, rng, use_anm: bool = True,
            target_idx: int | None = None, alpha_target: float = 0.01):
    C = np.corrcoef(X, rowvar=False)
    C = np.nan_to_num(C)
    adj, sep, pv = pc_skeleton(C, len(X), alpha, max_depth, tier)
    directed, source = orient(adj, sep, tier, X, rng, use_anm)
    if target_idx is not None:
        old = {i for (i, j) in directed if j == target_idx}
        new = refine_target_parents(X, target_idx, old, alpha_target, tier)
        directed = {e for e in directed if e[1] != target_idx and e[0] != target_idx} | {(i, target_idx) for i in new}
        for i in new:
            source[(i, target_idx)] = "data"
        adj[target_idx] = set(new)
        for i in range(len(adj)):
            if i != target_idx:
                adj[i].discard(target_idx)
                if i in new:
                    adj[i].add(target_idx)
    pc = {}
    for (i, j) in directed:
        pc[(i, j)] = float(np.corrcoef(X[:, i], X[:, j])[0, 1])
    directed = _break_cycles(directed, {k: abs(v) for k, v in pc.items()})
    return directed, source, adj


# ----------------------------------------------------------------------------- results
@dataclass
class DiscoveryResult:
    variables: list
    edges: pd.DataFrame
    graph: nx.DiGraph
    meta: dict = field(default_factory=dict)
    tiers: dict = field(default_factory=dict)

    def upstream(self, v):
        return sorted(nx.ancestors(self.graph, v))

    def downstream(self, v):
        return sorted(nx.descendants(self.graph, v))

    def parents(self, v):
        return sorted(self.graph.predecessors(v))

    def children(self, v):
        return sorted(self.graph.successors(v))


def default_tiers(columns, target) -> dict:
    t = {}
    for c in columns:
        t[c] = TARGET_TIER if c == target else VARIABLE_META.get(c, {}).get("tier", DEFAULT_TIER)
    return t


def standardized_edge_strengths(df: pd.DataFrame, G: nx.DiGraph) -> dict:
    """Standardised OLS coefficients of each node on its parents (linear approximation of edge strength)."""
    Z = (df - df.mean()) / df.std(ddof=0).replace(0, 1)
    out = {}
    for node in G.nodes:
        par = list(G.predecessors(node))
        if not par:
            continue
        A = Z[par].values
        beta, *_ = np.linalg.lstsq(A, Z[node].values, rcond=None)
        for p_, b in zip(par, beta):
            out[(p_, node)] = float(b)
    return out


def discover(df: pd.DataFrame, target: str, tiers: dict | None = None, alpha: float = None, max_depth: int = None,
             n_bootstrap: int = None, block: int = None, min_stability: float = None, seed: int = RANDOM_SEED,
             progress=None, alpha_target: float = 0.01) -> DiscoveryResult:
    d = DISCOVERY_DEFAULTS
    alpha = d["alpha"] if alpha is None else alpha
    max_depth = d["max_depth"] if max_depth is None else max_depth
    n_bootstrap = d["n_bootstrap"] if n_bootstrap is None else n_bootstrap
    block = d["block"] if block is None else block
    min_stability = d["min_stability"] if min_stability is None else min_stability
    t0 = time.time()
    cols = [c for c in df.columns if df[c].nunique() > 1]
    if len(cols) < 3:
        raise ValueError("Need at least 3 non-constant variables for causal discovery.")
    if len(df) < 100:
        raise ValueError("Need at least 100 rows for causal discovery.")
    tiers = {**default_tiers(cols, target), **(tiers or {})}
    tier = [tiers[c] for c in cols]
    X = ((df[cols] - df[cols].mean()) / df[cols].std(ddof=0)).values
    rng = np.random.default_rng(seed)
    t_idx = cols.index(target) if target in cols else None
    directed, source, adj = _run_pc(X, tier, alpha, max_depth, rng, True, t_idx, alpha_target)
    # block-bootstrap stability
    dir_cnt, adj_cnt = {}, {}
    for b in range(n_bootstrap):
        idx = block_bootstrap_idx(len(X), block, rng)
        try:
            dd, _, aa = _run_pc(X[idx], tier, alpha, max_depth, rng, True, t_idx, alpha_target)
        except Exception:
            continue
        for e in dd:
            dir_cnt[e] = dir_cnt.get(e, 0) + 1
            adj_cnt[frozenset(e)] = adj_cnt.get(frozenset(e), 0) + 1
        if progress:
            progress((b + 1) / n_bootstrap)
    nb = max(n_bootstrap, 1)
    # edges into the outcome come from a collinearity-prone logistic selection: they are kept at a lower stability
    # threshold, and their stability is shown to the user rather than hidden.
    keep = {e for e in directed if n_bootstrap == 0 or adj_cnt.get(frozenset(e), 0) / nb >=
            (min_stability * 0.5 if e[1] == t_idx else min_stability)}
    G = nx.DiGraph()
    G.add_nodes_from(cols)
    G.add_edges_from((cols[i], cols[j]) for i, j in keep)
    beta = standardized_edge_strengths(df[cols], G)
    Z = df[cols]
    rows = []
    for (i, j) in sorted(keep):
        s, t_ = cols[i], cols[j]
        rows.append(dict(source=s, target=t_, strength=beta.get((s, t_), 0.0),
                         correlation=float(np.corrcoef(Z[s], Z[t_])[0, 1]),
                         stability=(dir_cnt.get((i, j), 0) / nb) if n_bootstrap else np.nan,
                         adjacency_stability=(adj_cnt.get(frozenset((i, j)), 0) / nb) if n_bootstrap else np.nan,
                         orientation=source.get((i, j), "data")))
    edges = pd.DataFrame(rows, columns=["source", "target", "strength", "correlation", "stability",
                                        "adjacency_stability", "orientation"])
    if len(edges):
        edges = edges.reindex(edges.strength.abs().sort_values(ascending=False).index).reset_index(drop=True)
    meta = dict(method="PC-stable (Fisher-z partial-correlation CI tests) + collider/Meek orientation; outcome parents re-selected with logistic likelihood-ratio tests",
                alpha=alpha, alpha_target=alpha_target, max_depth=max_depth, n_bootstrap=n_bootstrap, block=block, min_stability=min_stability,
                n_rows=len(df), n_vars=len(cols), runtime_s=round(time.time() - t0, 2),
                n_edges=len(edges), by_orientation=edges["orientation"].value_counts().to_dict() if len(edges) else {})
    return DiscoveryResult(cols, edges, G, meta, {c: tiers[c] for c in cols})


def diff_graphs(old: DiscoveryResult | None, new: DiscoveryResult) -> dict:
    """Edge-level change log between two discovery runs (dynamic graph update)."""
    if old is None:
        return dict(added=[], removed=[], reversed=[], changed=[])
    o = {(r.source, r.target): r.strength for r in old.edges.itertuples()}
    n = {(r.source, r.target): r.strength for r in new.edges.itertuples()}
    rev = [(a, b) for (a, b) in n if (b, a) in o and (a, b) not in o]
    added = [e for e in n if e not in o and (e[1], e[0]) not in o]
    removed = [e for e in o if e not in n and (e[1], e[0]) not in n]
    changed = [(e, o[e], n[e]) for e in n if e in o and abs(n[e] - o[e]) > 0.1 * max(abs(o[e]), 1e-6) and abs(n[e] - o[e]) > 0.05]
    return dict(added=added, removed=removed, reversed=rev, changed=changed)


def compare_to_truth(edges: list, truth: list) -> dict:
    """Skeleton + orientation precision/recall against a known DAG (synthetic validation only)."""
    est = {(r.source, r.target) for r in edges.itertuples()}
    tr = {tuple(e) for e in truth}
    skel_e, skel_t = {frozenset(e) for e in est}, {frozenset(e) for e in tr}
    tp_s = len(skel_e & skel_t)
    tp_d = len(est & tr)
    f = lambda a, b: a / b if b else 0.0
    return dict(skeleton_precision=f(tp_s, len(skel_e)), skeleton_recall=f(tp_s, len(skel_t)),
                directed_precision=f(tp_d, len(est)), directed_recall=f(tp_d, len(tr)),
                missing=sorted(tr - est), extra=sorted(est - tr))
