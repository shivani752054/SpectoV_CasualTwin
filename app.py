"""CausalTwin - Streamlit application.  Run:  streamlit run app.py"""
from __future__ import annotations

import copy
import json
import warnings

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from engine import WINDOWS, CausalTwinEngine, TwinParams
from models.causal_discovery import default_tiers
from models.failure_prediction import HAS_XGB
from models.intervention_simulator import Intervention
from models.recommendation_engine import display_columns
from utils import explanations as ex
from utils.data_loader import (detect_timestamp_column, excel_sheets, load_sample, read_table, validate_dataframe,
                               validate_events)
from utils.graph_visualization import plot_causal_graph
from utils.preprocessing import (clean_dataframe, derive_target_from_events, derive_target_from_rule,
                                 events_to_features, merge_sources)

warnings.filterwarnings("ignore")
st.set_page_config(page_title="CausalTwin", page_icon="🧬", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.block-container{padding-top:1.4rem;max-width:1500px}
.ct-hero{background:linear-gradient(120deg,#0b3c5d 0%,#0b6e99 60%,#1ca3a3 100%);color:white;padding:18px 24px;border-radius:12px;margin-bottom:14px}
.ct-hero h1{margin:0;font-size:1.7rem;color:white}.ct-hero p{margin:2px 0 0 0;opacity:.92;font-size:.95rem}
.ct-card{background:#f2f6fa;border:1px solid #dce6ef;border-radius:10px;padding:12px 16px;margin-bottom:10px}
.ct-reco{background:#eaf7ee;border:1px solid #9fd5b0;border-radius:10px;padding:14px 18px;margin-bottom:12px}
.ct-alert-critical{background:#fdecea;border-left:5px solid #c0392b;padding:8px 12px;margin:6px 0;border-radius:4px}
.ct-alert-warning{background:#fff6e5;border-left:5px solid #f5a623;padding:8px 12px;margin:6px 0;border-radius:4px}
.ct-alert-ok{background:#eaf7ee;border-left:5px solid #2e8b57;padding:8px 12px;margin:6px 0;border-radius:4px}
.ct-small{font-size:.8rem;color:#5b6b7a}
</style>""", unsafe_allow_html=True)

PAGES = ["A. Home Dashboard", "B. Data Ingestion", "C. Causal Discovery", "D. Correlation vs Causation",
         "E. What-If Simulator", "F. Recommendation Engine", "G. Confidence & Explanation"]
SS = st.session_state


# ============================================================================ state helpers
def badge(kind: str, text: str | None = None):
    st.markdown(ex.badge_html(kind, text), unsafe_allow_html=True)


def engine() -> CausalTwinEngine | None:
    return SS.get("engine")


def need_engine() -> CausalTwinEngine:
    e = engine()
    if e is None:
        st.warning("No digital twin is built yet. Go to **B. Data Ingestion** and load the demo or upload data.")
        st.stop()
    return e


@st.cache_resource(show_spinner=False)
def _demo_engine(kind: str):
    raw, ev = load_sample()
    df, log = clean_dataframe(raw, "timestamp", "failure")
    e = CausalTwinEngine(df, "failure", TwinParams(), ev, synthetic=True).fit()
    return e, raw, ev, log


def load_demo(kind: str = "clean"):
    with st.spinner("Building the causal digital twin from the synthetic demo dataset (first run ~20 s)…"):
        e, raw, ev, log = _demo_engine(kind)
    SS.engine = copy.deepcopy(e)
    SS.raw_frames = {"sample_dataset.csv": raw}
    SS.events_raw = ev
    SS.clean_log = log
    SS.validation = validate_dataframe(raw, "timestamp", "failure")
    SS.synthetic = True
    SS.pop("rec", None)
    SS.pop("refute", None)


def fit_engine(df, target, events, synthetic, params: TwinParams | None = None):
    bar = st.progress(0.0, text="Starting…")
    e = CausalTwinEngine(df, target, params or TwinParams(), events, synthetic)
    e.fit(lambda msg, f: bar.progress(f, text=msg))
    bar.empty()
    SS.engine = e
    SS.synthetic = synthetic
    SS.pop("rec", None)
    SS.pop("refute", None)


def lab(v):
    return ex.label(v)


def pct(x, d=1):
    return f"{x:.{d}%}"


def show_df(df, **kw):
    st.dataframe(df, use_container_width=True, hide_index=True, **kw)


if engine() is None and not SS.get("demo_declined"):
    load_demo()

# ============================================================================ sidebar
with st.sidebar:
    st.markdown("## 🧬 CausalTwin")
    st.caption(config.APP_TAGLINE)
    page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.divider()
    e_ = engine()
    if e_ is not None:
        st.markdown(f"**Dataset:** {e_.df.shape[0]:,} rows × {e_.df.shape[1]} vars  \n"
                    f"**Span:** {e_.df.index[0]:%Y-%m-%d} → {e_.df.index[-1]:%Y-%m-%d}  \n"
                    f"**Failure rate:** {e_.df[e_.target].mean():.2%}  \n"
                    f"**Source:** {'🧪 synthetic demo' if SS.get('synthetic') else '📂 user upload'}")
    st.divider()
    st.markdown("**Data-kind legend**")
    for k, v in config.DATA_KINDS.items():
        st.markdown(ex.badge_html(k) + f"<div class='ct-small'>{v['desc']}</div>", unsafe_allow_html=True)
    st.divider()
    st.caption(config.HACKATHON)

st.markdown(f"<div class='ct-hero'><h1>CausalTwin</h1><p>{config.APP_TAGLINE} — correlation tells you what "
            f"moves together; intervention analysis tells you what to change.</p></div>", unsafe_allow_html=True)


# ============================================================================ A. HOME
def page_home():
    e = need_engine()
    d = e.df
    with st.expander("Project overview", expanded=False):
        st.markdown("""
**CausalTwin** continuously builds a causal representation of a dynamic system and uses it to answer *why* it fails and *what to do*:
1. **Ingest** heterogeneous time-series + event data (CSV / Excel) with validation.  2. **Discover** a directed causal graph (tiered PC-stable + bootstrap stability).
3. **Separate** correlation from intervention effects (backdoor adjustment, g-formula, refutation tests).  4. **Simulate** what-if interventions with do()-style graph surgery.
5. **Recommend** the smallest effective intervention, ranked by risk reduction and cost.  6. **Explain** with confidence intervals, assumptions and evidence grades.""")
    pos = SS.get("snap_pos", len(d) - 1)
    c1, c2 = st.columns([3, 1])
    with c1:
        st.caption("Operating snapshot: the latest observation by default. Use the buttons to inspect the highest-risk recent hour.")
    with c2:
        b1, b2 = st.columns(2)
        if b1.button("Peak-risk hour"):
            SS.snap_pos = e.peak_risk_position()
            st.rerun()
        if b2.button("Latest"):
            SS.snap_pos = len(d) - 1
            st.rerun()
    st_ = e.status(pos)
    c = st.columns(5)
    c[0].metric("Failure probability, next 24 h", pct(st_["risk_24h"]), f"{(st_['risk_24h'] - st_['base_rate']) * 100:+.1f} pts vs base rate",
                delta_color="inverse")
    c[1].metric("Failure probability, this hour", pct(st_["risk_now"]))
    c[2].metric("Equipment health (index)", f"{st_['health']:.1f}")
    c[3].metric("Observed failures, last 30 d", int(d[e.target].iloc[max(0, pos - 720):pos + 1].sum()))
    c[4].metric("Snapshot time", f"{st_['as_of']:%d %b %H:%M}")
    cc = st.columns(2)
    with cc[0]:
        badge("predicted", "MODEL-PREDICTED RISK")
        badge("observed", "OBSERVED FAILURES")
    seg = slice(max(0, pos - 24 * 30), pos + 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d.index[seg], y=e.risk.iloc[seg], name="Predicted failure probability (out-of-fold)",
                             line=dict(color="#9467bd", width=1.6)))
    f = d[e.target].iloc[seg] > 0
    fig.add_trace(go.Scatter(x=d.index[seg][f.values], y=[max(e.risk.iloc[seg].max() * 1.05, 0.05)] * int(f.sum()), mode="markers",
                             name="Observed failure", marker=dict(color="#1f77b4", symbol="x", size=9)))
    fig.add_vline(x=st_["as_of"], line_dash="dot", line_color="#555")
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(tickformat=".0%"),
                      legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, width="stretch")
    L, R = st.columns([3, 2])
    with L:
        st.subheader("Current operating conditions")
        badge("observed")
        rows = []
        for v, val in st_["current"].items():
            z = st_["zscores"].get(v, 0)
            rows.append(dict(Variable=lab(v), Value=round(float(val), 3), Unit=config.VARIABLE_META.get(v, {}).get("unit", ""),
                             **{"24h mean vs history (SD)": round(float(z), 2)},
                             Status="🔴" if abs(z) >= 2 else ("🟠" if abs(z) >= 1.5 else "🟢")))
        show_df(pd.DataFrame(rows))
    with R:
        st.subheader("Important alerts")
        for a in e.alerts(pos):
            st.markdown(f"<div class='ct-alert-{a['level']}'>{a['text']}</div>", unsafe_allow_html=True)
        st.subheader("Top causal levers on failure")
        badge("causal")
        t = e.effects[e.effects.has_causal_path].copy()
        t = t.reindex(t.scm_effect.abs().sort_values(ascending=False).index).head(5)
        for r in t.itertuples():
            st.markdown(f"- **{lab(r.variable)}**: +1 SD intervention changes failure probability by "
                        f"{r.scm_effect * 100:+.2f} pts (95% CI {r.scm_ci_low * 100:+.2f} to {r.scm_ci_high * 100:+.2f})")
        sp = e.effects[(~e.effects.has_causal_path) & (e.effects.abs_corr >= 0.15)]
        if len(sp):
            st.info("Correlated but **not** causal: " + ", ".join(lab(v) for v in sp.variable) +
                    ". Changing these would not change failure risk.")
    st.caption("Risk curve uses out-of-fold predictions (contiguous time blocks held out), so it is an honest historical estimate.")


# ============================================================================ B. DATA INGESTION
def page_data():
    st.subheader("Data ingestion & validation")
    src = st.radio("Data source", ["Demo dataset (synthetic, documented SCM)", "Messy demo (validation showcase)",
                                   "Upload my own CSV / Excel files"], horizontal=True)
    frames, ev_raw = {}, None
    if src.startswith("Demo"):
        if st.button("Reload demo twin"):
            load_demo()
            st.rerun()
        frames = SS.get("raw_frames", {}) if SS.get("synthetic") else {}
        ev_raw = SS.get("events_raw")
    elif src.startswith("Messy"):
        raw = read_table(str(config.SAMPLE_MESSY))
        frames = {"sample_dataset_messy.csv": raw}
        st.info("This file intentionally contains missing values, duplicate rows, text in numeric columns, outliers "
                "and unsorted timestamps. Review the validation tabs, then build the twin.")
    else:
        ups = st.file_uploader("Time-series files (CSV / Excel). Several files with different sampling rates are merged onto a common grid.",
                               type=["csv", "xlsx", "xls", "txt", "tsv"], accept_multiple_files=True)
        evf = st.file_uploader("Optional event log (columns: timestamp, event_type[, description])", type=["csv", "xlsx", "xls"])
        for u in ups or []:
            try:
                sheet = 0
                if u.name.lower().endswith((".xlsx", ".xls")):
                    sheet = st.selectbox(f"Sheet for {u.name}", excel_sheets(u), key=f"sh_{u.name}")
                frames[u.name] = read_table(u, u.name, sheet)
            except Exception as ex_:
                st.error(f"Could not read {u.name}: {ex_}")
        if evf is not None:
            try:
                ev_raw = read_table(evf, evf.name)
                ok, msgs = validate_events(ev_raw)
                if not ok:
                    st.error(" ".join(msgs))
                    ev_raw = None
                else:
                    ev_raw = ev_raw.rename(columns={c: c.lower() for c in ev_raw.columns})
            except Exception as ex_:
                st.error(f"Could not read the event file: {ex_}")
        if not frames:
            st.info("Upload at least one time-series file to continue. Tip: use `data/sample_dataset.csv` as a template.")

    if not frames:
        return
    names = list(frames)
    tabs = st.tabs(["Preview", "Validation", "Missing values", "Dataset statistics", "Events", "Build / rebuild twin", "Append new data"])
    first = frames[names[0]]
    with tabs[0]:
        badge("observed")
        for n in names:
            st.markdown(f"**{n}** — {frames[n].shape[0]:,} rows × {frames[n].shape[1]} columns")
            show_df(frames[n].head(50))
    reports = {}
    ts_cols = {}
    with tabs[1]:
        for n in names:
            cols = list(frames[n].columns)
            auto = detect_timestamp_column(frames[n])
            ts_cols[n] = st.selectbox(f"Timestamp column — {n}", cols, index=cols.index(auto) if auto in cols else 0, key=f"ts_{n}")
            tgt_guess = config.TARGET_COL if config.TARGET_COL in cols else None
            reports[n] = validate_dataframe(frames[n], ts_cols[n], tgt_guess)
            rep = reports[n]
            (st.success if rep.ok and not rep.warnings else (st.warning if rep.ok else st.error))(
                f"{n}: {len(rep.errors)} errors, {len(rep.warnings)} warnings, {len(rep.issues) - len(rep.errors) - len(rep.warnings)} notes")
            if rep.issues:
                iss = pd.DataFrame(rep.issues)
                iss["severity"] = iss.severity.map({"error": "🔴 error", "warning": "🟠 warning", "info": "🔵 info"})
                show_df(iss[["severity", "column", "message"]])
            c1, c2, c3 = st.columns(3)
            c1.metric("Duplicate rows", rep.duplicates.get("full_rows", 0))
            c2.metric("Duplicate timestamps", rep.duplicates.get("duplicate_timestamps", 0))
            c3.metric("Sampling step", rep.sampling.get("median_step", "n/a"))
            show_df(rep.dtypes)
    with tabs[2]:
        rep = reports[names[0]]
        show_df(rep.missing)
        miss = rep.missing[rep.missing.missing > 0]
        if len(miss):
            st.plotly_chart(px.bar(miss, x="column", y="pct", labels={"pct": "% missing"}, height=300), width="stretch")
        else:
            st.success("No missing values.")
    with tabs[3]:
        show_df(reports[names[0]].stats.reset_index().rename(columns={"index": "variable"}))
    with tabs[4]:
        if ev_raw is None:
            st.info("No event log loaded. Event data (alarms, maintenance, failures) can be uploaded in the upload mode.")
        else:
            ev = ev_raw.copy()
            ev["timestamp"] = pd.to_datetime(ev["timestamp"], errors="coerce")
            st.write(f"{len(ev):,} events; {ev['timestamp'].isna().sum()} with invalid timestamps.")
            cnt = ev["event_type"].value_counts().reset_index()
            cnt.columns = ["event_type", "count"]
            c1, c2 = st.columns([1, 2])
            with c1:
                show_df(cnt)
            with c2:
                st.plotly_chart(px.histogram(ev.dropna(subset=["timestamp"]), x="timestamp", color="event_type", nbins=60, height=300),
                                width="stretch")
    with tabs[5]:
        _build_panel(frames, ts_cols, ev_raw, reports, src)
    with tabs[6]:
        _append_panel()


def _build_panel(frames, ts_cols, ev_raw, reports, src):
    names = list(frames)
    first = frames[names[0]]
    st.markdown("##### 1. Failure target")
    all_cols = sorted({c for f in frames.values() for c in f.columns})
    modes = ["Existing binary column"]
    if ev_raw is not None:
        modes.append("Derive from event log")
    modes.append("Derive from a threshold rule")
    mode = st.radio("How is failure defined?", modes, horizontal=True)
    tgt_col, ev_name, rule = None, None, None
    if mode.startswith("Existing"):
        tgt_col = st.selectbox("Failure column (0/1)", all_cols, index=all_cols.index(config.TARGET_COL) if config.TARGET_COL in all_cols else 0)
    elif mode.startswith("Derive from event"):
        types = sorted(ev_raw["event_type"].astype(str).unique())
        ev_name = st.selectbox("Event type that marks a failure", types, index=types.index("failure") if "failure" in types else 0)
    else:
        c1, c2, c3 = st.columns(3)
        rc = c1.selectbox("Column", all_cols, index=all_cols.index("equipment_health") if "equipment_health" in all_cols else 0)
        op = c2.selectbox("Operator", ["<", "<=", ">", ">="])
        thr = c3.number_input("Threshold", value=float(pd.to_numeric(first[rc], errors="coerce").quantile(0.05)) if rc in first else 0.0)
        rule = (rc, op, thr)
    st.markdown("##### 2. Cleaning options")
    c1, c2, c3 = st.columns(3)
    max_gap = c1.number_input("Max gap to interpolate (steps)", 1, 48, 6)
    outl = c2.selectbox("Extreme outliers", ["Set to missing then interpolate", "Keep"])
    add_ev = c3.checkbox("Add non-failure event counts as variables", value=False, disabled=ev_raw is None)
    st.markdown("##### 3. Discovery parameters")
    c1, c2, c3, c4 = st.columns(4)
    alpha = c1.select_slider("CI-test α", [0.0001, 0.001, 0.01, 0.05], value=0.001)
    nb = c2.slider("Stability bootstraps", 0, 60, 25)
    ms = c3.slider("Min edge stability", 0.0, 1.0, 0.5, 0.05)
    es = c4.slider("Simulator ensemble size", 5, 60, 25)
    if st.button("⚙️ Process data & build causal twin", type="primary"):
        try:
            cleaned, logs = {}, []
            for n in names:
                if not reports[n].ok and not (mode != modes[0] and all(i["code"] in ("NO_TARGET", "TARGET_NOT_BINARY", "FEW_POSITIVES") for i in reports[n].errors)):
                    st.error(f"{n} has blocking validation errors. Fix them first.")
                    st.stop()
                tcol = tgt_col if (tgt_col in frames[n].columns) else None
                c, lg = clean_dataframe(frames[n], ts_cols[n], tcol, max_gap=int(max_gap), outlier_action="clip" if outl.startswith("Set") else "none")
                cleaned[n] = c
                logs += [f"[{n}] {x}" for x in lg]
            df = cleaned[names[0]] if len(names) == 1 else merge_sources(cleaned)
            if len(names) > 1:
                logs.append(f"Merged {len(names)} sources onto a common time grid ({len(df)} rows).")
            if ev_raw is not None and add_ev:
                f = events_to_features(ev_raw, df.index)
                f = f[[c for c in f.columns if "failure" not in c]]
                df = df.join(f)
                logs.append(f"Added event-count variables: {list(f.columns)}")
            if ev_name:
                df["failure"] = derive_target_from_events(ev_raw, df.index, ev_name)
                tgt = "failure"
            elif rule:
                df["failure"] = derive_target_from_rule(df, *rule)
                if rule[0] in df.columns:
                    df = df.drop(columns=rule[0])     # the defining column would make the target deterministic
                    logs.append(f"Dropped '{rule[0]}' from the variables because it defines the failure label.")
                tgt = "failure"
            else:
                tgt = tgt_col
            if tgt not in df.columns:
                st.error(f"Target '{tgt}' not found after cleaning.")
                st.stop()
            df[tgt] = (df[tgt] > 0).astype(int)
            df = df.dropna()
            const = [c for c in df.columns if df[c].nunique() <= 1]
            df = df.drop(columns=const)
            if int(df[tgt].sum()) < 20:
                st.error(f"Only {int(df[tgt].sum())} failure rows: not enough to learn from (need ≥ 20).")
                st.stop()
            params = TwinParams(alpha=alpha, n_bootstrap=nb, min_stability=ms, ensemble_size=es)
            fit_engine(df, tgt, ev_raw, src.startswith("Demo"), params)
            SS.clean_log = logs
            st.success("Digital twin built. Open the other sections from the sidebar.")
        except Exception as ex_:
            st.error(f"Build failed: {type(ex_).__name__}: {ex_}")
    if SS.get("clean_log"):
        with st.expander("Cleaning log (every change made to the raw data)", expanded=True):
            for x in SS.clean_log:
                st.markdown(f"- {x}")


def _append_panel():
    e = engine()
    if e is None:
        st.info("Build the twin first.")
        return
    st.markdown("Introduce **new data** and watch the causal graph update. The graph is re-learned from historical + new data and a change log is produced.")
    c1, c2 = st.columns(2)
    with c1:
        up = st.file_uploader("Upload a new batch (same columns)", type=["csv", "xlsx"], key="append_up")
        if up is not None and st.button("Append uploaded batch & update graph"):
            try:
                raw = read_table(up, up.name)
                c, lg = clean_dataframe(raw, detect_timestamp_column(raw) or raw.columns[0], e.target)
                with st.spinner("Re-learning the causal graph…"):
                    d = e.update(c)
                SS.last_update = d
                SS.pop("rec", None)
                st.success(f"Appended {len(c):,} rows; twin refit on {len(e.df):,} rows.")
            except Exception as ex_:
                st.error(f"Update failed: {ex_}")
    with c2:
        if SS.get("synthetic"):
            drift = st.checkbox("Simulate mechanism drift (cooling becomes less effective)", value=True)
            days = st.slider("New days of synthetic data", 10, 120, 60)
            if st.button("Generate & append a fresh synthetic batch"):
                from data.generate_data import SCMParams, generate
                p = SCMParams(fail_intercept=-5.3, temp_cool_gain=-6.0 if drift else -16.0)
                start = e.df.index[-1] + pd.Timedelta(hours=1)
                new, _, _, _ = generate(days, int(np.random.default_rng().integers(1, 10_000)), p, start=str(start))
                with st.spinner("Re-learning the causal graph…"):
                    SS.last_update = e.update(new)
                SS.pop("rec", None)
                st.success(f"Appended {len(new):,} rows ({'drifted' if drift else 'same'} mechanisms).")
    d = SS.get("last_update")
    if d:
        st.markdown("##### Graph change log")
        st.write(f"**Added:** {d['added'] or '—'}  \n**Removed:** {d['removed'] or '—'}  \n**Reversed:** {d['reversed'] or '—'}")
        if d["changed"]:
            show_df(pd.DataFrame([dict(edge=f"{a} → {b}", before=round(o, 3), after=round(n, 3)) for (a, b), o, n in d["changed"]]))
        else:
            st.caption("No edge changed materially in strength.")
    if len(e.graph_history) > 1:
        st.caption(f"Graph versions learned in this session: {len(e.graph_history)}")


# ============================================================================ C. DISCOVERY
def page_discovery():
    e = need_engine()
    R = e.discovery
    st.subheader("Discovered causal graph")
    badge("causal", "CAUSAL STRUCTURE (learned)")
    c1, c2 = st.columns([1, 3])
    with c1:
        focus = st.selectbox("Highlight upstream / downstream of", ["(none)"] + R.variables)
        stab_min = st.slider("Hide edges below stability", 0.0, 1.0, 0.0, 0.05)
        edges_view = R.edges[(R.edges.adjacency_stability.fillna(1) >= stab_min)]
        st.metric("Variables", len(R.variables))
        st.metric("Directed edges", len(R.edges))
        st.caption(f"Orientation evidence: {R.meta['by_orientation']}")
        st.caption(f"Discovery runtime: {R.meta['runtime_s']} s")
    with c2:
        import copy as _c
        Rv = _c.copy(R)
        Rv.edges = edges_view
        fig = plot_causal_graph(Rv, e.target, None if focus == "(none)" else focus, SS.get("last_update"))
        st.plotly_chart(fig, width="stretch")
        st.caption("Edge width = |standardised coefficient|; green = positive, red = negative; dashed = direction taken from the "
                   "domain prior; hover for stability and evidence. Orange ring = actionable lever.")
    if focus != "(none)":
        a, b = st.columns(2)
        up, down = R.upstream(focus), R.downstream(focus)
        a.markdown(f"**Upstream (potential causes) of {lab(focus)}** ({len(up)}): " + (", ".join(lab(x) for x in up) or "none — root cause variable"))
        b.markdown(f"**Downstream (potential effects) of {lab(focus)}** ({len(down)}): " + (", ".join(lab(x) for x in down) or "none — terminal variable"))
    st.markdown("##### Edge table")
    t = R.edges.copy()
    t["source"], t["target"] = t.source.map(lab), t.target.map(lab)
    show_df(t.round(3).rename(columns={"strength": "strength (std. coef.)", "stability": "direction stability",
                                       "adjacency_stability": "edge stability"}))
    L, Rr = st.columns(2)
    with L:
        with st.expander("Causal discovery methodology", expanded=True):
            m = R.meta
            st.markdown(f"""
**Algorithm:** {m['method']}.  
1. **Skeleton** — PC-stable removes an edge X–Y when a Fisher-z partial-correlation test finds X ⟂ Y | S (α = {m['alpha']}, |S| ≤ {m['max_depth']}). Conditioning sets are restricted to variables that are not *later* in the physical process order than both endpoints.
2. **Orientation** — colliders (v-structures) and Meek rules from the data; leftover edges oriented by the coarse **domain prior** (process order), then by an additive-noise-model heuristic. Each edge shows which evidence was used.
3. **Outcome parents** — the failure node is binary, so its parents are re-selected with logistic likelihood-ratio tests (linear + quadratic terms).
4. **Stability** — {m['n_bootstrap']} moving-block bootstrap resamples (block = {m['block']} steps) preserve autocorrelation; edges below {m['min_stability']:.0%} stability are pruned.
5. **Strength** — standardised OLS coefficient of each node on its parents.

*A discovered graph is a hypothesis implied by the data + assumptions, not proof of causation.*""")
    with Rr:
        with st.expander("Domain prior (process-order tiers) — editable", expanded=False):
            tiers = pd.DataFrame(dict(variable=R.variables, tier=[R.tiers[v] for v in R.variables]))
            ed = st.data_editor(tiers, hide_index=True, width="stretch", disabled=["variable"], key="tier_editor")
            st.caption("A variable cannot cause variables in an *earlier* tier. Equal tiers: direction learned from data.")
            c1, c2, c3 = st.columns(3)
            alpha = c1.select_slider("α", [0.0001, 0.001, 0.01, 0.05], value=R.meta["alpha"])
            nb = c2.slider("Bootstraps", 0, 60, R.meta["n_bootstrap"])
            ms = c3.slider("Min stability", 0.0, 1.0, float(R.meta["min_stability"]), 0.05)
            if st.button("Re-run discovery with these settings"):
                e.params = TwinParams(alpha=alpha, n_bootstrap=nb, min_stability=ms, ensemble_size=e.params.ensemble_size,
                                      effect_boot=e.params.effect_boot, tiers=dict(zip(ed.variable, ed.tier.astype(int))))
                bar = st.progress(0.0)
                e.fit(lambda m_, f: bar.progress(f, text=m_))
                bar.empty()
                SS.last_update = e.last_diff
                SS.pop("rec", None)
                st.rerun()
        if SS.get("synthetic") and config.GROUND_TRUTH_FILE.exists():
            from models.causal_discovery import compare_to_truth
            truth = json.loads(config.GROUND_TRUTH_FILE.read_text())
            cmp = compare_to_truth(R.edges, truth["edges"])
            with st.expander("Validation against the known synthetic graph", expanded=True):
                badge("simulated", "SYNTHETIC GROUND TRUTH")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Skeleton precision", pct(cmp["skeleton_precision"], 0))
                m2.metric("Skeleton recall", pct(cmp["skeleton_recall"], 0))
                m3.metric("Directed precision", pct(cmp["directed_precision"], 0))
                m4.metric("Directed recall", pct(cmp["directed_recall"], 0))
                st.caption(f"Missed edges: {cmp['missing'] or '—'} · Spurious edges: {cmp['extra'] or '—'}")


# ============================================================================ D. CORRELATION VS CAUSATION
def page_corr():
    e = need_engine()
    st.subheader("Correlation vs intervention-based causality")
    st.info("**Correlation** says two variables move together (possibly through a common cause). An **intervention effect** says what happens to "
            "the outcome if we *set* the variable. They differ whenever confounding, mediation or reverse causation is present.")
    L, Rr = st.columns(2)
    with L:
        badge("observed", "OBSERVED CORRELATION")
        method = st.radio("Method", ["pearson", "spearman"], horizontal=True)
        cm = e.df.corr(method=method)
        fig = px.imshow(cm, zmin=-1, zmax=1, color_continuous_scale="RdBu_r", text_auto=".2f", aspect="auto", height=520)
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")
    with Rr:
        badge("causal", "CAUSAL EFFECT ON FAILURE (g-formula)")
        t = e.effects.copy()
        t["label"] = t.variable.map(lab)
        t = t.sort_values("abs_corr")
        fig = go.Figure()
        fig.add_trace(go.Bar(y=t.label, x=t.correlation, orientation="h", name="Correlation with failure", marker_color="#1f77b4"))
        fig.add_trace(go.Bar(y=t.label, x=t.scm_rel, orientation="h", name="Causal: relative change in failure prob. for +1 SD",
                             marker_color="#2ca02c", error_x=dict(type="data", symmetric=False,
                                                                  array=(t.scm_ci_high - t.scm_effect) / max(e.df[e.target].mean(), 1e-9),
                                                                  arrayminus=(t.scm_effect - t.scm_ci_low) / max(e.df[e.target].mean(), 1e-9))))
        fig.update_layout(barmode="group", height=520, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.08),
                          xaxis_title="correlation r  |  relative effect (×)")
        st.plotly_chart(fig, width="stretch")
    st.markdown("##### Intervention effect estimates on failure")
    show = e.effects[["variable", "correlation", "naive_slope", "scm_effect", "scm_ci_low", "scm_ci_high", "scm_rel", "has_causal_path",
                      "adjustment_set", "verdict"]].copy()
    show["variable"] = show.variable.map(lab)
    show = show.rename(columns={"naive_slope": "naive slope (observational)", "scm_effect": "causal effect, +1 SD (prob. pts)",
                                "scm_ci_low": "CI low", "scm_ci_high": "CI high", "scm_rel": "relative to base rate"})
    show_df(show.round(4))
    sp = e.effects[(~e.effects.has_causal_path) & (e.effects.abs_corr >= 0.15)]
    for r in sp.itertuples():
        st.warning(f"**{lab(r.variable)}** has correlation {r.correlation:+.2f} with failure but there is **no directed causal path** "
                   f"to failure in the graph — it is a downstream marker of the same operating conditions. "
                   f"Intervening on it would not reduce failures.")
    st.markdown("##### Pairwise causal analysis")
    c1, c2, c3 = st.columns(3)
    vars_ = list(e.df.columns)
    T = c1.selectbox("Treatment (cause)", [v for v in vars_ if v != e.target], index=[v for v in vars_ if v != e.target].index("cooling_level") if "cooling_level" in vars_ else 0)
    Y = c2.selectbox("Outcome", [v for v in vars_ if v != T], index=[v for v in vars_ if v != T].index(e.target))
    est = e.analyzer.estimate(T, Y, n_boot=40)
    unit = "probability points" if Y == e.target else config.VARIABLE_META.get(Y, {}).get("unit", "units")
    badge("causal")
    m = st.columns(4)
    m[0].metric("Correlation (observed)", f"{est.correlation:+.3f}")
    m[1].metric(f"Backdoor-adjusted effect, +1 SD of {lab(T)}", f"{est.effect_delta:+.4f}", help=f"in {unit}")
    m[2].metric("95% CI", f"[{est.ci_low:+.4f}, {est.ci_high:+.4f}]")
    m[3].metric("Naive slope / per-unit causal", f"{est.naive_slope:+.4f} / {est.effect_per_unit:+.4f}")
    st.markdown(f"- **Identification:** adjust for `{', '.join(est.adjustment_set) or 'nothing (root variable)'}` "
                f"(backdoor criterion {'verified by d-separation' if est.backdoor_valid else 'NOT verified'}).  \n"
                f"- **Method:** {est.method}.  \n- **Directed path T→Y in graph:** {'yes' if est.has_causal_path else 'no'}.")
    for n in est.notes:
        st.caption(n)
    cc = st.columns(2)
    with cc[0]:
        samp = e.df.sample(min(1500, len(e.df)), random_state=1)
        fig = px.scatter(samp, x=T, y=Y, opacity=0.35, trendline="ols", height=330, trendline_color_override="#c0392b")
        fig.update_layout(margin=dict(l=0, r=0, t=25, b=0), title="Observed association (red = naive fit, NOT a causal effect)")
        st.plotly_chart(fig, width="stretch")
    with cc[1]:
        paths = ex.causal_paths(e.discovery.graph, e.discovery.edges, T, Y)
        st.markdown("**Causal pathways T → Y** (product of standardised edge strengths)")
        if paths:
            show_df(pd.DataFrame([dict(path=p["path"], strength=round(p["strength"], 3)) for p in paths]))
        else:
            st.write("No directed pathway: the association is explained by common causes / downstream relations.")
        if st.button("Run refutation tests"):
            SS.refute = (T, Y, e.analyzer.refute(T, Y))
        if st.button("Cross-check with DoWhy"):
            SS.dowhy = (T, Y, e.analyzer.dowhy_crosscheck(T, Y))
    r = SS.get("refute")
    if r and r[0] == T and r[1] == Y:
        _refute_table(r[2])
    dw = SS.get("dowhy")
    if dw and dw[0] == T and dw[1] == Y:
        if dw[2]["ok"]:
            st.success(f"DoWhy ({dw[2]['estimand']}, backdoor.linear_regression): per-unit effect {dw[2]['estimate_per_unit']:+.4f} "
                       f"(adjusting for {dw[2]['backdoor_vars']}). Own estimate per unit: {est.effect_per_unit:+.4f}.")
        else:
            st.warning(f"DoWhy cross-check unavailable: {dw[2]['error']}")
    st.markdown("""
**How to read this.** *Correlation* is symmetric and includes confounded and downstream relationships. The *causal estimate* conditions on the graph:
it adjusts for the treatment's parents (blocking backdoor paths) and, for the failure outcome, propagates the intervention through every mediator
(g-formula over the structural model). **Assumptions:** no unmeasured confounding, correct graph, stable mechanisms. **Never** read a correlation — or a graph edge — as proof of causation.""")
    if SS.get("synthetic") and config.GROUND_TRUTH_FILE.exists():
        with st.expander("Synthetic ground-truth check of the effect estimates"):
            badge("simulated", "SYNTHETIC GROUND TRUTH")
            truth = json.loads(config.GROUND_TRUTH_FILE.read_text())
            v = e.validate_against_truth(truth)["effects"]
            show_df(v.round(3))
            st.caption(f"Mean absolute error of relative risk change: {v.abs_error.mean():.3f}")


def _refute_table(ref: dict):
    st.markdown("**Refutation & sensitivity tests**")
    rows = [
        ("Placebo treatment (circular shift)", f"placebo mean {ref['placebo']['mean']:+.4f}; share of placebo effects as large as the real one = {ref['placebo']['p_value']:.2f}", ref["placebo"]["passed"]),
        ("Random common cause", f"effect {ref['random_common_cause']['effect']:+.4f}, change {ref['random_common_cause']['rel_change']:.1%}", ref["random_common_cause"]["passed"]),
        ("Subset stability (80% windows)", f"range / effect = {ref['subset']['rel_range']:.2f}", ref["subset"]["passed"]),
    ]
    show_df(pd.DataFrame([dict(test=a, result=b, passed="✅" if c else "❌") for a, b, c in rows]))
    st.caption(f"Robustness value: an unmeasured confounder would need to explain ≈{ref['robustness_value']:.0%} of the residual variance of both "
               f"treatment and outcome to nullify the estimate (linear approximation).")


# ============================================================================ E. WHAT-IF
def page_whatif():
    e = need_engine()
    st.subheader("What-if simulator")
    st.caption("Graph surgery do(X = x): the intervened variable ignores its own causes; every descendant is recomputed through the "
               "structural model using each hour's own noise (abduction → action → prediction).")
    c1, c2 = st.columns([1, 2])
    with c1:
        wkey = st.selectbox("Operating state to apply the intervention to", list(WINDOWS), format_func=WINDOWS.get, index=1)
        state = e.window(wkey)
        st.caption(f"{len(state)} hours selected")
        choices = [v for v in e.df.columns if v != e.target]
        sel = st.multiselect("Variables to intervene on", choices, default=["cooling_level"] if "cooling_level" in choices else choices[:1])
        ivs = []
        for v in sel:
            sd = float(e.df[v].std(ddof=0))
            lo, hi = float(e.df[v].min()), float(e.df[v].max())
            mode = st.radio(f"{lab(v)}: intervention type", ["shift", "set", "scale"], horizontal=True, key=f"m_{v}",
                            help="shift: add a delta to each hour · set: force a constant · scale: multiply")
            if mode == "shift":
                val = st.slider(f"Δ {lab(v)} ({config.VARIABLE_META.get(v, {}).get('unit', '')})", -2 * sd, 2 * sd,
                                float(0.15 if v == "cooling_level" else -sd), sd / 50, key=f"v_{v}", format="%.3f")
            elif mode == "set":
                val = st.slider(f"Set {lab(v)} to", lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo), float(e.df[v].median()),
                                (hi - lo) / 100, key=f"v_{v}", format="%.3f")
            else:
                val = st.slider(f"Scale {lab(v)} by", 0.5, 1.5, 0.9, 0.01, key=f"v_{v}")
            ivs.append(Intervention(v, mode, float(val)))
    with c2:
        if not ivs:
            st.info("Select at least one variable to intervene on.")
            return
        sim = e.simulate(ivs, wkey)
        badge("predicted", "BASELINE RISK = MODEL-PREDICTED")
        badge("simulated", "SCENARIO = SIMULATED")
        k = st.columns(3)
        k[0].metric("Baseline failure probability", pct(sim.risk_baseline, 2))
        k[1].metric("Scenario failure probability", pct(sim.risk_scenario, 2), f"{sim.abs_change * 100:+.2f} pts", delta_color="inverse")
        k[2].metric("Relative change", f"{sim.rel_change:+.1%}",
                    f"90% CI {sim.ci['rel'][0]:+.0%} to {sim.ci['rel'][1]:+.0%}" if sim.ci else None, delta_color="off")
        for w in sim.extrapolation:
            st.warning(w)
        t = sim.summary[sim.summary.variable != "failure_prob"].copy()
        t["name"] = t.variable.map(lab)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=t.name, y=t.baseline_mean, name="Baseline (observed)", marker_color="#1f77b4"))
        fig.add_trace(go.Bar(x=t.name, y=t.scenario_mean, name="Scenario (simulated)", marker_color="#ff7f0e"))
        fig.update_layout(barmode="group", height=330, margin=dict(l=0, r=0, t=10, b=0), yaxis_type="log" if (t.baseline_mean.abs().max() / max(t.baseline_mean.abs().min(), 1e-9) > 200) else "linear",
                          yaxis_title="mean value (log scale if ranges differ)", legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, width="stretch")
    a, b = st.columns(2)
    with a:
        st.markdown("**Predicted downstream effects**")
        tt = sim.summary.copy()
        tt["variable"] = tt.variable.map(lambda v: "failure probability" if v == "failure_prob" else lab(v))
        tt["kind"] = np.where(tt.role == "intervened", "simulated (set by you)", np.where(tt.role == "downstream", "simulated (propagated)", "unchanged"))
        show_df(tt[["variable", "baseline_mean", "scenario_mean", "change", "change_pct", "kind"]].round(4))
    with b:
        n = min(240, len(sim.baseline))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sim.baseline.index[-n:], y=sim.baseline.failure_prob.iloc[-n:], name="Baseline", line=dict(color="#9467bd")))
        fig.add_trace(go.Scatter(x=sim.scenario.index[-n:], y=sim.scenario.failure_prob.iloc[-n:], name="Scenario", line=dict(color="#ff7f0e")))
        fig.update_layout(height=290, margin=dict(l=0, r=0, t=25, b=0), title="Failure probability over the selected window",
                          yaxis=dict(tickformat=".0%"), legend=dict(orientation="h", y=1.15))
        st.plotly_chart(fig, width="stretch")
        if sim.ci:
            fh = px.histogram(x=sim.ci["rel_samples"] * 100, nbins=15, height=220, labels={"x": "relative change in failure prob. (%)"},
                              title="Uncertainty: bootstrap-ensemble distribution of the effect")
            fh.update_layout(margin=dict(l=0, r=0, t=35, b=0), showlegend=False)
            st.plotly_chart(fh, width="stretch")
    st.caption("Scenario values are hypothetical simulations conditional on the graph; baseline continuous variables are observed values, "
               "baseline failure probability is the model's prediction (observed failures are binary events).")


# ============================================================================ F. RECOMMENDATION
def page_reco():
    e = need_engine()
    st.subheader("Intervention recommendation engine")
    c1, c2, c3, c4 = st.columns(4)
    wkey = c1.selectbox("Operating state", list(WINDOWS), format_func=WINDOWS.get, index=0)
    target = c2.slider("Target risk reduction (relative)", 0.05, 0.80, config.TARGET_RELATIVE_REDUCTION, 0.05)
    minp = c3.slider("Required bootstrap agreement", 0.5, 1.0, config.MIN_PROB_EFFECTIVE, 0.05)
    pairs = c4.checkbox("Also search 2-lever combinations", value=True)
    with st.expander("Intervention catalogue & cost model (editable relative cost units)"):
        cat = pd.DataFrame([dict(id=c["id"], action=c["label"], variable=c["variable"], unit=c["unit"], unit_cost=c["unit_cost"],
                                 fixed_cost=c["fixed_cost"]) for c in config.INTERVENTION_CANDIDATES])
        ed = st.data_editor(cat, hide_index=True, width="stretch", disabled=["id", "action", "variable", "unit"], key="cost_editor")
    cands = copy.deepcopy(config.INTERVENTION_CANDIDATES)
    for c in cands:
        row = ed[ed.id == c["id"]].iloc[0]
        c["unit_cost"], c["fixed_cost"] = float(row.unit_cost), float(row.fixed_cost)
    if st.button("🎯 Run recommendation engine", type="primary") or "rec" in SS and SS.rec[0] == (wkey, target, minp, pairs, repr(cands), len(e.df)):
        key = (wkey, target, minp, pairs, repr(cands), len(e.df))
        if "rec" not in SS or SS.rec[0] != key:
            with st.spinner("Simulating every candidate intervention with bootstrap uncertainty…"):
                SS.rec = (key, e.recommend(wkey, target, minp, pairs, cands))
        res = SS.rec[1]
        best = res.best
        if best is None:
            st.error("No candidate interventions available.")
            return
        sim = e.simulate(best._ivs, wkey)
        paths = ex.causal_paths(e.discovery.graph, e.discovery.edges, best.variable.split(" & ")[0], e.target)
        st.markdown(f"<div class='ct-reco'><b>✅ Recommended: {best.action}</b><br>Expected failure probability "
                    f"{best.risk_baseline:.1%} → {best.risk_after:.1%} ({best.rel_reduction:.0%} relative reduction, 90% CI "
                    f"{best.rel_ci_low:.0%}–{best.rel_ci_high:.0%}) · cost {best.cost:.1f} CU · bootstrap agreement {best.prob_effective:.0%}</div>",
                    unsafe_allow_html=True)
        if res.note:
            st.warning(res.note)
        badge("simulated", "EXPECTED REDUCTION IS SIMULATED")
        st.markdown(ex.recommendation_narrative(best, paths, res.baseline_risk, target))
        if best.extrapolation:
            st.warning(best.extrapolation)
        t = res.table
        L, Rr = st.columns([3, 2])
        with L:
            st.markdown("##### Ranked interventions (effective first, cheapest first)")
            d = display_columns(t).copy()
            d["effective"] = d.effective.map({True: "✅", False: "—"})
            d["within_support"] = d.within_support.map({True: "yes", False: "extrapolates"})
            d = d.rename(columns={"abs_reduction": "abs. reduction", "rel_reduction": "rel. reduction", "rel_ci_low": "CI low",
                                  "rel_ci_high": "CI high", "prob_effective": "P(effective)", "efficiency": "avoided failures/1000h per CU"})
            show_df(d.round(3), height=420)
        with Rr:
            st.markdown("##### Cost vs risk reduction")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=t.cost, y=t.rel_reduction, mode="markers", name="candidates",
                                     marker=dict(color=np.where(t.effective, "#2ca02c", "#aaaaaa"), size=np.where(t.kind == "combo", 7, 11),
                                                 symbol=np.where(t.kind == "combo", "diamond", "circle")),
                                     error_y=dict(type="data", symmetric=False, array=t.rel_ci_high - t.rel_reduction, arrayminus=t.rel_reduction - t.rel_ci_low,
                                                  thickness=0.6, color="#999"), text=t.action, hovertemplate="%{text}<br>cost %{x:.1f}<br>reduction %{y:.0%}<extra></extra>"))
            p = res.pareto
            fig.add_trace(go.Scatter(x=p.cost, y=p.rel_reduction, mode="lines", line=dict(color="#0b6e99", dash="dot"), name="Pareto frontier"))
            fig.add_hline(y=target, line_dash="dash", line_color="#c0392b", annotation_text="target")
            fig.add_trace(go.Scatter(x=[best.cost], y=[best.rel_reduction], mode="markers", marker=dict(size=18, symbol="star", color="#f5a623"), name="recommended"))
            fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="cost (CU)", yaxis=dict(title="relative reduction", tickformat=".0%"),
                              legend=dict(orientation="h", y=1.1))
            st.plotly_chart(fig, width="stretch")
        st.markdown("##### Smallest effective intervention per lever")
        if len(res.smallest_per_variable):
            s = res.smallest_per_variable[["variable", "action", "cost", "rel_reduction", "prob_effective"]].copy()
            s["variable"] = s.variable.map(lab)
            show_df(s.round(3))
        else:
            st.write("No single lever reaches the target on its own.")
        grade, why = ex.evidence_grade(best.prob_effective, (best.rel_ci_low, best.rel_ci_high), _edge_stabs(e, best), None, bool(best.within_support))
        st.markdown(f"**Evidence grade: {grade}**")
        for w in why:
            st.markdown(f"- {w}")
        if paths:
            st.markdown("**Why it works (causal pathways to failure):**")
            for p_ in paths[:3]:
                st.markdown(f"- {p_['path']} (path strength {p_['strength']:+.3f})")
        st.caption("Costs are user-editable relative units. 'Effective' = reaches the target reduction with the required bootstrap agreement. "
                   "Efficiency = absolute reduction in failure probability ×1000 per cost unit.")
    else:
        st.info("Set the target and press **Run recommendation engine**.")


def _edge_stabs(e, best):
    vars_ = [v.strip() for v in best.variable.split("&")]
    out = []
    for v in vars_:
        for p in ex.causal_paths(e.discovery.graph, e.discovery.edges, v, e.target, top=1):
            for a, b in zip(p["nodes"][:-1], p["nodes"][1:]):
                r = e.discovery.edges[(e.discovery.edges.source == a) & (e.discovery.edges.target == b)]
                if len(r) and not np.isnan(r.adjacency_stability.iloc[0]):
                    out.append(float(r.adjacency_stability.iloc[0]))
    return out


# ============================================================================ G. CONFIDENCE & EXPLANATION
def page_conf():
    e = need_engine()
    st.subheader("Confidence & explanation")
    st.markdown(ex.legend_html(), unsafe_allow_html=True)
    tabs = st.tabs(["Confidence & uncertainty", "Evidence for the recommendation", "Variables influencing the result",
                    "Assumptions & checks", "Limitations", "Provenance of numbers"])
    with tabs[0]:
        c1, c2 = st.columns(2)
        with c1:
            badge("predicted", "FAILURE-RISK MODEL QUALITY")
            m = e.predictor.metrics
            show_df(pd.DataFrame([dict(metric="ROC AUC (held-out blocks)", value=f"{m['roc_auc']:.3f}"),
                                  dict(metric="PR AUC (base rate %.3f)" % m["base_rate"], value=f"{m['pr_auc']:.3f}"),
                                  dict(metric="Brier score", value=f"{m['brier']:.4f}"),
                                  dict(metric="Lift in top-10% risk hours", value=f"{m['lift_top10']:.2f}"),
                                  dict(metric="Logistic-regression baseline AUC", value=f"{m['logistic_auc']:.3f}"),
                                  dict(metric="Algorithm / validation", value=f"{m['algo']} / {m['validation']}")]))
        with c2:
            badge("causal", "EDGE STABILITY (block bootstrap)")
            ed = e.discovery.edges.copy()
            ed["edge"] = ed.source.map(lab) + " → " + ed.target.map(lab)
            fig = px.bar(ed.sort_values("adjacency_stability"), x="adjacency_stability", y="edge", orientation="h", height=420,
                         color="orientation", labels={"adjacency_stability": "share of resamples containing the edge"})
            fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), xaxis=dict(range=[0, 1.02], tickformat=".0%"), legend=dict(orientation="h", y=1.08))
            st.plotly_chart(fig, width="stretch")
        st.markdown("##### Causal effect estimates with 95% intervals")
        badge("causal")
        t = e.effects.sort_values("scm_effect")
        fig = go.Figure(go.Scatter(x=t.scm_effect * 100, y=t.variable.map(lab), mode="markers",
                                   error_x=dict(type="data", symmetric=False, array=(t.scm_ci_high - t.scm_effect) * 100,
                                                arrayminus=(t.scm_effect - t.scm_ci_low) * 100), marker=dict(size=9, color="#2ca02c")))
        fig.add_vline(x=0, line_dash="dash")
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="change in failure probability (pts) for +1 SD intervention")
        st.plotly_chart(fig, width="stretch")
        st.caption("Interval = percentile range across block-bootstrap refits of the structural model (graph held fixed). Graph uncertainty is shown by edge stability.")
    rec = SS.get("rec")
    with tabs[1]:
        if rec is None:
            st.info("Run the **F. Recommendation Engine** first to see evidence for a specific recommendation.")
        else:
            res = rec[1]
            best = res.best
            sim = e.simulate(best._ivs, rec[0][0])
            st.markdown(f"**Recommendation under review:** {best.action}")
            c1, c2 = st.columns(2)
            with c1:
                fig = px.histogram(x=sim.ci["rel_samples"] * 100, nbins=18, height=300,
                                   labels={"x": "relative change in failure probability (%)"}, title="Uncertainty of the simulated effect (bootstrap ensemble)")
                fig.add_vline(x=sim.rel_change * 100, line_color="#c0392b")
                st.plotly_chart(fig, width="stretch")
            with c2:
                v0 = best.variable.split(" & ")[0].strip()
                if st.button("Run refutation tests for this lever"):
                    SS.refute = (v0, e.target, e.analyzer.refute(v0, e.target))
                r = SS.get("refute")
                if r and r[0] == v0:
                    _refute_table(r[2])
                else:
                    st.caption("Refutation tests (placebo, random common cause, subset) are run on demand.")
            r = SS.get("refute")
            grade, why = ex.evidence_grade(best.prob_effective, (best.rel_ci_low, best.rel_ci_high), _edge_stabs(e, best),
                                           r[2] if r and r[0] == best.variable.split(" & ")[0].strip() else None, bool(best.within_support))
            (st.success if grade == "High" else st.warning)(f"Overall evidence grade: **{grade}**")
            for w in why:
                st.markdown(f"- {w}")
            st.markdown("**Causal pathways behind the recommendation**")
            for v in [x.strip() for x in best.variable.split("&")]:
                for p_ in ex.causal_paths(e.discovery.graph, e.discovery.edges, v, e.target):
                    st.markdown(f"- {p_['path']} (strength {p_['strength']:+.3f})")
            st.markdown("**Observed vs simulated for this scenario**")
            show_df(sim.summary.assign(kind=np.where(sim.summary.role == "unaffected", "observed (unchanged)", "simulated")).round(4))
    with tabs[2]:
        c1, c2 = st.columns(2)
        with c1:
            badge("predicted", "ASSOCIATIONAL - NOT CAUSAL")
            snap = e.status(SS.get("snap_pos"))
            row = e.df.iloc[[snap["pos"]]]
            contrib = e.predictor.contributions(row)
            st.markdown(f"**Why the model predicts {snap['risk_now']:.1%} at {snap['as_of']:%d %b %H:%M}** (SHAP-style log-odds contributions)")
            if len(contrib):
                contrib["variable"] = contrib.variable.map(lab)
                fig = px.bar(contrib.head(10).iloc[::-1], x="contribution", y="variable", orientation="h", height=340, color="contribution",
                             color_continuous_scale="RdBu_r", color_continuous_midpoint=0)
                fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), coloraxis_showscale=False)
                st.plotly_chart(fig, width="stretch")
            imp = e.predictor.importance.copy()
            imp["variable"] = imp.variable.map(lab)
            st.caption("Global feature importance (gain): " + ", ".join(f"{r.variable} {r.importance:.0%}" for r in imp.head(5).itertuples()))
        with c2:
            badge("causal", "CAUSAL INFLUENCE ON FAILURE")
            t = e.effects.copy()
            t["variable"] = t.variable.map(lab)
            t = t.reindex(t.scm_effect.abs().sort_values().index)
            fig = px.bar(t, x="scm_effect", y="variable", orientation="h", height=340, color="has_causal_path",
                         color_discrete_map={True: "#2ca02c", False: "#bbbbbb"},
                         labels={"scm_effect": "causal effect of +1 SD on failure prob.", "has_causal_path": "causal path"})
            fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.1))
            st.plotly_chart(fig, width="stretch")
            st.caption("The two charts can disagree: model attribution follows predictive signal (including downstream markers), causal influence follows the graph.")
    with tabs[3]:
        chk = ex.assumption_checks(e.df, e.discovery.graph, e.target, e.scm, e.discovery)
        chk["status"] = chk.status.map({"pass": "✅ pass", "warn": "🟠 caution", "fail": "🔴 fail"})
        st.markdown("##### Automatic diagnostics")
        show_df(chk)
        st.markdown("##### Causal assumptions used")
        for a, b in ex.ASSUMPTIONS:
            st.markdown(f"- **{a}** — {b}")
    with tabs[4]:
        for x in ex.LIMITATIONS:
            st.markdown(f"- {x}")
        if SS.get("synthetic"):
            st.info("The demo dataset is **synthetic** (documented structural model in `data/generate_data.py`); "
                    "every number in this app that comes from it is a demonstration, not a statement about a real plant.")
    with tabs[5]:
        show_df(pd.DataFrame([
            dict(kind="OBSERVED", examples="sensor values, observed failures, correlations, dataset statistics"),
            dict(kind="MODEL-PREDICTED", examples="XGBoost failure probability, baseline risk in the simulator"),
            dict(kind="CAUSAL ESTIMATE", examples="backdoor / g-formula effects, graph edges, refutation results"),
            dict(kind="SIMULATED", examples="scenario values after do(), recommended-intervention risk reductions")]))
        if SS.get("synthetic") and config.GROUND_TRUTH_FILE.exists():
            truth = json.loads(config.GROUND_TRUTH_FILE.read_text())
            st.markdown("##### Validation against synthetic ground truth")
            v = e.validate_against_truth(truth)["effects"]
            show_df(v.round(3))


# ============================================================================ router
{PAGES[0]: page_home, PAGES[1]: page_data, PAGES[2]: page_discovery, PAGES[3]: page_corr, PAGES[4]: page_whatif,
 PAGES[5]: page_reco, PAGES[6]: page_conf}[page]()
