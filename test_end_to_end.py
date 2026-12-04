"""End-to-end tests. Run:  pytest -q   (about 1 minute)"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from engine import CausalTwinEngine, TwinParams
from models.causal_discovery import compare_to_truth
from models.intervention_simulator import Intervention
from utils.data_loader import read_table, validate_dataframe
from utils.preprocessing import clean_dataframe, events_to_features, merge_sources

TRUTH = json.loads(config.GROUND_TRUTH_FILE.read_text())


@pytest.fixture(scope="module")
def eng():
    raw = read_table(str(config.SAMPLE_DATASET))
    df, _ = clean_dataframe(raw, "timestamp", "failure")
    return CausalTwinEngine(df, "failure", TwinParams(n_bootstrap=15, ensemble_size=15, effect_boot=15), synthetic=True).fit()


# ---------------------------------------------------------------- 1. ingestion
def test_validation_detects_problems():
    rep = validate_dataframe(read_table(str(config.SAMPLE_MESSY)), None, "failure")
    codes = {i["code"] for i in rep.issues}
    assert {"MISSING", "DUP_ROWS", "WRONG_TYPE", "OUTLIER"} <= codes


def test_cleaning_fixes_problems():
    raw = read_table(str(config.SAMPLE_MESSY))
    df, log = clean_dataframe(raw, "timestamp", "failure", outlier_action="clip")
    assert df.isna().sum().sum() == 0 and not df.index.duplicated().any() and df.index.is_monotonic_increasing
    assert all(pd.api.types.is_numeric_dtype(t) for t in df.dtypes) and any("duplicated" in x for x in log)


def test_excel_roundtrip(tmp_path):
    raw = read_table(str(config.SAMPLE_DATASET)).head(500)
    p = tmp_path / "x.xlsx"
    raw.to_excel(p, index=False)
    back = read_table(str(p))
    assert back.shape == raw.shape


def test_events_and_multisource_merge():
    ev = read_table(str(config.SAMPLE_EVENTS))
    raw = read_table(str(config.SAMPLE_DATASET))
    df, _ = clean_dataframe(raw, "timestamp", "failure")
    f = events_to_features(ev, df.index)
    assert f["evt_failure"].sum() == df["failure"].sum()
    slow = df[["temperature"]].resample("6h").mean()
    merged = merge_sources({"fast": df[["voltage", "current"]], "slow": slow}, "h")
    assert len(merged) >= len(df) - 1


def test_bad_input_rejected():
    with pytest.raises(ValueError):
        read_table(io.StringIO("a,b"), "file.pdf")
    rep = validate_dataframe(pd.DataFrame({"a": [1, 2, 3]}), None, None)
    assert not rep.ok


# ---------------------------------------------------------------- 2. discovery
def test_graph_is_meaningful(eng):
    cmp = compare_to_truth(eng.discovery.edges, TRUTH["edges"])
    assert cmp["skeleton_precision"] >= 0.9 and cmp["skeleton_recall"] >= 0.8 and cmp["directed_precision"] >= 0.9
    assert ("energy_consumption", "failure") not in set(zip(eng.discovery.edges.source, eng.discovery.edges.target))


def test_graph_updates_with_new_data(eng):
    from data.generate_data import SCMParams, generate
    new, *_ = generate(30, 5, SCMParams(fail_intercept=-5.3), start=str(eng.df.index[-1] + pd.Timedelta(hours=1)))
    e2 = CausalTwinEngine(eng.df.copy(), "failure", eng.params, synthetic=True).fit()
    diff = e2.update(new)
    assert set(diff) == {"added", "removed", "reversed", "changed"} and len(e2.df) == len(eng.df) + len(new)


# ---------------------------------------------------------------- 3. correlation vs causation
def test_spurious_correlate_identified(eng):
    row = eng.effects.set_index("variable").loc["energy_consumption"]
    assert abs(row.correlation) > 0.15 and not row.has_causal_path and row.scm_effect == 0


def test_causal_levers_have_nonzero_effect(eng):
    t = eng.effects.set_index("variable")
    assert t.loc["operating_load", "scm_effect"] > 0 and t.loc["voltage", "scm_effect"] < 0
    assert t.loc["cooling_level", "scm_effect"] < 0


# ---------------------------------------------------------------- 4. simulator
def test_simulator_matches_ground_truth(eng):
    v = eng.validate_against_truth(TRUTH)["effects"]
    assert v.abs_error.mean() < 0.08 and v.abs_error.max() < 0.15


def test_simulator_baseline_reproduces_observed(eng):
    s = eng.window("latest_7d")
    base = eng.scm.simulate(s, [])
    for c in ["temperature", "vibration", "equipment_health", "energy_consumption"]:
        assert np.allclose(base[c], s[c], atol=1e-6) or np.allclose(base[c].clip(0, 100), s[c], atol=1e-6)


def test_intervention_direction_and_downstream(eng):
    sim = eng.simulate([Intervention("cooling_level", "shift", 0.2)], "high_risk")
    assert sim.risk_scenario < sim.risk_baseline
    t = sim.summary.set_index("variable")
    assert t.loc["temperature", "change"] < 0 and t.loc["operating_load", "change"] == 0 and t.loc["temperature", "role"] == "downstream"
    assert abs(eng.simulate([Intervention("energy_consumption", "shift", -0.5)], "all").abs_change) < 1e-9


def test_cannot_intervene_on_outcome(eng):
    with pytest.raises(ValueError):
        eng.simulate([Intervention("failure", "set", 0)])


# ---------------------------------------------------------------- 5. recommendation
def test_recommendation_ranks_and_picks_cheapest_effective(eng):
    res = eng.recommend("high_risk", 0.25, 0.8, include_pairs=False)
    t = res.table
    assert res.best is not None and res.best.effective
    assert res.best.cost <= t[t.effective].cost.min() + 1e-9
    assert list(t["rank"]) == sorted(t["rank"]) and t.effective.iloc[0]
    assert (t[t.variable == "operating_load"].sort_values("level").abs_reduction.diff().dropna() >= -1e-9).all()


# ---------------------------------------------------------------- 6. confidence layer
def test_confidence_outputs(eng):
    assert eng.predictor.metrics["roc_auc"] > 0.7
    assert eng.effects[["scm_ci_low", "scm_ci_high"]].notna().all().all()
    ref = eng.analyzer.refute("operating_load", "failure", n_placebo=15, n_subsets=4)
    assert ref["placebo"]["passed"] and ref["n_passed"] >= 2
    from utils.explanations import assumption_checks, evidence_grade
    chk = assumption_checks(eng.df, eng.discovery.graph, "failure", eng.scm, eng.discovery)
    assert len(chk) >= 6
    assert evidence_grade(0.95, (0.2, 0.4), [1.0], ref, True)[0] in {"High", "Moderate", "Low"}
