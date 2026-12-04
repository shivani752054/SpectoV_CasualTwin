"""Synthetic industrial / energy dataset with an explicitly documented structural causal model (SCM).

Domain: an electrically-driven industrial asset (e.g. motor-pump skid / transformer cabinet), hourly data.

DOCUMENTED CAUSAL STRUCTURE (ground truth, used only for data generation + validation):

    humidity ------------------------------+------------------+
    operating_load --> cooling_level --+    |                  |
          |   |                        v    v                  v
          |   +--> voltage --> current --> temperature --> vibration --> equipment_health --> failure
          |            |           |                ^   ^                    ^   ^   ^
          |            +-----------+--> energy      |   |                    |   |   |
          +--------------------------------------------+ (load -> vibration)  |   |   |
    maintenance_age --------------------------------------------------------+   |   |
    humidity ---------------------------------------------------------------+   |   |
    temperature / vibration / voltage-deviation -------------------------------> failure (direct)

Structural equations (all noise terms independent, Gaussian unless stated):
    humidity         = slow seasonal cycle + AR(1) noise                                 (exogenous)
    operating_load   = daily/weekly duty cycle + AR(1) noise                                 (exogenous)
    maintenance_age  = days since last scheduled maintenance                                 (exogenous)
    cooling_level    = 0.45 + 0.004*(load-60) + e                      (controller follows load)
    voltage          = 230 - 0.12*(load-60) + e + rare grid sag        (load causes voltage sag)
    current          = 0.11*load + 0.06*(230-voltage) + e
    energy           = 0.9*voltage*current/1000 + e(sd 0.10)                  (a *consequence*, never a cause)
    temperature      = 28 + 4.5*current - 16*cooling + 0.30*(humidity-50) + e
    vibration        = 0.3 + 0.015*load + 0.035*(temperature-50) + e
    equipment_health = 97 - 0.45*(temp-50) - 5*(vib-1) - 0.10*(hum-50) - 0.10*maint_age + e(sd 3.5)   (clipped 0..100)
    P(failure)       = sigmoid(b0 + 0.10*(100-health) + 0.10*(temp-55) + 0.25*|voltage-230| + 0.8*(vib-1.2))

Key teaching point: ``energy_consumption`` is strongly correlated with failure (common cause: load/current)
but has NO causal effect on failure, while ``cooling_level`` is only weakly correlated with failure
(it is positively correlated with load) yet is a powerful causal lever.

Run:  python data/generate_data.py
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TRUE_EDGES = [
    ("operating_load", "cooling_level"), ("operating_load", "voltage"), ("operating_load", "current"),
    ("operating_load", "vibration"), ("voltage", "current"), ("voltage", "energy_consumption"),
    ("current", "energy_consumption"), ("current", "temperature"), ("cooling_level", "temperature"),
    ("humidity", "temperature"), ("temperature", "vibration"), ("temperature", "equipment_health"),
    ("vibration", "equipment_health"), ("humidity", "equipment_health"), ("maintenance_age", "equipment_health"),
    ("equipment_health", "failure"), ("temperature", "failure"), ("voltage", "failure"), ("vibration", "failure"),
]


@dataclass
class SCMParams:
    cool_base: float = 0.45
    cool_load_gain: float = 0.004
    cool_noise: float = 0.06
    volt_nom: float = 230.0
    volt_load_gain: float = -0.12
    volt_noise: float = 1.8
    sag_prob: float = 0.012
    sag_depth: float = -7.0
    cur_load_gain: float = 0.11
    cur_volt_gain: float = 0.06
    cur_noise: float = 0.25
    en_pf: float = 0.9
    en_noise: float = 0.10
    temp_base: float = 28.0
    temp_cur_gain: float = 4.5
    temp_cool_gain: float = -16.0
    temp_hum_gain: float = 0.30
    temp_noise: float = 1.2
    vib_base: float = 0.3
    vib_load_gain: float = 0.015
    vib_temp_gain: float = 0.035
    vib_noise: float = 0.12
    health_base: float = 97.0
    health_temp_gain: float = -0.45
    health_vib_gain: float = -5.0
    health_hum_gain: float = -0.10
    health_age_gain: float = -0.10
    health_noise: float = 3.5
    fail_intercept: float = -5.3
    fail_health: float = 0.10
    fail_temp: float = 0.10
    fail_volt_dev: float = 0.25
    fail_vib: float = 0.8


def _ar1(rng, n, phi, sigma):
    return lfilter([1.0], [1.0, -phi], rng.normal(0, sigma, n))


def draw_noise(n: int, seed: int = 42, p: SCMParams | None = None, start="2025-01-01") -> dict:
    """Exogenous roots + independent noise terms. Fixing these makes counterfactual ground truth possible."""
    p = p or SCMParams()
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    hour, day = t % 24, t // 24
    dow = day % 7
    humidity = np.clip(55 + 14 * np.sin(2 * np.pi * day / 120) + _ar1(rng, n, 0.97, 1.6), 15, 98)
    load = np.clip(62 + 18 * np.sin(2 * np.pi * (hour - 9) / 24) - 9 * (dow >= 5) + _ar1(rng, n, 0.9, 3.0), 10, 100)
    age = np.zeros(n)
    next_m, last_m, maint_idx = int(rng.integers(40, 70)) * 24, 0, []
    for i in range(n):
        if i == next_m:
            last_m = i
            maint_idx.append(i)
            next_m = i + int(rng.integers(40, 70)) * 24
        age[i] = (i - last_m) / 24.0
    return dict(
        index=pd.date_range(start, periods=n, freq="h", name="timestamp"),
        humidity=humidity, operating_load=load, maintenance_age=age, maint_idx=np.array(maint_idx),
        e_cool=rng.normal(0, p.cool_noise, n), e_volt=rng.normal(0, p.volt_noise, n),
        sag=(rng.random(n) < p.sag_prob) * p.sag_depth, e_cur=rng.normal(0, p.cur_noise, n),
        e_en=rng.normal(0, p.en_noise, n), e_temp=rng.normal(0, p.temp_noise, n),
        e_vib=rng.normal(0, p.vib_noise, n), e_health=rng.normal(0, p.health_noise, n),
        u_fail=rng.random(n),
    )


def evaluate_scm(noise: dict, p: SCMParams | None = None, do: dict | None = None) -> pd.DataFrame:
    """Evaluate the SCM. ``do`` maps variable -> ('set', v) | ('shift', d). Returns frame incl. true failure_prob."""
    p = p or SCMParams()
    do = do or {}

    def fix(name, arr):
        if name in do:
            mode, v = do[name]
            arr = np.full_like(arr, v, dtype=float) if mode == "set" else arr + v
        return arr

    hum = fix("humidity", noise["humidity"].copy())
    load = fix("operating_load", noise["operating_load"].copy())
    age = fix("maintenance_age", noise["maintenance_age"].copy())
    cool = fix("cooling_level", np.clip(p.cool_base + p.cool_load_gain * (load - 60) + noise["e_cool"], 0.05, 1.0))
    volt = fix("voltage", p.volt_nom + p.volt_load_gain * (load - 60) + noise["e_volt"] + noise["sag"])
    cur = fix("current", p.cur_load_gain * load + p.cur_volt_gain * (p.volt_nom - volt) + noise["e_cur"])
    en = fix("energy_consumption", p.en_pf * volt * cur / 1000 + noise["e_en"])
    temp = fix("temperature", p.temp_base + p.temp_cur_gain * cur + p.temp_cool_gain * cool
               + p.temp_hum_gain * (hum - 50) + noise["e_temp"])
    vib = fix("vibration", np.maximum(p.vib_base + p.vib_load_gain * load + p.vib_temp_gain * (temp - 50)
                                      + noise["e_vib"], 0.02))
    health = fix("equipment_health", np.clip(p.health_base + p.health_temp_gain * (temp - 50)
                                             + p.health_vib_gain * (vib - 1.0) + p.health_hum_gain * (hum - 50)
                                             + p.health_age_gain * age + noise["e_health"], 0, 100))
    z = (p.fail_intercept + p.fail_health * (100 - health) + p.fail_temp * (temp - 55)
         + p.fail_volt_dev * np.abs(volt - p.volt_nom) + p.fail_vib * (vib - 1.2))
    prob = 1 / (1 + np.exp(-z))
    df = pd.DataFrame(dict(
        humidity=hum, operating_load=load, maintenance_age=age, cooling_level=cool, voltage=volt, current=cur,
        energy_consumption=en, temperature=temp, vibration=vib, equipment_health=health,
        failure=(noise["u_fail"] < prob).astype(int), true_failure_prob=prob), index=noise["index"])
    return df


def generate(n_days: int = 250, seed: int = 42, params: SCMParams | None = None, start="2025-01-01"):
    """Return (dataframe, events dataframe, noise dict)."""
    params = params or SCMParams()
    noise = draw_noise(n_days * 24, seed, params, start)
    full = evaluate_scm(noise, params)
    df = full.drop(columns="true_failure_prob").round(4)
    ev = []
    for i in noise["maint_idx"]:
        ev.append((df.index[i], "maintenance", "Scheduled maintenance performed"))
    for ts in df.index[df["failure"] == 1]:
        ev.append((ts, "failure", "Equipment failure / trip"))
    for col, thr, name, cmp in [("temperature", 65.0, "overheat_alarm", ">"), ("voltage", 225.0, "voltage_sag", "<"),
                                ("vibration", 2.3, "high_vibration_alarm", ">")]:
        s = df[col] > thr if cmp == ">" else df[col] < thr
        starts = s & ~s.shift(1, fill_value=False)
        ev += [(ts, name, f"{col} {cmp} {thr}") for ts in df.index[starts]]
    events = pd.DataFrame(ev, columns=["timestamp", "event_type", "description"]).sort_values("timestamp")
    return df, events.reset_index(drop=True), noise, full


GROUND_TRUTH_SCENARIOS = {
    "boost_cooling_+0.2": {"cooling_level": ("shift", 0.2)},
    "reduce_load_-15": {"operating_load": ("shift", -15.0)},
    "dehumidify_-10": {"humidity": ("shift", -10.0)},
    "stabilise_voltage_230": {"voltage": ("set", 230.0)},
    "maintenance_now": {"maintenance_age": ("set", 0.0)},
    "set_energy_to_low (spurious lever)": {"energy_consumption": ("shift", -0.5)},
}


def ground_truth(noise: dict, params: SCMParams, top_frac: float = 0.10) -> dict:
    base = evaluate_scm(noise, params)
    thr = base["true_failure_prob"].quantile(1 - top_frac)
    mask = (base["true_failure_prob"] >= thr).values
    out = {}
    for name, do in GROUND_TRUTH_SCENARIOS.items():
        sc = evaluate_scm(noise, params, do)
        d = sc["true_failure_prob"].values - base["true_failure_prob"].values
        out[name] = dict(all_hours_abs=float(d.mean()), all_hours_rel=float(d.mean() / base["true_failure_prob"].mean()),
                         high_risk_abs=float(d[mask].mean()),
                         high_risk_rel=float(d[mask].mean() / base["true_failure_prob"].values[mask].mean()))
    return out


def make_messy(df: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """Corrupt a copy of the data to demonstrate validation: missing, duplicates, wrong types, outliers."""
    rng = np.random.default_rng(seed)
    m = df.reset_index().copy()
    m["timestamp"] = m["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    for col in ["temperature", "vibration", "voltage", "humidity"]:
        m.loc[rng.choice(len(m), size=int(0.03 * len(m)), replace=False), col] = np.nan
    m[["current", "energy_consumption"]] = m[["current", "energy_consumption"]].astype(object)
    bad = rng.choice(len(m), size=25, replace=False)
    m.loc[bad[:12], "current"] = "ERR"
    m.loc[bad[12:], "energy_consumption"] = "n/a"
    m.loc[rng.choice(len(m), 5, replace=False), "temperature"] = 999.0
    m = pd.concat([m, m.sample(40, random_state=seed)], ignore_index=True).sample(frac=1, random_state=seed)
    return m.reset_index(drop=True)


def main():
    out = Path(__file__).resolve().parent
    params = SCMParams()
    df, events, noise, full = generate(250, 42, params)
    print(f"failure rate: {df['failure'].mean():.3%}  rows: {len(df)}  failures: {int(df['failure'].sum())}")
    df.to_csv(out / "sample_dataset.csv")
    events.to_csv(out / "sample_events.csv", index=False)
    make_messy(df).to_csv(out / "sample_dataset_messy.csv", index=False)
    gt = dict(generator="data/generate_data.py", seed=42, n_rows=len(df), edges=TRUE_EDGES, params=asdict(params),
              scenarios={k: {v_: list(x) for v_, x in d.items()} for k, d in GROUND_TRUTH_SCENARIOS.items()},
              true_effects=ground_truth(noise, params))
    (out / "ground_truth.json").write_text(json.dumps(gt, indent=2))
    print("wrote sample_dataset.csv, sample_events.csv, sample_dataset_messy.csv, ground_truth.json")


if __name__ == "__main__":
    main()
