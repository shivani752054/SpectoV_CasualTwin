# CausalTwin — AI that discovers *why* a system is failing
**SpectoV National Hackathon 2026 · Track 1 (Artificial Intelligence) · Challenge SNH-AI-01**

A Causal Digital Twin: it ingests time-series + event data, **discovers** a directed causal graph, separates **correlation from intervention effects**,
lets you **simulate what-if interventions**, **recommends the smallest effective intervention** ranked by risk reduction and cost, and shows
**confidence, assumptions and evidence** for every number.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python data/generate_data.py        # optional: regenerates the synthetic dataset + ground truth
streamlit run app.py                # first launch builds the demo twin in ~20 s
pytest -q                           # 15 end-to-end tests (~1 min)
python run_validation.py            # writes outputs/validation_report.{md,json}
```

## Phase 1 — Architecture & workflow
```
CSV/Excel (+events) ─► utils/data_loader  validate: missing, duplicates, wrong types, outliers, gaps
                    ─► utils/preprocessing clean log, merge sources, events→features
                    ─► models/failure_prediction   XGBoost risk model (blocked CV)            [MODEL-PREDICTED]
                    ─► models/causal_discovery     tiered PC-stable + Meek + block bootstrap   [CAUSAL STRUCTURE]
                    ─► models/causal_inference     backdoor OLS/GLM, g-formula, refutations, DoWhy cross-check [CAUSAL ESTIMATE]
                    ─► models/intervention_simulator  SCM on the graph, do() surgery, bootstrap ensemble        [SIMULATED]
                    ─► models/recommendation_engine   enumerate singles+pairs, price, rank, smallest effective
                    ─► utils/explanations          evidence grade, pathways, assumption diagnostics
                    ─► engine.py (orchestrator)  ─►  app.py (7 Streamlit sections)
```
| Requirement | Where |
|---|---|
| 1 Data ingestion | `utils/data_loader.py`, `utils/preprocessing.py`, page B (multi-file, Excel sheets, event log, append new data) |
| 2 Causal discovery | `models/causal_discovery.py`, page C (interactive graph, upstream/downstream, **graph updates when data is appended**) |
| 3 Correlation vs intervention | `models/causal_inference.py`, page D (heat-map, naive vs adjusted vs g-formula, refutations, DoWhy) |
| 4 What-if simulator | `models/intervention_simulator.py`, page E (set/shift/scale, multi-variable, before/after, CI) |
| 5 Recommendation engine | `models/recommendation_engine.py`, page F (editable cost model, Pareto, smallest effective) |
| 6 Confidence & explanation | `utils/explanations.py`, page G (stability, CIs, refutation, assumptions, observed-vs-simulated provenance) |

Every number in the UI carries one of four badges: **OBSERVED**, **MODEL-PREDICTED**, **CAUSAL ESTIMATE**, **SIMULATED**.

## Methods (what is actually implemented)
* **Discovery:** PC-stable with Fisher-z CI tests; conditioning sets limited to variables not later (in process order) than both endpoints; collider + Meek orientation;
  leftover edges oriented by the coarse **domain prior** (editable tiers) then an ANM heuristic — each edge records its evidence. Failure-node parents re-selected with
  logistic likelihood-ratio tests (binary outcome). 25 moving-block bootstraps give edge stability.
* **Effects:** backdoor set = parents of treatment (verified by d-separation). OLS with HAC errors (continuous outcomes); logistic g-computation + block-bootstrap CI.
  For failure risk the primary estimate is the **g-formula over the whole structural model** (propagates through mediators). Refuters: circular-shift placebo, random common cause,
  subset stability, robustness value; optional DoWhy cross-check.
* **Simulator:** per-node Ridge-polynomial mechanisms on graph parents; counterfactual by abduction–action–prediction using each hour's own residual; logistic failure model on
  the failure node's graph parents; 25 block-bootstrap refits give uncertainty.
* **Recommendation:** every lever × magnitude (+ 2-lever combinations) simulated on the chosen operating state; *effective* = ≥ target relative reduction **and** ≥ 80 % of bootstrap models agree;
  recommendation = cheapest effective; ranking also shows efficiency and the Pareto frontier. Costs are editable *relative units* (assumption).

## Synthetic demonstration data (documented in `data/generate_data.py`)
Hourly, 250 days, 6 000 rows, ~5 % failure hours. Columns: timestamp, humidity, operating_load, maintenance_age, cooling_level, voltage, current, energy_consumption,
temperature, vibration, equipment_health, failure (+ `sample_events.csv` with failure / maintenance / alarm events, `sample_dataset_messy.csv` for validation demos).
```
load → cooling, voltage, current, vibration      voltage → current → temperature ← cooling, humidity
voltage, current → energy (consequence only)     temperature → vibration;  temperature, vibration, humidity, maintenance_age → health
health, temperature, |voltage−230|, vibration → P(failure) = sigmoid(...)      (explicit equations in the file header)
```
**Designed teaching points:** `energy_consumption` correlates with failure (r≈0.27) but has *no* causal effect; `cooling_level` is only weakly correlated yet a strong lever.
`ground_truth.json` stores the true graph and true intervention effects, so the app and `run_validation.py` can **verify** the results.

### Measured validation on the demo data (`outputs/validation_report.md`)
Skeleton precision 100 % / recall 95 %, directed precision 100 % / recall 95 % (one weak direct edge vibration→failure missed).
Mean absolute error of the estimated relative risk reduction vs the true SCM: **0.016** (e.g. cooling +0.2: est −33.7 % vs true −31.4 %; load −15: −75.8 % vs −75.2 %; energy lever: 0 vs 0).
Failure-risk model: ROC-AUC ≈ 0.88 on held-out time blocks.

## Demonstration workflow (5 minutes)
1. **A. Home** — risk curve, alerts; press *Peak-risk hour* to see an elevated state. Note the *correlated but not causal* box (energy).
2. **B. Data** — open *Messy demo*: validation flags missing values, duplicates, text-in-numeric, outliers → *Build twin* shows the cleaning log. Back on the demo, *Generate & append drifted batch* → graph change log.
3. **C. Discovery** — highlight `temperature` to see upstream/downstream; hover edges for stability + evidence; check the ground-truth validation panel.
4. **D. Correlation vs Causation** — energy vs cooling; pairwise analysis (cooling → failure), *Run refutation tests*, *Cross-check with DoWhy*.
5. **E. What-if** — cooling +0.15 and voltage = 230 together; read before/after + CI; try do(energy) → no change.
6. **F. Recommendation** — run: cheapest effective action, Pareto plot, smallest effective per lever; edit the cost model and re-run.
7. **G. Confidence** — evidence grade, refutations, assumptions diagnostics, observed-vs-simulated provenance, validation vs truth.

## Using your own data
Upload CSV/Excel (several files with different sampling rates are merged to a common grid). Needs a timestamp column and ≥ 20 failure rows; failure can be a 0/1 column,
derived from an event log, or from a threshold rule (the defining column is then dropped to avoid a deterministic target). Unknown columns are placed in a middle tier;
edit tiers on page C to inject domain knowledge.

## Limitations (also shown in-app)
Causal sufficiency is untestable; mechanisms are low-order polynomial; lagged effects are not modelled explicitly; weak direct edges into a rare binary outcome can be missed;
interventions are idealised; costs are user-supplied. Treat the graph as a hypothesis for expert review before acting.

## Project structure
```
app.py  engine.py  config.py  run_validation.py  requirements.txt  README.md
data/{generate_data.py, sample_dataset.csv, sample_events.csv, sample_dataset_messy.csv, ground_truth.json}
models/{failure_prediction, causal_discovery, causal_inference, intervention_simulator, recommendation_engine}.py
utils/{data_loader, preprocessing, graph_visualization, explanations}.py
tests/test_end_to_end.py   outputs/validation_report.{md,json}   .streamlit/config.toml
```
