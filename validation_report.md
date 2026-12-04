# CausalTwin validation report (synthetic ground truth)

Rows: 6000 · failure rate 5.22% · total runtime 15.4 s

## Failure-risk model (blocked 5-fold CV)

ROC AUC 0.881 · PR AUC 0.428 · lift@10% 5.9x

## Causal discovery vs the documented SCM

Skeleton precision 100%, recall 95%; directed precision 100%, recall 95%. Missed: [('vibration', 'failure')]; spurious: []

## Intervention effect: estimated vs true (relative change in failure probability, high-risk hours)

| scenario                           |   estimated_rel |   ci_low |   ci_high |   true_rel |   abs_error |
|:-----------------------------------|----------------:|---------:|----------:|-----------:|------------:|
| boost_cooling_+0.2                 |          -0.337 |   -0.377 |    -0.309 |     -0.314 |       0.023 |
| reduce_load_-15                    |          -0.758 |   -0.776 |    -0.744 |     -0.752 |       0.006 |
| dehumidify_-10                     |          -0.371 |   -0.403 |    -0.356 |     -0.342 |       0.029 |
| stabilise_voltage_230              |          -0.495 |   -0.54  |    -0.392 |     -0.498 |       0.003 |
| maintenance_now                    |          -0.194 |   -0.248 |    -0.142 |     -0.163 |       0.032 |
| set_energy_to_low (spurious lever) |           0     |   -0     |     0     |      0     |       0     |


Mean absolute error: 0.015

## Correlated-only variables (no causal path): ['energy_consumption']

## Recommendation: Throttle operating load (-5 % pts) (cost 6.0 CU, 34% reduction)

## Final validation checklist

- [x] Users can upload their own datasets (CSV/Excel, validated)
- [x] Processes time-series and event data
- [x] Causal discovery produces a meaningful directed graph
- [x] Distinguishes correlation from causality
- [x] Users can simulate interventions
- [x] Downstream effects are estimated
- [x] Recommendation engine ranks interventions
- [x] Confidence layer explains uncertainty
- [x] Works end to end