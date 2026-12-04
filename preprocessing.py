"""Preprocessing helpers: cleaning, multi-source merging, event features, block bootstrap."""
from __future__ import annotations

import numpy as np
import pandas as pd


def parse_timestamps(s: pd.Series) -> pd.Series:
    try:
        return pd.to_datetime(s, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        return pd.to_datetime(s, errors="coerce")


def clean_dataframe(df: pd.DataFrame, ts_col: str, target_col: str | None = None, max_gap: int = 6,
                    max_missing_frac: float = 0.5, outlier_action: str = "none") -> tuple[pd.DataFrame, list[str]]:
    """Return a clean, numeric, time-indexed frame and a human-readable log of every change made."""
    log: list[str] = []
    d = df.copy()
    n0 = len(d)
    d[ts_col] = parse_timestamps(d[ts_col])
    bad_ts = int(d[ts_col].isna().sum())
    if bad_ts:
        d = d.dropna(subset=[ts_col])
        log.append(f"Dropped {bad_ts} rows with unparseable timestamps.")
    for c in d.columns:
        if c == ts_col:
            continue
        if (not pd.api.types.is_numeric_dtype(d[c])) or pd.api.types.is_bool_dtype(d[c]):
            before = d[c].notna().sum()
            conv = pd.to_numeric(d[c].astype(object).replace({True: 1, False: 0}), errors="coerce")
            lost = int(before - conv.notna().sum())
            if conv.notna().mean() >= 0.8:
                d[c] = conv
                if lost:
                    log.append(f"Column '{c}': coerced to numeric; {lost} non-numeric entries set to missing.")
            else:
                d = d.drop(columns=c)
                log.append(f"Column '{c}': non-numeric, excluded from causal analysis.")
    n_full = int(d.duplicated().sum())
    if n_full:
        d = d.drop_duplicates()
        log.append(f"Removed {n_full} fully duplicated rows.")
    n_ts = int(d.duplicated(subset=[ts_col]).sum())
    if n_ts:
        d = d.groupby(ts_col, as_index=False).mean(numeric_only=True)
        log.append(f"Merged {n_ts} rows sharing a timestamp (numeric mean).")
    d = d.sort_values(ts_col).set_index(ts_col)
    d.index.name = "timestamp"
    d = d.replace([np.inf, -np.inf], np.nan)
    drop = [c for c in d.columns if d[c].isna().mean() > max_missing_frac]
    if drop:
        d = d.drop(columns=drop)
        log.append(f"Dropped columns with >{max_missing_frac:.0%} missing: {drop}.")
    const = [c for c in d.columns if d[c].nunique(dropna=True) <= 1]
    if const:
        d = d.drop(columns=const)
        log.append(f"Dropped constant columns: {const}.")
    if outlier_action == "clip":
        for c in d.columns:
            if c == target_col or d[c].nunique() <= 2:
                continue
            lo, hi = d[c].quantile([0.001, 0.999])
            span = hi - lo
            n_out = int(((d[c] < lo - 3 * span) | (d[c] > hi + 3 * span)).sum())
            if n_out:
                d[c] = d[c].where((d[c] >= lo - 3 * span) & (d[c] <= hi + 3 * span))
                log.append(f"Column '{c}': {n_out} extreme outliers set to missing before interpolation.")
    miss0 = int(d.isna().sum().sum())
    if miss0:
        non_target = [c for c in d.columns if c != target_col]
        d[non_target] = d[non_target].interpolate(method="time", limit=max_gap, limit_direction="both")
        log.append(f"Interpolated missing values (time-based, max gap {max_gap} steps): {miss0} -> {int(d.isna().sum().sum())} remaining.")
    before = len(d)
    d = d.dropna()
    if before - len(d):
        log.append(f"Dropped {before - len(d)} rows still containing missing values after interpolation.")
    if target_col and target_col in d.columns:
        d[target_col] = (d[target_col] > 0).astype(int)
    log.append(f"Final dataset: {len(d)} rows x {d.shape[1]} columns (from {n0} raw rows).")
    return d, log


def resample_numeric(df: pd.DataFrame, freq: str, binary_cols: list[str] | None = None) -> pd.DataFrame:
    binary_cols = binary_cols or [c for c in df.columns if set(df[c].dropna().unique()) <= {0, 1}]
    agg = {c: ("max" if c in binary_cols else "mean") for c in df.columns}
    return df.resample(freq).agg(agg)


def merge_sources(frames: dict[str, pd.DataFrame], freq: str | None = None) -> pd.DataFrame:
    """Merge heterogeneous time series (different sampling rates) onto a common grid."""
    if not frames:
        raise ValueError("No data frames to merge.")
    if freq is None:
        steps = [pd.Series(f.index).diff().median() for f in frames.values() if len(f) > 2]
        freq = pd.tseries.frequencies.to_offset(max(steps)) if steps else "h"
        freq = freq.freqstr if hasattr(freq, "freqstr") else str(freq)
    out = None
    for name, f in frames.items():
        r = resample_numeric(f, freq)
        r = r.add_prefix(f"{name}__") if (out is not None and set(r.columns) & set(out.columns)) else r
        out = r if out is None else out.join(r, how="outer")
    return out.sort_index()


def events_to_features(events: pd.DataFrame, index: pd.DatetimeIndex, ts_col: str = "timestamp",
                       type_col: str = "event_type") -> pd.DataFrame:
    """Count events per time bin, one column per event type (`evt_<type>`)."""
    ev = events.copy()
    ev[ts_col] = parse_timestamps(ev[ts_col])
    ev = ev.dropna(subset=[ts_col])
    if len(index) < 2:
        return pd.DataFrame(index=index)
    step = pd.Series(index).diff().median()
    pos = np.searchsorted(index.values, ev[ts_col].values, side="right") - 1
    ok = (pos >= 0) & (ev[ts_col].values <= index.values[-1] + step.to_timedelta64())
    ev = ev[ok].copy()
    ev["_bin"] = index[pos[ok]]
    feats = ev.groupby(["_bin", type_col]).size().unstack(fill_value=0).reindex(index, fill_value=0)
    feats.columns = [f"evt_{str(c).strip().lower().replace(' ', '_')}" for c in feats.columns]
    return feats


def derive_target_from_events(events: pd.DataFrame, index: pd.DatetimeIndex, event_name: str = "failure") -> pd.Series:
    f = events_to_features(events, index)
    col = f"evt_{event_name}"
    return (f[col] > 0).astype(int).rename("failure") if col in f else pd.Series(0, index=index, name="failure")


def derive_target_from_rule(df: pd.DataFrame, column: str, op: str, threshold: float, name: str = "failure") -> pd.Series:
    ops = {"<": df[column] < threshold, "<=": df[column] <= threshold, ">": df[column] > threshold, ">=": df[column] >= threshold}
    return ops[op].astype(int).rename(name)


def time_since_event(events: pd.DataFrame, index: pd.DatetimeIndex, event_name: str, unit_hours: float = 24.0) -> pd.Series:
    f = events_to_features(events, index)
    col = f"evt_{event_name}"
    if col not in f:
        raise KeyError(event_name)
    last = pd.Series(np.where(f[col] > 0, index.values, np.datetime64("NaT")), index=index).ffill()
    return ((index.to_series() - last).dt.total_seconds() / 3600 / unit_hours).fillna(0).rename(f"{event_name}_age")


def block_bootstrap_idx(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Moving-block bootstrap row indices (keeps short-range autocorrelation)."""
    block = max(1, min(block, n))
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, n_blocks)
    return np.concatenate([np.arange(s, s + block) for s in starts])[:n]
