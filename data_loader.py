"""Reading and validating CSV / Excel data (time series + event logs)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from config import VARIABLE_META
from utils.preprocessing import parse_timestamps

TS_HINTS = ("timestamp", "time", "datetime", "date", "ts")


def read_table(source, filename: str | None = None, sheet=0) -> pd.DataFrame:
    """Read CSV/TSV/TXT/XLSX/XLS from a path or an uploaded file object."""
    name = (filename or getattr(source, "name", None) or str(source)).lower()
    if hasattr(source, "seek"):
        source.seek(0)
    if name.endswith((".xlsx", ".xlsm", ".xls")):
        return pd.read_excel(source, sheet_name=sheet)
    if name.endswith((".csv", ".tsv", ".txt")):
        try:
            return pd.read_csv(source, sep=None, engine="python")
        except Exception:
            if hasattr(source, "seek"):
                source.seek(0)
            return pd.read_csv(source)
    raise ValueError(f"Unsupported file type: {name}. Please upload .csv, .xlsx or .xls")


def excel_sheets(source) -> list[str]:
    if hasattr(source, "seek"):
        source.seek(0)
    names = pd.ExcelFile(source).sheet_names
    if hasattr(source, "seek"):
        source.seek(0)
    return names


def detect_timestamp_column(df: pd.DataFrame) -> str | None:
    for c in df.columns:
        if str(c).strip().lower() in TS_HINTS:
            return c
    best, best_rate = None, 0.0
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            rate = parse_timestamps(df[c].head(500)).notna().mean()
            if rate > 0.9 and rate > best_rate:
                best, best_rate = c, rate
    return best


@dataclass
class ValidationReport:
    n_rows: int
    n_cols: int
    timestamp_col: str | None
    issues: list = field(default_factory=list)          # dicts: severity, code, column, message
    missing: pd.DataFrame = None
    dtypes: pd.DataFrame = None
    duplicates: dict = field(default_factory=dict)
    sampling: dict = field(default_factory=dict)
    stats: pd.DataFrame = None

    @property
    def errors(self):
        return [i for i in self.issues if i["severity"] == "error"]

    @property
    def warnings(self):
        return [i for i in self.issues if i["severity"] == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def add(self, severity, code, message, column=None):
        self.issues.append(dict(severity=severity, code=code, column=column, message=message))


def validate_dataframe(df: pd.DataFrame, timestamp_col: str | None = None, target_col: str | None = None) -> ValidationReport:
    ts = timestamp_col or detect_timestamp_column(df)
    rep = ValidationReport(len(df), df.shape[1], ts)
    if len(df) == 0:
        rep.add("error", "EMPTY", "The dataset contains no rows.")
        rep.missing, rep.dtypes, rep.stats = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        return rep
    if ts is None or ts not in df.columns:
        rep.add("error", "NO_TIMESTAMP", "No timestamp column detected. Select one manually.")
    else:
        parsed = parse_timestamps(df[ts])
        n_bad = int(parsed.isna().sum())
        if n_bad:
            rep.add("error" if n_bad / len(df) > 0.2 else "warning", "BAD_TIMESTAMP",
                    f"{n_bad} timestamps could not be parsed.", ts)
        p = parsed.dropna().sort_values()
        if len(p) > 2:
            dt = p.diff().dropna()
            med = dt.median()
            irregular = float((dt != med).mean())
            gaps = int((dt > 3 * med).sum()) if med > pd.Timedelta(0) else 0
            rep.sampling = dict(start=str(p.iloc[0]), end=str(p.iloc[-1]), median_step=str(med),
                                irregular_pct=irregular, gaps=gaps, sorted=bool(parsed.dropna().is_monotonic_increasing))
            if gaps:
                rep.add("warning", "GAPS", f"{gaps} large time gaps (>3x the median step) detected.", ts)
            if not rep.sampling["sorted"]:
                rep.add("info", "UNSORTED", "Rows are not time-ordered; they will be sorted.", ts)
    # duplicates
    full = int(df.duplicated().sum())
    dup_ts = int(df.duplicated(subset=[ts]).sum()) if ts in df.columns else 0
    rep.duplicates = dict(full_rows=full, duplicate_timestamps=dup_ts)
    if full:
        rep.add("warning", "DUP_ROWS", f"{full} fully duplicated rows.")
    if dup_ts - full > 0:
        rep.add("warning", "DUP_TS", f"{dup_ts - full} rows share a timestamp but differ in values.")
    # missing
    miss = df.isna().sum()
    rep.missing = pd.DataFrame(dict(column=miss.index, missing=miss.values, pct=(miss.values / len(df) * 100).round(2))
                               ).sort_values("pct", ascending=False).reset_index(drop=True)
    for _, r in rep.missing[rep.missing.pct > 0].iterrows():
        sev = "error" if r.pct > 50 else "warning"
        rep.add(sev, "MISSING", f"{int(r.missing)} missing values ({r.pct:.1f}%).", r.column)
    # types
    rows = []
    for c in df.columns:
        if c == ts:
            rows.append(dict(column=c, dtype=str(df[c].dtype), inferred="timestamp", issue=""))
            continue
        issue, inferred = "", "numeric"
        if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_datetime64_any_dtype(df[c]):
            conv = pd.to_numeric(df[c], errors="coerce")
            ok_rate = conv.notna().sum() / max(df[c].notna().sum(), 1)
            if ok_rate >= 0.8:
                n_bad = int(df[c].notna().sum() - conv.notna().sum())
                if n_bad:
                    issue = f"{n_bad} non-numeric entries (e.g. {df[c][conv.isna() & df[c].notna()].unique()[:3].tolist()})"
                    rep.add("warning", "WRONG_TYPE", f"Numeric column stored as text: {issue}.", c)
                else:
                    issue = "numeric stored as text"
                    rep.add("info", "TEXT_NUMERIC", "Numeric column stored as text; will be converted.", c)
            else:
                inferred, issue = "categorical/text", "non-numeric; excluded from causal analysis"
                rep.add("info", "NON_NUMERIC", "Non-numeric column will be excluded.", c)
        rows.append(dict(column=c, dtype=str(df[c].dtype), inferred=inferred, issue=issue))
    rep.dtypes = pd.DataFrame(rows)
    num = df.drop(columns=[ts] if ts in df.columns else []).apply(pd.to_numeric, errors="coerce")
    for c in num.columns:
        s = num[c].dropna()
        if len(s) == 0:
            continue
        if np.isinf(s).any():
            rep.add("warning", "INF", "Contains infinite values.", c)
        if s.nunique() <= 1:
            rep.add("warning", "CONSTANT", "Constant column; carries no causal information.", c)
        meta = VARIABLE_META.get(c)
        if meta:
            lo, hi = meta["bounds"]
            n_out = int(((s < lo) if lo is not None else False).sum() if lo is not None else 0) + \
                    int(((s > hi) if hi is not None else False).sum() if hi is not None else 0)
            if n_out:
                rep.add("warning", "RANGE", f"{n_out} values outside the physical range {meta['bounds']}.", c)
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr > 0:
            n_o = int(((s < q1 - 5 * iqr) | (s > q3 + 5 * iqr)).sum())
            if n_o:
                rep.add("warning", "OUTLIER", f"{n_o} extreme outliers (beyond 5 IQR).", c)
    rep.stats = num.describe().T.round(4) if len(num.columns) else pd.DataFrame()
    if target_col:
        if target_col not in df.columns:
            rep.add("error", "NO_TARGET", f"Target column '{target_col}' not found.")
        else:
            t = pd.to_numeric(df[target_col], errors="coerce").dropna()
            if t.nunique() > 2:
                rep.add("error", "TARGET_NOT_BINARY", f"Target '{target_col}' must be binary (0/1). Derive it from a rule or events.", target_col)
            elif (t > 0).sum() < 20:
                rep.add("error", "FEW_POSITIVES", f"Only {(t > 0).sum()} failure rows; at least 20 are needed.", target_col)
            elif (t > 0).mean() < 0.005:
                rep.add("warning", "RARE_TARGET", f"Failure rate is very low ({(t > 0).mean():.2%}).", target_col)
    if len(df) < 300:
        rep.add("warning", "SMALL_N", f"Only {len(df)} rows; causal discovery will be unreliable.")
    return rep


def validate_events(ev: pd.DataFrame) -> tuple[bool, list[str]]:
    msgs = []
    cols = {c.lower(): c for c in ev.columns}
    if "timestamp" not in cols:
        msgs.append("Event file needs a 'timestamp' column.")
    if "event_type" not in cols:
        msgs.append("Event file needs an 'event_type' column.")
    return (not msgs), msgs


def load_sample() -> tuple[pd.DataFrame, pd.DataFrame]:
    from config import SAMPLE_DATASET, SAMPLE_EVENTS
    if not Path(SAMPLE_DATASET).exists():
        from data.generate_data import main
        main()
    return pd.read_csv(SAMPLE_DATASET), pd.read_csv(SAMPLE_EVENTS)
