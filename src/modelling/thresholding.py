from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import pandas as pd

@dataclass(frozen=True)
class TopKSelectionResult:
    chosen_k: float
    summary_path: str
    summary_df: pd.DataFrame

def _month_starts(start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    start = pd.Timestamp(start.year, start.month, 1)
    end = pd.Timestamp(end.year, end.month, 1)
    months = []
    cur = start
    while cur <= end:
        months.append(cur)
        cur = cur + pd.offsets.MonthBegin(1)
    return months

def _topk_metrics(y_true: np.ndarray, proba: np.ndarray, k: float) -> dict:
    """
    Metrics for a single top-K slice on a validation set.
    Top-K is defined by highest predicted probabilities.
    """
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba)

    df = pd.DataFrame({"y": y, "p": p}).sort_values("p", ascending=False).reset_index(drop=True)

    n = int(round(len(df) * k))
    n = max(n, 1)

    top = df.head(n)
    baseline_rate = df["y"].mean()

    delayed_top = int(top["y"].sum())
    delayed_total = int(df["y"].sum())

    precision_in_slice = float(delayed_top / len(top))
    coverage_of_delays = float(delayed_top / delayed_total) if delayed_total > 0 else 0.0
    delay_rate_in_slice = float(top["y"].mean())
    lift = float(delay_rate_in_slice / baseline_rate) if baseline_rate > 0 else np.nan

    return {
        "k": k,
        "orders": int(len(top)),
        "delayed": delayed_top,
        "precision_in_slice": precision_in_slice,
        "coverage_of_delays": coverage_of_delays,
        "delay_rate_in_slice": delay_rate_in_slice,
        "baseline_delay_rate": float(baseline_rate),
        "lift_vs_baseline": lift,
    }

def walk_forward_select_topk(
    df_train_window: pd.DataFrame,
    features: list[str],
    target_col: str,
    date_col: str,
    model_builder: Callable[[], object],
    ks: Iterable[float] = (0.05, 0.10, 0.20),
    min_precision: float = 0.70,
    min_train_rows: int = 20000,
    start_val_month: str | None = None,
    end_val_month: str | None = None,
    output_dir: str = "outputs/modeling",
    output_filename: str = "threshold_selection_summary.csv",
) -> TopKSelectionResult:
    """
    Monthly walk-forward validation inside the training window.

    For each validation month:
      - train on all data strictly before that month
      - validate on that month only

    For each k in ks, compute:
      - precision in top-k slice
      - coverage of delays in that month (how many delays fall into top-k)

    Selection rule:
      - choose k that maximizes mean coverage_of_delays
      - subject to mean precision_in_slice >= min_precision
      - if none satisfy, choose k with highest mean precision_in_slice
    """
    df = df_train_window.sort_values(date_col).reset_index(drop=True)

    # Decide validation month range automatically if not provided
    min_date = pd.to_datetime(df[date_col].min())
    max_date = pd.to_datetime(df[date_col].max())

    if start_val_month is None:
        # start after we have a bit of history
        start_val_month = str(pd.Timestamp(min_date.year, min_date.month, 1) + pd.offsets.MonthBegin(6))
    if end_val_month is None:
        end_val_month = str(pd.Timestamp(max_date.year, max_date.month, 1))

    start_ts = pd.to_datetime(start_val_month)
    end_ts = pd.to_datetime(end_val_month)

    val_months = _month_starts(start_ts, end_ts)

    rows = []
    for val_start in val_months:
        val_end = val_start + pd.offsets.MonthBegin(1)

        train_fold = df[df[date_col] < val_start]
        val_fold = df[(df[date_col] >= val_start) & (df[date_col] < val_end)]

        if len(train_fold) < min_train_rows or len(val_fold) == 0:
            continue

        X_tr = train_fold[features]
        y_tr = train_fold[target_col].astype(int)

        X_va = val_fold[features]
        y_va = val_fold[target_col].astype(int)

        model = model_builder()
        model.fit(X_tr, y_tr)

        proba = model.predict_proba(X_va)[:, 1]

        for k in ks:
            m = _topk_metrics(y_va.values, proba, float(k))
            m["val_month"] = val_start.strftime("%Y-%m")
            m["train_rows"] = int(len(train_fold))
            m["val_rows"] = int(len(val_fold))
            rows.append(m)

    if not rows:
        raise ValueError("No walk-forward folds were created. Check date ranges and min_train_rows.")

    out = pd.DataFrame(rows)

    # Aggregate per k
    agg = (
        out.groupby("k", as_index=False)
        .agg(
            folds=("val_month", "nunique"),
            mean_precision=("precision_in_slice", "mean"),
            mean_coverage=("coverage_of_delays", "mean"),
            mean_lift=("lift_vs_baseline", "mean"),
            mean_delay_rate_in_slice=("delay_rate_in_slice", "mean"),
            mean_baseline=("baseline_delay_rate", "mean"),
        )
    )

    # Selection with constraint
    feasible = agg[agg["mean_precision"] >= float(min_precision)].copy()
    if len(feasible) > 0:
        chosen_k = float(feasible.sort_values(["mean_coverage", "mean_precision"], ascending=False).iloc[0]["k"])
    else:
        chosen_k = float(agg.sort_values(["mean_precision", "mean_coverage"], ascending=False).iloc[0]["k"])

    # Save detailed + aggregated in one CSV (stacked with a marker)
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, output_filename)

    out2 = out.copy()
    out2.insert(0, "table", "fold_level")

    agg2 = agg.copy()
    agg2.insert(0, "table", "k_level")

    combined = pd.concat([agg2, out2], ignore_index=True, sort=False)
    combined.to_csv(path, index=False)

    return TopKSelectionResult(chosen_k=chosen_k, summary_path=path, summary_df=combined)