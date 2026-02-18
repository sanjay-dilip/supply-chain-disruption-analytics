from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_score, recall_score, confusion_matrix
def evaluate_binary(y_true, proba, threshold: float = 0.5) -> dict:
    proba = np.asarray(proba)
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "precision": float(precision_score(y_true, pred)),
        "recall": float(recall_score(y_true, pred)),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),  # [[TN,FP],[FN,TP]]
        "threshold": float(threshold),
    }
def lift_table(y_true, proba, n_bins: int = 10) -> pd.DataFrame:
    """
    Creates a decile lift table.
    Bin 1 is highest risk (largest probabilities).
    """
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba)
    df = pd.DataFrame({"y": y_true, "p": proba}).sort_values("p", ascending=False).reset_index(drop=True)
    # assign bins, bin=1 is highest risk
    df["bin"] = pd.qcut(df.index + 1, q=n_bins, labels=False) + 1
    overall_rate = df["y"].mean()
    out = (
        df.groupby("bin", as_index=False)
          .agg(
              orders=("y", "size"),
              delayed=("y", "sum"),
              delay_rate=("y", "mean"),
              avg_score=("p", "mean"),
          )
    )
    out["baseline_delay_rate"] = overall_rate
    out["lift_vs_baseline"] = out["delay_rate"] / overall_rate
    # adding cumulative coverage to get "top-K%" policies
    out = out.sort_values("bin")  # 1..n, already high to low
    out["cum_orders"] = out["orders"].cumsum()
    out["cum_delayed"] = out["delayed"].cumsum()
    out["cum_delay_rate"] = out["cum_delayed"] / out["cum_orders"]
    # percent columns for readability
    out["delay_rate_pct"] = (out["delay_rate"] * 100).round(2)
    out["baseline_delay_rate_pct"] = (out["baseline_delay_rate"] * 100).round(2)
    out["lift_vs_baseline"] = out["lift_vs_baseline"].round(3)
    out["avg_score"] = out["avg_score"].round(4)
    out["cum_delay_rate_pct"] = (out["cum_delay_rate"] * 100).round(2)
    # keeping clean column order
    cols = [
        "bin",
        "orders", "delayed",
        "delay_rate_pct",
        "avg_score",
        "baseline_delay_rate_pct",
        "lift_vs_baseline",
        "cum_orders", "cum_delayed", "cum_delay_rate_pct",
    ]
    return out[cols]
def top_k_summary(y_true, proba, ks=(0.05, 0.10, 0.20)) -> pd.DataFrame:
    import pandas as pd
    import numpy as np
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba)
    df = pd.DataFrame({"y": y, "p": p}).sort_values("p", ascending=False).reset_index(drop=True)
    baseline = df["y"].mean()
    rows = []
    for k in ks:
        n = int(round(len(df) * k))
        sub = df.head(max(n, 1))
        rows.append({
            "top_k_pct": int(k * 100),
            "orders": int(len(sub)),
            "delay_rate_pct": round(sub["y"].mean() * 100, 2),
            "baseline_delay_rate_pct": round(baseline * 100, 2),
            "lift_vs_baseline": round(sub["y"].mean() / baseline, 3),
            "coverage_of_all_delays_pct": round(sub["y"].sum() / df["y"].sum() * 100, 2),
        })
    return pd.DataFrame(rows)