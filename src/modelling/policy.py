from __future__ import annotations

import json
import os
import pandas as pd

from .evaluate import top_k_summary

def capacity_policy_report(
    y_true,
    proba,
    ks=(0.05, 0.10, 0.20),
) -> pd.DataFrame:
    """
    Uses top_k_summary to produce a policy-friendly table:
    - how many orders get acted on (orders)
    - observed delay rate in that slice
    - lift vs baseline
    - coverage of all delays (how many delayed orders fall in that slice)
    """
    return top_k_summary(y_true, proba, ks=ks)

def save_policy_outputs(
    df_policy: pd.DataFrame,
    output_dir: str,
    filename_prefix: str,
) -> dict:
    os.makedirs(output_dir, exist_ok=True)

    csv_path = os.path.join(output_dir, f"{filename_prefix}_capacity_policy.csv")
    json_path = os.path.join(output_dir, f"{filename_prefix}_capacity_policy.json")

    df_policy.to_csv(csv_path, index=False)

    payload = {
        "policy_table": df_policy.to_dict(orient="records"),
        "csv_path": csv_path,
        "json_path": json_path,
    }
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)

    return payload