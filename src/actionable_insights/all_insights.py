import os
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.stats.proportion as smp
from scipy.stats import chi2_contingency
# CONFIGURATION
DATA_PATH = r"D:\Projects\DataCo Analytics\data\processed\dataco_supply_chain_data.parquet"
OUTPUT_DIR = r"D:\Projects\DataCo Analytics\outputs"
# LOADING THE DATA
def load_dataset():
    df = pd.read_parquet(DATA_PATH)
    return df
# PREPROCESSING THE DATA
def preprocess(df):
    df["days_for_shipping_real"] = pd.to_numeric(df["days_for_shipping_real"], errors="coerce")
    df["days_for_shipment_schedule"] = pd.to_numeric(df["days_for_shipment_schedule"], errors="coerce")
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    df = df[(df["order_date"] >= "2015-01-01") & (df["order_date"] <= "2018-01-31")]
    df["order_month"] = (df["order_date"].dt.to_period("M").dt.to_timestamp())
    return df
# RUNNING INSIGHT 1
def run_insight_1(df):
    late_fc = df[
        (df.shipping_mode == "First Class") &
        (df.is_delayed == 1)
    ].shape[0]
    total_fc = df[df.shipping_mode == "First Class"].shape[0]
    late_std = df[
        (df.shipping_mode == "Standard Class") &
        (df.is_delayed == 1)
    ].shape[0]
    total_std = df[df.shipping_mode == "Standard Class"].shape[0]
    z_stat, p_value = smp.proportions_ztest(
        [late_fc, late_std],
        [total_fc, total_std]
    )
    late_rate_fc = late_fc / total_fc
    late_rate_std = late_std / total_std
    return {
        "late_rate_first_class": float(late_rate_fc),
        "late_rate_standard_class": float(late_rate_std),
        "difference": float(late_rate_fc - late_rate_std),
        "z_stat": float(z_stat),
        "p_value": float(p_value)
    }
# RUNNING INSIGHT 2
def run_insight_2(df):
    contingency = pd.crosstab(df["order_region"], df["is_delayed"])
    chi2, p, dof, expected = chi2_contingency(contingency)
    n = contingency.sum().sum()
    k = min(contingency.shape) - 1
    cramers_v = np.sqrt(chi2 / (n * k))
    return {
        "chi_square_statistic": float(chi2),
        "p_value": float(p),
        "degrees_of_freedom": int(dof),
        "cramers_v": float(cramers_v)
    }
# RUNNING INSIGHT 3
def run_insight_3(df):
    monthly = (
        df.groupby("order_month")["is_delayed"]
        .agg(total="count", late="sum")
        .assign(late_rate=lambda x: x["late"] / x["total"])
        .reset_index()
    )
    monthly["time_index"] = range(len(monthly))
    X = sm.add_constant(monthly["time_index"])
    y = monthly["late_rate"]
    model = sm.OLS(y, X).fit()
    return {
    "intercept": float(model.params["const"]),
    "slope": float(model.params["time_index"]),
    "p_value_slope": float(model.pvalues["time_index"]),
    "r_squared": float(model.rsquared)
    }
# RUNNING THE MAIN FUNCTION
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Loading dataset...")
    df = load_dataset()
    df = preprocess(df)
    print(df[df["shipping_mode"] == "First Class"].shape[0])
    print("Rows:", df.shape[0])
    print("Running Insight 1...")
    insight_1 = run_insight_1(df)
    print("Running Insight 2...")
    insight_2 = run_insight_2(df)
    print("Running Insight 3...")
    insight_3 = run_insight_3(df)
    with open(os.path.join(OUTPUT_DIR, "insight_1_results.json"), "w") as f:
        json.dump(insight_1, f, indent=4)
    with open(os.path.join(OUTPUT_DIR, "insight_2_results.json"), "w") as f:
        json.dump(insight_2, f, indent=4)
    with open(os.path.join(OUTPUT_DIR, "insight_3_results.json"), "w") as f:
        json.dump(insight_3, f, indent=4)
    print("All insights completed successfully.")
if __name__ == "__main__":
    main()