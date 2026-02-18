import os
import json
import pandas as pd
# CONFIGURATION
DATA_PATH = r"D:\Projects\DataCo Analytics\data\processed\dataco_supply_chain_data.parquet"
OUTPUT_DIR = r"D:\Projects\DataCo Analytics\outputs"
# LOADING THE DATA
def load_data():
    df = pd.read_parquet(DATA_PATH)
    return df
# PREPROCESSING THE DATA
def preprocess(df):
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    df = df[(df["order_date"] >= "2015-01-01") & (df["order_date"] <= "2018-01-31")]
    df["days_for_shipping_real"] = pd.to_numeric(df["days_for_shipping_real"], errors="coerce")
    df["days_for_shipment_schedule"] = pd.to_numeric(df["days_for_shipment_schedule"], errors="coerce")
    return df
# COMPUTING THE KPIs
def compute_kpis(df):
    total_shipments = len(df)
    total_late = int(df["is_delayed"].sum())
    late_rate = total_late / total_shipments
    avg_sched = float(df["days_for_shipment_schedule"].mean())
    avg_real = float(df["days_for_shipping_real"].mean())
    # Top 3 regions by late rate
    top_regions = (
        df.groupby("order_region")["is_delayed"]
        .mean()
        .sort_values(ascending=False)
        .head(3)
        .to_dict()
    )
    # Top 3 shipping modes by late rate
    top_shipping_modes = (
        df.groupby("shipping_mode")["is_delayed"]
        .mean()
        .sort_values(ascending=False)
        .head(3)
        .to_dict()
    )
    return {
        "total_shipments": int(total_shipments),
        "total_late_shipments": total_late,
        "late_rate": float(late_rate),
        "avg_scheduled_days": avg_sched,
        "avg_actual_days": avg_real,
        "top_regions_by_late_rate": top_regions,
        "top_shipping_modes_by_late_rate": top_shipping_modes
    }
# RUNNING THE MAIN FUNCTION
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Loading dataset...")
    df = load_data()
    df = preprocess(df)
    print("Rows:", df.shape[0])
    print("Unique orders:", df["order_id"].nunique())
    print("Computing KPIs...")
    kpis = compute_kpis(df)
    output_path = os.path.join(OUTPUT_DIR, "kpi_summary.json")
    with open(output_path, "w") as f:
        json.dump(kpis, f, indent=4)
    print("KPI summary generated successfully.")
    print("Saved to:", output_path)
if __name__ == "__main__":
    main()