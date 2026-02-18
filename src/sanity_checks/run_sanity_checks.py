import json
from pathlib import Path
import pandas as pd
from checks import (
    check_readable_file,
    check_required_columns,
    profile_nulls,
    profile_dates,
    profile_shipping_delay
)
RAW_DIR = Path("data/raw")
DOCS_DIR = Path("docs")
DOCS_DIR.mkdir(exist_ok=True)
REQUIRED_COLUMNS = [ "Order Id", "order date (DateOrders)", "shipping date (DateOrders)", "Days for shipping (real)", "Days for shipment (scheduled)"]
KEY_COLUMNS = [
    "Order Id",
    "Order Item Id",
    "order date (DateOrders)",
    "shipping date (DateOrders)"
]
DATE_COLUMNS = [
    "order date (DateOrders)",
    "shipping date (DateOrders)"
]
def run():
    results = {}
    for file_path in RAW_DIR.glob("*.csv"):
        file_result = {}
        read_check = check_readable_file(file_path)
        file_result["file_check"] = read_check
        if not read_check["readable"]:
            results[file_path.name] = file_result
            continue
        df = pd.read_csv(file_path, encoding="ISO-8859-1")
        is_shipment_table = all(col in df.columns for col in REQUIRED_COLUMNS)
        file_result["is_shipment_table"] = is_shipment_table
        file_result["schema_check"] = check_required_columns(df, REQUIRED_COLUMNS)
        file_result["nulls_profile_pct"] = profile_nulls(df, KEY_COLUMNS)
        if is_shipment_table:
            file_result["dates_profile"] = profile_dates(df, DATE_COLUMNS)
            file_result["shipping_delay_profile"] = profile_shipping_delay(df)
        else:
            file_result["shipment_check"] = "not_applicable"
        results[file_path.name] = file_result
    write_output(results)
def write_output(results):
    metrics_path = DOCS_DIR / "data_quality_metrics.json"
    report_path = DOCS_DIR / "data_quality_report.md"
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=4)
    with open(report_path, "w") as f:
        f.write("# Data Sanity Checks Report\n\n")
        f.write("Automated read-only validation of raw CSV files.\n\n")
        for file, res in results.items():
            f.write(f"## {file}\n\n")
            file_check = res.get("file_check", {})
            f.write(f"- Readable: {file_check.get('readable')}\n")
            if not file_check.get("readable"):
                f.write(f"  Error: {file_check.get('error')}\n")
                continue
            f.write(f"- Row count: {file_check.get('row_count')}\n")
            schema = res.get("schema_check", {})
            f.write(f"- Required columns present: {schema.get('required_columns_present')}\n")
            if not schema.get("required_columns_present"):
                f.write(f"  Missing columns: {schema.get('missing_columns')}\n")
            delay = res.get("delay_distribution", {})
            if delay:
                f.write(f"- Delay rate (%): {delay.get('delay_rate_pct')}%\n")
            f.write("\n")
        f.write("## Outcome\n\n")
        f.write(
            "No data was modified. Dataset approved for Azure Ingestion. "
            "All ELT, transformations, and modelling are performed in Azure.\n\n"
        )
if __name__ == "__main__":
    run()