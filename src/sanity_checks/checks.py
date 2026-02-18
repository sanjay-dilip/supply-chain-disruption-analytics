import pandas as pd
def check_readable_file(file_path):
    try:
        df = pd.read_csv(file_path, encoding="ISO-8859-1")
        return {
            "readable": True,
            "row_count": len(df),
            "column_count": len(df.columns),
        }
    except Exception as e:
        return {
            "readable": False,
            "error": str(e),
        }
def check_required_columns(df, required_columns):
    missing = [col for col in required_columns if col not in df.columns]
    return {
        "required_columns_present": len(missing) == 0,
        "missing_columns": missing
    }
def profile_nulls(df, key_columns):
    return {
        col: round(df[col].isna().mean()*100, 2)
        for col in key_columns
        if col in df.columns
    }
def profile_dates(df, date_columns):
    results = {}
    for col in date_columns:
        if col not in df.columns:
            results[col] = "column_not_found"
            continue
        parsed = pd.to_datetime(df[col], errors='coerce')
        results[col] = {
            "parse_success_dates": round(parsed.notna().mean()*100, 2),
            "min_date": str(parsed.min()),
            "max_date": str(parsed.max())
        }
    return results
def profile_shipping_delay(df):
    required = [
        "Days for shipping (real)",
        "Days for shipment (scheduled)"
    ]
    if not all(col in df.columns for col in required):
        return "not_applicable"
    real = df["Days for shipping (real)"]
    scheduled = df["Days for shipment (scheduled)"]
    delay = real - scheduled
    return {
        "delay_rate_pct": round((delay > 0).mean() * 100, 2),
        "min_delay_days": float(delay.min()),
        "max_delay_days": float(delay.max())
    }