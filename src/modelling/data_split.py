from __future__ import annotations
import pandas as pd
TRAIN_END = pd.Timestamp("2016-12-31 23:59:59")
TEST_START = pd.Timestamp("2017-01-01 00:00:00")
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["order_month"] = out["order_date"].dt.month.astype(int)
    out["order_dow"] = out["order_date"].dt.dayofweek.astype(int)
    out["is_weekend"] = (out["order_dow"] >= 5).astype(int)
    out["order_year"] = out["order_date"].dt.year.astype(int)
    return out
def time_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
      Train: 2015-01-01 to 2016-12-31
      Test:  2017-01-01 to 2018-01-31
    """
    df = df.sort_values("order_date").reset_index(drop=True)
    train = df[df["order_date"] <= TRAIN_END].copy()
    test = df[df["order_date"] >= TEST_START].copy()
    return train, test