import statsmodels.api as sm
import pandas as pd
dataco_df = pd.read_parquet(r'D:\Projects\DataCo Analytics\data\processed\dataco_supply_chain_data.parquet')
dataco_df["order_date"] = pd.to_datetime(dataco_df["order_date"], errors="coerce")
dataco_df = dataco_df[(dataco_df["order_date"] >= "2015-01-01") & (dataco_df["order_date"] <= "2018-01-31")]
dataco_df["order_month"] = dataco_df["order_date"].dt.to_period("M").dt.to_timestamp()
dataco_df["days_for_shipping_real"] = pd.to_numeric(dataco_df["days_for_shipping_real"], errors="coerce")
dataco_df["days_for_shipment_schedule"] = pd.to_numeric(dataco_df["days_for_shipment_schedule"], errors="coerce")
dataco_df["is_delayed"] = (dataco_df["days_for_shipping_real"] - dataco_df["days_for_shipment_schedule"] > 0).astype(int)
monthly = (
    dataco_df.groupby("order_month")["is_delayed"]
      .agg(total="count", late="sum")
      .assign(late_rate=lambda x: x["late"] / x["total"])
      .reset_index()
)
X = sm.add_constant(range(len(monthly)))
y = monthly["late_rate"]
model = sm.OLS(y, X).fit()
print(model.summary())