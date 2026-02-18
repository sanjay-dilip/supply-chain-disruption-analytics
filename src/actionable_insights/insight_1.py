import statsmodels.stats.proportion as smp
import pandas as pd
dataco_df = pd.read_parquet(r'D:\Projects\DataCo Analytics\data\processed\dataco_supply_chain_data.parquet')
dataco_df["order_date"] = pd.to_datetime(dataco_df["order_date"], errors="coerce")
dataco_df = dataco_df[(dataco_df["order_date"] >= "2015-01-01") & (dataco_df["order_date"] <= "2018-01-31")]
late_fc = dataco_df[(dataco_df.shipping_mode == "First Class") & (dataco_df.is_delayed == 1)].shape[0]
total_fc = dataco_df[dataco_df.shipping_mode == "First Class"].shape[0]
late_std = dataco_df[(dataco_df.shipping_mode == "Standard Class") & (dataco_df.is_delayed == 1)].shape[0]
total_std = dataco_df[dataco_df.shipping_mode == "Standard Class"].shape[0]
count = [late_fc, late_std]
nobs = [total_fc, total_std]
z_stat, p_value = smp.proportions_ztest(count, nobs)
print(f"Z-statistic: {z_stat}")
print(f"P-value: {p_value}")
print(f"Late rate (First Class): {late_fc / total_fc}")
print(f"Late rate (Standard Class): {late_std / total_std}")
print(f"Difference in late rates: {late_fc / total_fc - late_std / total_std}")
print(f"Difference in late rates (percentage): {(late_fc / total_fc - late_std / total_std) * 100}%")
print(f"Difference in late rates (percentage): {(late_fc / total_fc - late_std / total_std) * 100}%")