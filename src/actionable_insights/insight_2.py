import pandas as pd
from scipy.stats import chi2_contingency
dataco_df = pd.read_parquet(r'D:\Projects\DataCo Analytics\data\processed\dataco_supply_chain_data.parquet')
dataco_df["order_date"] = pd.to_datetime(dataco_df["order_date"], errors="coerce")
dataco_df = dataco_df[(dataco_df["order_date"] >= "2015-01-01") & (dataco_df["order_date"] <= "2018-01-31")]
contingency = pd.crosstab(dataco_df["order_region"], dataco_df["is_delayed"])
chi2, p, dof, expected = chi2_contingency(contingency)
print(f"Chi-square statistic: {chi2}")
print(f"P-value: {p}")
print(f"Degrees of freedom: {dof}")
print(f"Expected frequencies: {expected}")
print(f"Contingency table: {contingency}")