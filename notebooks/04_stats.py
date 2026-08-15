"""Step 8 strengthening: regression + significance test for capex -> US electricity demand."""
import pandas as pd, numpy as np
from scipy import stats
import statsmodels.api as sm

DATA = "/app/files/DockerFiles/processed"
cap = pd.read_csv(f"{DATA}/bigtech_capex_wide.csv").rename(columns={"fiscal_year": "year"})
elec = pd.read_csv(f"{DATA}/us_electricity.csv")
metric_cols = [c for c in cap.columns if c != "year"]

us = elec[elec["country"] == "United States"].copy()
g = cap.groupby("year")[metric_cols].sum()
tot = g.sum(axis=1).rename("total_capex").reset_index()

m = us.merge(tot, on="year", how="inner").dropna(subset=["total_capex", "electricity_demand"])
m = m[m["year"] >= 2018]

x = m["total_capex"].values.astype(float)        # single scalar series
y = m["electricity_demand"].values.astype(float)

r, p = stats.pearsonr(x, y)
slope, intercept, r_v, p_v, se = stats.linregress(x, y)
X = sm.add_constant(x)
ols = sm.OLS(y, X).fit()

print("=== Big Tech total capex -> US electricity demand (2018-2025) ===")
print(f"n = {len(m)}")
print(f"Pearson r = {r:.3f}  (p = {p:.4f})")
print(f"OLS slope = {slope:.4f} TWh per $B capex  95% CI [{ols.conf_int()[1,0]:.4f}, {ols.conf_int()[1,1]:.4f}]")
print(f"R-squared = {ols.rsquared:.3f}   F p-value = {ols.f_pvalue:.4f}")
print("\nPer-company correlation with US demand (2018-2025):")
for c in metric_cols:
    d = us.merge(cap[["year", c]], on="year").dropna()
    d = d[d["year"] >= 2018]
    rr, pp = stats.pearsonr(d[c].astype(float), d["electricity_demand"].astype(float))
    print(f"  {c:6s}: r = {rr:.3f} (p = {pp:.4f}, n={len(d)})")
