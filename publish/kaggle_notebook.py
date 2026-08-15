# --- Kaggle notebook header -----------------------------------------------
# Title: AI's Appetite for Power — Big Tech Capex vs US Electricity Demand
# (Run on Kaggle: input = this dataset, Python 3.10+, pandas/matplotlib only)
# ---------------------------------------------------------------------------
import os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

INPUT = "/kaggle/input/ai-appetite-for-power"
def p(*parts): return os.path.join(INPUT, *parts)

capex = pd.read_csv(p("processed", "bigtech_capex_wide.csv"))
us    = pd.read_csv(p("processed", "us_electricity.csv")).rename(
    columns={"year": "fiscal_year", "electricity_demand": "us_electricity_demand_twh"})

# aggregate capex vs demand
cb = capex.merge(us[["fiscal_year", "us_electricity_demand_twh"]],
                 on="fiscal_year", how="left")
cb["total_capex"] = cb[["MSFT", "GOOG", "AMZN", "META"]].sum(axis=1)
recent = cb.loc[2018:2025].dropna()
r = np.corrcoef(recent["total_capex"], recent["us_electricity_demand_twh"])[0, 1]

print(f"Big Tech capex vs US demand correlation (2018-2025): r = {r:.2f}")

# dual-axis chart
fig, ax1 = plt.subplots(figsize=(10, 5.5))
ax1.bar(recent["fiscal_year"], recent["total_capex"], color="steelblue", alpha=.7)
ax1.set_ylabel("Capex (USD bn)")
ax2 = ax1.twinx()
ax2.plot(recent["fiscal_year"], recent["us_electricity_demand_twh"],
         color="darkred", marker="o")
ax2.set_ylabel("Demand (TWh)")
ax1.set_title("Big Tech capex vs US electricity demand (2018-2025)")
plt.show()
# ---------------------------------------------------------------------------
