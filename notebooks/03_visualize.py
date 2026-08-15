"""
03_visualize.py  -- Step 10: charts / figures
AI's Appetite for Power project.
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "processed")
FIG  = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

C = {"MSFT":"#0078D4", "GOOG":"#EA4335", "AMZN":"#FF9900",
     "META":"#0668E1", "demand":"#2E7D32"}
plt.rcParams.update({"figure.dpi": 110, "font.size": 11,
                     "axes.grid": True, "grid.alpha": .25})

def save(fig, name):
    p = os.path.join(FIG, name)
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)

def saveoff(fig, name):  # for text-only stub figures (no tight_layout)
    p = os.path.join(FIG, name)
    fig.savefig(p)
    plt.close(fig)
    print("wrote", p)

el   = pd.read_csv(os.path.join(PROC, "us_electricity.csv"))
capx = pd.read_csv(os.path.join(PROC, "bigtech_capex_wide.csv")).rename(columns={"fiscal_year":"year"})
capL = pd.read_csv(os.path.join(PROC, "bigtech_capex_long.csv")).rename(columns={"fiscal_year":"year"})

# FIG 1: Big Tech capex surge
fig, ax = plt.subplots(figsize=(9, 5))
for c in ["MSFT", "GOOG", "AMZN", "META"]:
    s = capx[["year", c]].dropna()
    ax.plot(s["year"], s[c] / 1e9, marker="o", label=c, color=C[c], lw=2)
ax.set_title("Big Tech capital expenditure, 2010-2025")
ax.set_ylabel("USD billions / year"); ax.set_xlabel("Fiscal year")
ax.legend(frameon=False)
ax.annotate("AI build-out", xy=(2023, 120), xytext=(2016, 135),
            arrowprops=dict(arrowstyle="->", color="#888"))
save(fig, "fig1_bigtech_capex.png")

# FIG 2: US electricity demand
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(el["year"], el["electricity_demand"] / 1e3, color=C["demand"], lw=2.2)
ax.set_title("US electricity demand, 2000-2024")
ax.set_ylabel("TWh / year"); ax.set_xlabel("Year")
recent = el[el.year >= 2019]
ax.scatter([recent.year.iloc[-1]], [recent.electricity_demand.iloc[-1] / 1e3], color=C["demand"], zorder=5)
ax.annotate("re-accelerating since 2019",
            xy=(recent.year.iloc[-1], recent.electricity_demand.iloc[-1] / 1e3),
            xytext=(2008, 4300), arrowprops=dict(arrowstyle="->", color="#888"))
save(fig, "fig2_us_electricity_demand.png")

# FIG 3: dual-axis capex vs demand
tot = capL.groupby("year")["capex_usd"].sum().rename("capex_total").reset_index()
m = el.merge(tot, on="year", how="inner"); m = m[m.year >= 2010]
fig, ax1 = plt.subplots(figsize=(9, 5))
ax1.bar(m["year"], m["capex_total"] / 1e9, color="#cccccc", label="Big Tech capex (L)")
ax1.set_ylabel("Big Tech capex, USD billions", color="#555"); ax1.tick_params(axis="y", labelcolor="#555")
ax2 = ax1.twinx()
ax2.plot(m["year"], m["electricity_demand"] / 1e3, color=C["demand"], lw=2.4, marker="o", label="US electricity demand (R)")
ax2.set_ylabel("US electricity demand, TWh", color=C["demand"]); ax2.tick_params(axis="y", labelcolor=C["demand"]); ax2.grid(False)
ax1.set_title("AI capex vs US electricity demand, 2010-2024"); ax1.set_xlabel("Year")
save(fig, "fig3_capex_vs_demand_dualaxis.png")

# FIG 4: grid decarbonization
e2 = el.dropna(subset=["low_carbon_share_electricity", "carbon_intensity_electricity"])
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(e2["year"], e2["low_carbon_share_electricity"] * 100, color="#2E7D32", lw=2.2, label="low-carbon share")
ax.set_ylabel("Low-carbon share of electricity, %", color="#2E7D32"); ax.tick_params(axis="y", labelcolor="#2E7D32")
ax2 = ax.twinx()
ax2.plot(e2["year"], e2["carbon_intensity_electricity"], color="#8D6E63", lw=2.2, ls="--", label="carbon intensity")
ax2.set_ylabel("Carbon intensity, gCO2/kWh", color="#8D6E63"); ax2.tick_params(axis="y", labelcolor="#8D6E63"); ax2.grid(False)
ax.set_title("US grid decarbonization trends, 2000-2023"); ax.set_xlabel("Year")
save(fig, "fig4_grid_decarbonization.png")

def stub(name, title, note):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.text(.5, .55, title, ha="center", va="center", fontsize=13, weight="bold")
    ax.text(.5, .40, note, ha="center", va="center", fontsize=10, color="#a00")
    ax.axis("off"); saveoff(fig, name)

stub("fig5_lbnl_datacenter_load.png", "US data-center electricity load, 2014-2028",
     "TODO: download LBNL 2024 report supporting file (Step 2, manual login)")
stub("fig6_grid_price_strain.png", "Retail electricity price by state (EIA)",
     "TODO: set EIA_API_KEY and run fetch_eia.py (Step 1)")
stub("fig7_iea_global.png", "Global data-center demand, IEA",
     "TODO: IEA account download (Step 3)")
print("\nDone. Blocked figures are placeholders pending Steps 1-4.")
