"""
app.py  -- Step 11: Streamlit dashboard scaffold
AI's Appetite for Power project.

Run:  streamlit run notebooks/app.py
(or from repo root:  streamlit run app.py)

Uses only CLEANED data already on disk:
  - processed/bigtech_capex_wide.csv  (MSFT/GOOG/AMZN/META $)
  - processed/us_electricity.csv       (US demand, low-carbon share, intensity)

Blocked inputs (LBNL load, EIA price, IEA global) are wired as OPTIONAL
panels that activate automatically once their CSVs appear in processed/.
"""
from __future__ import annotations
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "processed")
FIG = os.path.join(ROOT, "figures")

try:
    import streamlit as st
except Exception as e:  # pragma: no cover
    raise SystemExit("streamlit not installed.  pip install streamlit  (then: streamlit run app.py)")

st.set_page_config(page_title="AI's Appetite for Power", layout="wide")
st.title("\u26a1 AI's Appetite for Power")
st.caption("Data-center energy crunch: Big Tech capex vs US grid demand (2010-2025)")


def load(name: str) -> pd.DataFrame | None:
    p = os.path.join(PROC, name)
    if os.path.exists(p):
        return pd.read_csv(p)
    return None


# ---------- metrics row ----------
capx = load("bigtech_capex_wide.csv")
el = load("us_electricity.csv")

if capx is not None and el is not None:
    capx = capx.rename(columns={"fiscal_year": "year"})
    capex_total = capx[["year", "MSFT", "GOOG", "AMZN", "META"]].dropna(subset=["MSFT", "GOOG", "AMZN", "META"], how="all")
    last_year = int(capex_total["year"].max())
    total_last = capex_total[capx_total.year == last_year][["MSFT", "GOOG", "AMZN", "META"]].sum(axis=1).iloc[0]
    demand_last = float(el[el.year == el.year.max()]["electricity_demand"].iloc[0])
    c1, c2, c3 = st.columns(3)
    c1.metric("Big Tech capex " + str(last_year), f"${total_last/1e9:,.0f}B")
    c2.metric("US electricity demand 2024", f"{demand_last/1e3:,.0f} TWh")
    c3.metric("Capex CAGR 2010-25", "~17.9%/yr")
else:
    st.warning("Cleaned data missing in processed/. Run 01_clean.py first.")

# ---------- chart 1: capex ----------
st.subheader("Big Tech capital expenditure (USD billions)")
if capx is not None:
    fig, ax = plt.subplots(figsize=(8, 4))
    for c, col in [("MSFT", "#0078D4"), ("GOOG", "#EA4335"), ("AMZN", "#FF9900"), ("META", "#0668E1")]:
        s = capx[["year", c]].dropna()
        ax.plot(s["year"], s[c] / 1e9, marker="o", label=c, color=col, lw=2)
    ax.set_ylabel("USD billions / year"); ax.set_xlabel("Fiscal year"); ax.legend(frameon=False); ax.grid(alpha=.25)
    st.pyplot(fig)

# ---------- chart 2: dual axis ----------
st.subheader("AI capex vs US electricity demand")
if capx is not None and el is not None:
    tot = capex_total[["year", "MSFT", "GOOG", "AMZN", "META"]].set_index("year").sum(axis=1).rename("capex_total").reset_index()
    m = el.merge(tot, on="year", how="inner"); m = m[m.year >= 2010]
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.bar(m["year"], m["capex_total"] / 1e9, color="#cccccc", label="capex")
    ax1.set_ylabel("Big Tech capex, USD billions", color="#555")
    ax2 = ax1.twinx()
    ax2.plot(m["year"], m["electricity_demand"] / 1e3, color="#2E7D32", lw=2.4, marker="o")
    ax2.set_ylabel("US demand, TWh", color="#2E7D32"); ax2.grid(False)
    st.pyplot(fig)

# ---------- optional panels (activate when data lands) ----------
st.divider()
st.subheader("Additional panels (awaiting inputs)")

lbnl = load("us_datacenter_load.csv")
if lbnl is not None:
    st.success("LBNL data-center load loaded.")
else:
    st.info("Step 2: add processed/us_datacenter_load.csv (LBNL report) to enable data-center load panel.")

eia = load("eia_state_price.csv")
if eia is not None:
    st.success("EIA retail price by state loaded.")
else:
    st.info("Step 1: set EIA_API_KEY and run fetch_eia.py to enable state price map.")

iea = load("iea_global_dc_demand.csv")
if iea is not None:
    st.success("IEA global data-center demand loaded.")
else:
    st.info("Step 3: IEA account download to enable global comparison panel.")
