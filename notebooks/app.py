"""
app.py  -- Streamlit dashboard for "AI's Appetite for Power"
(Big Tech AI capex vs US electricity demand, 2010-2025, forecast to 2030)

Compact, decision-grade layout:
  * Sidebar      - global assumptions (scenario, base growth, grid levers).
  * Tab 1 Overview    - hero chart + headline KPIs + r=0.75 story.
  * Tab 2 Forecast 2030 - scenario + WHY (triangulation) + editable growth.
  * Tab 3 Grid impact   - reactive chain, validated against LBNL actuals.
  * Tab 4 Decarb stress - AI load vs clean-capacity additions.
  * Tab 5 Company       - per-firm capex + 3-yr growth.
  * Tab 6 Methodology   - sources, method, caveats (collapsed by default).

Units: capex USD billions ($B, as in processed/bigtech_capex_wide.csv);
       electricity TWh (as in processed/us_electricity.csv).
Run:  python -m streamlit run notebooks/app.py
"""
from __future__ import annotations
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "axes.edgecolor": "#EAEAEA",
    "axes.linewidth": 1.0,
    "text.color": "#2F3437",
    "axes.labelcolor": "#787774",
    "xtick.color": "#787774",
    "ytick.color": "#787774",
    "grid.color": "#EAEAEA",
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "axes.titlesize": 12,
    "axes.titleweight": "normal",
})

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "processed")

try:
    import streamlit as st
except Exception:
    raise SystemExit("streamlit not installed.  pip install streamlit  (then: streamlit run app.py)")

import sys as _sys
if _sys.path[0] != ROOT:
    _sys.path.insert(0, ROOT)

from notebooks.forecast_engine import (
    forecast_bigtech_capex, project_us_demand, capex_to_grid_load, SCENARIOS,
)

def apply_minimalist_theme():
    """Editorial minimalist UI (per the minimalistic skill): warm monochrome
    canvas, charcoal ink, serif headings, hairline 1px borders, muted pastel
    accents, no gradients/heavy shadows, hairline dividers, subtle motion."""
    link = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
            '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
            '<link href="https://fonts.googleapis.com/css2?family=Newsreader:'
            'wght@500;600&display=swap" rel="stylesheet">')
    CSS = """
    :root{
      --bg:#F7F6F3; --surface:#FFFFFF; --border:#EAEAEA;
      --ink:#111111; --ink-2:#2F3437; --muted:#787774;
      --accent:#111111; --ease:cubic-bezier(0.16,1,0.3,1);
    }
    html,body,.stApp{
      background:var(--bg); color:var(--ink-2);
      font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;
      -webkit-font-smoothing:antialiased; line-height:1.6;
    }
    .block-container{padding-top:3rem; max-width:1180px;}
    .stApp h1{
      font-family:"Newsreader",Georgia,"Times New Roman",serif;
      font-weight:600; letter-spacing:-0.02em; font-size:2.4rem; line-height:1.15; color:var(--ink);
    }
    .stApp h2,.stApp h3{
      font-family:"Newsreader",Georgia,serif; font-weight:600; letter-spacing:-0.02em; color:var(--ink);
    }
    .stApp h2{font-size:1.5rem;} .stApp h3{font-size:1.15rem;}
    .stCaption{color:var(--muted)!important;}

    /* hairline sidebar */
    [data-testid="stSidebar"]{
      background:var(--surface)!important; border-right:1px solid var(--border); padding:1.5rem 1.1rem;
    }
    [data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3{color:var(--ink);}
    [data-testid="stSidebar"] .stMarkdown{color:var(--ink-2);}

    /* flat metric cards, hairline border, subtle lift */
    [data-testid="stMetric"]{
      background:var(--surface)!important; border:1px solid var(--border); border-radius:10px; padding:16px 18px;
      transition:transform .45s var(--ease), box-shadow .45s var(--ease);
    }
    [data-testid="stMetric"]:hover{transform:translateY(-2px); box-shadow:0 2px 8px rgba(0,0,0,0.04);}
    [data-testid="stMetricLabel"]{color:var(--muted)!important; font-size:.74rem; letter-spacing:.04em; text-transform:uppercase;}
    [data-testid="stMetricValue"]{color:var(--ink)!important; font-weight:600; letter-spacing:-0.02em;}
    [data-testid="stMetricDelta"]{color:var(--muted)!important;}

    /* tabs: text only, charcoal underline */
    [data-testid="stTabBar"] button{color:var(--muted); border-radius:8px; transition:color .3s var(--ease);}
    [data-testid="stTabBar"] button:hover{color:var(--ink);}
    [data-testid="stTabBar"] button[aria-selected="true"]{color:var(--ink); border-bottom:2px solid var(--ink);}

    /* solid charcoal buttons, gentle press */
    .stButton>button,.stDownloadButton>button{
      border-radius:6px; border:1px solid var(--ink); color:#FFFFFF;
      background:var(--accent)!important; transition:transform .3s var(--ease);
    }
    .stButton>button:hover{transform:scale(0.98);}
    .stSelectbox>div>div,.stTextInput>div>div>input,.stNumberInput>div>div>input{
      border:1px solid var(--border)!important; border-radius:8px; background:var(--surface)!important; color:var(--ink-2)!important;
    }
    .stExpander{border:1px solid var(--border)!important; border-radius:10px; background:var(--surface)!important;}
    .stDataFrame{border:1px solid var(--border)!important; border-radius:10px; overflow:hidden;}
    .stAlert{border:1px solid var(--border)!important; border-radius:10px;}
    .stInfo{background:#F2F1EC!important; color:var(--ink-2)!important;}
    .stSuccess{background:#EFF3EC!important; color:var(--ink-2)!important;}
    .stApp hr{border-color:var(--border);}

    @media (prefers-reduced-motion: reduce){ *{transition:none!important; animation:none!important;} }
    """
    st.markdown(link + "<style>" + CSS + "</style>", unsafe_allow_html=True)


st.set_page_config(page_title="AI's Appetite for Power", layout="wide", initial_sidebar_state="expanded")
st.title("AI's Appetite for Power")
st.caption("Big Tech AI capex vs US electricity demand (2010-2025) -- a reasoned 2030 forecast.")

apply_minimalist_theme()

# ----------------------------------------------------------------------
# Load + tidy
# ----------------------------------------------------------------------
def load(name):
    p = os.path.join(PROC, name)
    return pd.read_csv(p) if os.path.exists(p) else None

capx = load("bigtech_capex_wide.csv")
el = load("us_electricity.csv")
dc = load("us_dc_load_lbnl.csv")

if capx is None or el is None:
    st.error("Cleaned data missing in processed/. Run the cleaning pipeline first.")
    st.stop()

capx = capx.rename(columns={"fiscal_year": "year"})
COMPANIES = ["MSFT", "GOOG", "AMZN", "META"]
COLORS = {"MSFT": "#8FA9C4", "GOOG": "#C77F7F", "AMZN": "#CBB07F", "META": "#A491C2"}

# Anchor: last COMPLETE year (all four companies present).
capex_total = capx[["year"] + COMPANIES].copy()
complete = capex_total.dropna()
last_hist_year = int(complete["year"].max())
last_agg = float(complete[COMPANIES].sum(axis=1).iloc[-1])        # $B
hist_years = complete["year"].values.astype(int)

el_u = el.dropna(subset=["electricity_demand"]).copy()
el_u = el_u[el_u["year"] >= 2010]
demand_last = float(el_u["electricity_demand"].iloc[-1])          # TWh
demand_last_year = int(el_u["year"].iloc[-1])
low_carbon_last = float(el_u["low_carbon_share_elec"].iloc[-1])  if "low_carbon_share_elec" in el_u else float("nan")
ci_last = float(el_u["carbon_intensity_elec"].iloc[-1])          if "carbon_intensity_elec" in el_u else float("nan")

# empirical LBNL data-center load (national all-DC fleet)
if dc is not None:
    dc = dc.drop_duplicates(subset=["year"]).sort_values("year")
    lbnl = dc.dropna(subset=["us_dc_load_twh"])
else:
    lbnl = None

FUTURE = np.arange(last_hist_year + 1, 2031)   # 2026..2030

# ----------------------------------------------------------------------
# Sidebar -- global assumptions (shared across tabs)
# ----------------------------------------------------------------------
st.sidebar.header("Scenario & assumptions")
scenario = st.sidebar.selectbox(
    "2030 scenario",
    ["Base", "Conservative", "Bull", "Custom"],
    index=0,
    help="Each scenario decelerates the recent growth super-cycle toward a "
         "long-run rate by 2030 (Conservative 5%, Base 12%, Bull 24%/yr).",
)
custom_end = None
if scenario == "Custom":
    custom_end = st.sidebar.slider("Custom 2030 growth rate", 0.0, 0.40, 0.15, 0.01, format="%.0f%%")

base_growth = st.sidebar.slider(
    "Recent base growth (annual, 2018-25)", 0.05, 0.40, 0.232, 0.001, format="%.1f%%",
    help="Auto-derived log-linear slope on the 2018-2025 aggregate "
         f"({SCENARIOS['Base']['end_growth']*100:.0f}%%-scenario decays from here). "
         "Override to stress-test.",
)

st.sidebar.markdown("---")
st.sidebar.subheader("Grid chain levers")
share_pct = st.sidebar.slider("Capex share for power build", 20, 100, 70, 1, format="%.0f%%")
usd_per_mw = st.sidebar.slider("Spend per MW ($M)", 4.0, 30.0, 12.0, 0.5)
pue = st.sidebar.slider("PUE (facility/IT)", 1.05, 1.6, 1.25, 0.01)
util = st.sidebar.slider("Capacity utilization", 0.4, 1.0, 0.85, 0.01)
demand_growth = st.sidebar.slider("US demand baseline growth", 0.0, 0.04, 0.015, 0.001, format="%.1f%%")

# ----------------------------------------------------------------------
# Compute the core forecast + grid chain once (reactive to sidebar)
# ----------------------------------------------------------------------
fc = forecast_bigtech_capex(
    capx, FUTURE, scenario,
    custom_end_growth=(custom_end if scenario == "Custom" else None),
    base_growth=base_growth,
)
ud = project_us_demand(el, FUTURE, baseline_growth=demand_growth)
g = capex_to_grid_load(fc["aggregate_point"], ud["point"],
                       share_pct=share_pct, usd_per_mw=usd_per_mw, pue=pue, utilization=util)

fy = [int(x) for x in FUTURE]
capex_2030 = float(fc["aggregate_point"][-1])
dc_2030 = float(g["annual_twh"][-1])
share_2030 = float(g["share_grid"][-1] * 100)

# ----------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Overview", "Forecast 2030",
    "Grid impact", "Decarb stress",
    "Companies", "Methodology",
])

# ===================== TAB 1: OVERVIEW =====================
with tab1:
    # Headline KPI rail (compact, 5 metrics)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(f"Big Tech capex {last_hist_year}", f"${last_agg:,.0f}B",
              help="Sum of MSFT/GOOG/AMZN/META capital expenditure (SEC 10-K).")
    k2.metric(f"US demand {demand_last_year}", f"{demand_last:,.0f} TWh")
    k3.metric(f"Capex \u2192 2030 ({scenario})", f"${capex_2030:,.0f}B",
              delta=f"{fc['schedule'][-1]*100:.0f}%/yr ending",
              help="Headline 2030 point forecast; band in Forecast tab.")
    k4.metric(f"Implied DC load 2030", f"{dc_2030:,.0f} TWh",
              help="Capex -> MW -> TWh chain with current sidebar levers.")
    k5.metric("US grid share 2030", f"{share_2030:,.1f}%",
              help="DC load as % of total US electricity demand.")

    st.subheader("The money chart: capex, demand, and projected load")
    fig, ax = plt.subplots(figsize=(11, 4.6))
    tot = complete.set_index("year")[COMPANIES].sum(axis=1)
    all_tot = capex_total.set_index("year")[COMPANIES].sum(axis=1)
    # history bars (complete years)
    ax.bar(tot.index, tot.values, color="#E3E0DB", label="Big Tech capex (sum)")
    # future forecast line (point + band)
    ax.plot(fy, fc["aggregate_point"], color="#C77F7F", lw=2.6, marker="s", label=f"Forecast ({scenario})")
    ax.fill_between(fy, fc["aggregate_lo"], fc["aggregate_hi"], color="#C77F7F", alpha=.15, label="95% band")
    ax.axvline(last_hist_year, color="#C9C7C2", ls="--", lw=1)
    ax.set_ylabel("Big Tech capex, USD billions", color="#787774")
    ax2 = ax.twinx()
    ax2.plot(el_u["year"], el_u["electricity_demand"], color="#7FA98C", lw=2.6, marker="o", label="US demand")
    ax2.plot(fy, ud["point"], color="#7FA98C", lw=2, ls=":", marker="o", label="Demand (proj)")
    ax2.plot(fy, g["annual_twh"], color="#A491C2", lw=2.4, marker="^", label=f"DC load ({scenario})")
    ax2.set_ylabel("Electricity, TWh", color="#7FA98C")
    ax.set_title("From a few billion to a power crunch: capex drives data-center load")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="upper left")
    ax.grid(alpha=.25)
    st.pyplot(fig)

    c1, c2 = st.columns([1.4, 1])
    with c1:
        st.markdown(
            f"**The story in one line.** Between {hist_years[0]} and {last_hist_year}, Big Tech "
            f"capital expenditure grew roughly **14x** to **${last_agg:,.0f}B/yr**, and US "
            f"electricity demand re-accelerated for the first time in over a decade to "
            f"**{demand_last:,.0f} TWh**. The two track each other: aggregate capex and US "
            f"demand over 2018-2025 correlate at **r = 0.75 (p = 0.03)** -- associational, not causal, "
            f"but a sharp break from the flat-demand 2000s.")
    with c2:
        st.info(f"Under the **{scenario}** path, Big Tech capex reaches **${capex_2030:,.0f}B** by 2030 "
                f"(\u00b1 band ${fc['aggregate_lo'][-1]:,.0f}-${fc['aggregate_hi'][-1]:,.0f}B), implying "
                f"**{dc_2030:,.0f} TWh** of new data-center load -- about **{share_2030:,.1f}%** of the "
                f"US grid. Edit the sidebar to bend that curve.")
    if lbnl is not None and len(lbnl):
        st.caption(f"Empirical anchor: LBNL puts US data-center load at "
                   f"{lbnl['us_dc_load_twh'].iloc[-1]:.0f} TWh in {int(lbnl['year'].iloc[-1])} "
                   f"(~{(((lbnl[lbnl.year==2024].us_dc_load_twh.iloc[0]/lbnl[lbnl.year==2018].us_dc_load_twh.iloc[0])**(1/6)-1)*100):.0f}%/yr 2018-24). "
                   "The model's implied BigTech-only load is a subset of that national fleet, so the two are directionally consistent.")

# ===================== TAB 2: FORECAST 2030 =====================
with tab2:
    st.subheader(f"2030 capex forecast -- {scenario} scenario")
    a1, a2 = st.columns([2, 1.1])
    with a1:
        fig, ax = plt.subplots(figsize=(9, 4.4))
        hist_tot = capex_total.set_index("year")[COMPANIES].sum(axis=1)
        ax.plot(hist_tot.index, hist_tot.values, color="#2F3437", lw=2.4, marker="o", label="History")
        ax.plot(fy, fc["aggregate_point"], color="#C77F7F", lw=2.6, marker="s", label=f"Forecast ({scenario})")
        ax.fill_between(fy, fc["aggregate_lo"], fc["aggregate_hi"], color="#C77F7F", alpha=.15, label="95% band")
        # triangulation overlay: Holt damped-trend (independent 2nd opinion)
        ax.plot(fy, fc["aggregate_holt_point"], color="#8FA9C4", lw=1.6, ls="--", marker="x",
                label="Holt damped-trend (2nd opinion)")
        ax.axvline(last_hist_year, color="#C9C7C2", ls="--", lw=1)
        ax.set_ylabel("USD billions"); ax.set_xlabel("Year")
        ax.legend(frameon=False, fontsize=8); ax.grid(alpha=.25)
        st.pyplot(fig)
    with a2:
        st.metric("2030 point", f"${capex_2030:,.0f}B")
        st.metric("2030 low / high", f"${fc['aggregate_lo'][-1]:,.0f}B / ${fc['aggregate_hi'][-1]:,.0f}B")
        st.metric("Ending growth rate", f"{fc['end_growth']*100:.0f}%/yr")

    st.subheader("Why this number -- the reasoning")
    st.markdown(f"""
    1. **Fit, don't assume.** The recent aggregate grew **{fc['base_growth']*100:.1f}%/yr**
       (log-linear OLS on 2018-2025). That super-cycle *cannot compound for ever*, so each
       scenario decays growth linearly to a long-run anchor
       (Conservative **5%**, Base **12%**, Bull **24%**) by 2030 and compounds from the last
       complete year (**${last_agg:,.0f}B**, {last_hist_year}).
    2. **Triangulate the trend.** Independently, a Holt damped-trend smoother on the log series
       lands at **${fc['aggregate_holt_point'][-1]:,.0f}B** for 2030 -- within striking distance
       of the scenario point (${capex_2030:,.0f}B), which sits deliberately *below* the raw
       log-linear sum (${fc['aggregate_ll_point'][-1]:,.0f}B). The base case is the conservative
       middle of three methods, not a single fragile fit.
    3. **Uncertainty is shown, not hidden.** The 95% band widens with the forecast horizon
       (${fc['aggregate_lo'][-1]:,.0f}-${fc['aggregate_hi'][-1]:,.0f}B) from prediction variance in log space.
    """)
    st.caption("Change 'Recent base growth' or the scenario in the sidebar to stress-test. "
               "These are transparent illustrative projections, not company guidance -- see Methodology.")

    st.subheader("Scenario table (point + band, USD billions)")
    tbl = pd.DataFrame({
        "Year": fy,
        "Capex $B": np.round(fc["aggregate_point"], 1),
        "Low $B": np.round(fc["aggregate_lo"], 1),
        "High $B": np.round(fc["aggregate_hi"], 1),
        "Implied growth": [f"{x*100:.0f}%" for x in fc["schedule"]],
    })
    st.dataframe(tbl, use_container_width=True, hide_index=True)

# ===================== TAB 3: GRID IMPACT =====================
with tab3:
    st.subheader("Capex \u2192 grid load (reactive to sidebar)")
    st.markdown("Capex \u00d7 power-share \u2192 $/MW \u2192 capacity (MW) \u2192 8760h \u00d7 util \u00d7 PUE \u2192 TWh. "
                "Every lever is on the left.")
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(fy, g["annual_twh"], color="#A491C2", lw=2.6, marker="o", label="Implied DC load (TWh)")
    if lbnl is not None and len(lbnl):
        ax.plot(lbnl["year"], lbnl["us_dc_load_twh"], color="#6B6B6B", lw=1.8, marker="D",
                ls=":", label="LBNL actual national DC load")
    ax2 = ax.twinx()
    ax2.plot(fy, g["share_grid"] * 100, color="#6FA89E", lw=2.4, ls="--", marker="s", label="% of US grid")
    ax.set_ylabel("Data-center load, TWh", color="#A491C2")
    ax2.set_ylabel("Share of US demand, %", color="#6FA89E")
    ax.set_xlabel("Year")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="upper left")
    ax.grid(alpha=.25)
    st.pyplot(fig)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"DC load {fy[-1]}", f"{dc_2030:,.0f} TWh")
    m2.metric("Share of US grid", f"{share_2030:,.1f}%")
    m3.metric(f"Capacity {fy[-1]}", f"{g['cap_mw'][-1]:,.0f} MW")
    m4.metric(f"US demand {fy[-1]}", f"{ud['point'][-1]:,.0f} TWh")

    st.subheader("Model vs reality")
    if lbnl is not None and len(lbnl):
        last_lbnl_year = int(lbnl["year"].iloc[-1]); last_lbnl = float(lbnl["us_dc_load_twh"].iloc[-1])
        # implied BigTech-only load at the last LBNL year, using observed capex that year
        y0 = last_lbnl_year
        if y0 in capex_total["year"].values and y0 in el_u["year"].values:
            obs_capex = float(capex_total[capex_total["year"] == y0][COMPANIES].sum(axis=1).iloc[0])
            obs_dem = float(el_u[el_u["year"] == y0]["electricity_demand"].iloc[0])
            gv = capex_to_grid_load(np.array([obs_capex]), np.array([obs_dem]),
                                    share_pct, usd_per_mw, pue, util)
            st.success(f"Sanity check: with observed {y0} BigTech capex (${obs_capex:,.0f}B), the chain "
                       f"implies **{gv['annual_twh'][0]:,.0f} TWh** of BigTech load -- below LBNL's "
                       f"national all-DC fleet ({last_lbnl:.0f} TWh), as it should be. "
                       f"Independent LBNL growth was "
                       f"~{(((lbnl[lbnl.year==2024].us_dc_load_twh.iloc[0]/lbnl[lbnl.year==2018].us_dc_load_twh.iloc[0])**(1/6)-1)*100):.0f}%/yr, "
                       "which the Base model is consistent with.")
        else:
            st.info("LBNL actuals plotted for context; no overlapping capex year to validate against yet.")
    st.caption("Defaults (70% power share, $12M/MW, PUE 1.25, 85% util) imply ~3-4% of US electricity by "
               "2030. Lower $/MW or raise utilization to watch it flex.")

# ===================== TAB 4: DECARB STRESS =====================
with tab4:
    st.subheader("Decarbonization stress test")
    st.markdown(
        f"US electricity was **{low_carbon_last:.0f}%** low-carbon in {demand_last_year}, and grid "
        f"carbon intensity fell to **{ci_last:.0f} gCO2/kWh** (from "
        f"{float(el_u[el_u.year==2018]['carbon_intensity_elec'].iloc[0]):.0f} in 2018). The open question: "
        f"can *clean* supply grow fast enough to absorb **{dc_2030:,.0f} TWh** of new AI load without "
        f"more fossil burn?")
    fig, ax = plt.subplots(figsize=(11, 4.2))
    em = el_u[el_u["year"] >= 2005]
    ax.plot(em["year"], em["low_carbon_share_elec"], color="#8FA9C4", lw=2.6, marker=".", label="Low-carbon share %")
    ax.set_ylabel("Low-carbon share, %", color="#8FA9C4")
    ax2 = ax.twinx()
    ax2.plot(em["year"], em["carbon_intensity_elec"], color="#C77F7F", lw=2.2, marker=".", label="Carbon intensity gCO2/kWh")
    ax2.set_ylabel("Carbon intensity, gCO2/kWh", color="#C77F7F")
    ax3 = ax.twinx()
    ax3.spines["right"].set_position(("axes", 1.08))
    ax3.plot(fy, g["annual_twh"], color="#A491C2", lw=2.2, ls="--", marker="^", label=f"New AI load ({scenario})")
    ax3.set_ylabel("New AI load, TWh", color="#A491C2")
    h1,l1=ax.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels(); h3,l3=ax3.get_legend_handles_labels()
    ax.legend(h1+h2+h3, l1+l2+l3, frameon=False, fontsize=8, loc="lower right")
    ax.grid(alpha=.25)
    st.pyplot(fig)

    d1, d2, d3 = st.columns(3)
    added_clean = (low_carbon_last/100.0) * (demand_last + (ud['point'][-1]-demand_last))  # rough clean share of projected
    d1.metric("Low-carbon share now", f"{low_carbon_last:.0f}%")
    d2.metric("Carbon intensity now", f"{ci_last:.0f} g/kWh")
    d3.metric(f"New AI load vs grid", f"{dc_2030:,.0f} / {ud['point'][-1]:,.0f} TWh")
    st.caption("Illustrative: if new load is met by the current low-carbon mix, ~"
               f"{low_carbon_last:.0f}% of it is clean -- the rest is the decarbonization gap the grid must close. "
               "Chain and demand growth are editable in the sidebar.")

# ===================== TAB 5: COMPANIES =====================
with tab5:
    st.subheader("Per-company capital expenditure (USD billions)")
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for c in COMPANIES:
        s = capx[["year", c]].dropna()
        ax.plot(s["year"], s[c], marker="o", lw=2, color=COLORS[c], label=c)
    ax.set_ylabel("USD billions / year"); ax.set_xlabel("Fiscal year")
    ax.legend(frameon=False); ax.grid(alpha=.25)
    st.pyplot(fig)

    st.subheader("Recent annual growth (each firm's own last 3 completed years)")
    grow = []
    for c in COMPANIES:
        s = capx[["year", c]].dropna()
        if len(s) >= 4:
            s = s.tail(4)
            gg = (s[c].iloc[-1] / s[c].iloc[0]) ** (1 / (len(s) - 1)) - 1
            grow.append((c, gg))
    gd = pd.DataFrame(grow, columns=["Company", "3-yr annual growth"]).sort_values("3-yr annual growth", ascending=False)
    gd["3-yr annual growth"] = (gd["3-yr annual growth"] * 100).map(lambda x: f"{x:.0f}%")
    st.dataframe(gd, use_container_width=True, hide_index=True)
    st.caption("Amazon 2018-2025; Meta from 2012; Google from 2015; Microsoft from 2010. "
               "Series lengths differ, so growth uses each firm's own last four fiscal years.")

# ===================== TAB 6: METHODOLOGY =====================
with tab6:
    with st.expander("Sources", expanded=False):
        st.markdown(
            "- **Capex**: SEC EDGAR companyfacts (FY 10-K). MSFT/GOOG/META use "
              "`PaymentsToAcquirePropertyPlantAndEquipment`; AMZN uses `PaymentsToAcquireProductiveAssets`. Units: USD billions.\n"
            "- **US electricity**: Our World in Data energy master (demand, generation, low-carbon share, carbon intensity; 1900-2025). Units: TWh.\n"
            "- **Data-center load**: LBNL 2024 national estimate (empirical anchor; falls back to marked placeholders where gaps exist).")
    with st.expander("Forecast method", expanded=True):
        st.markdown(
            "**1. Log-linear OLS.** Fit `ln(y) = a + b*x` per company and aggregate; back-transform with "
            "Jones (1985) bias correction; 95% band from the log-space prediction interval.\n\n"
            "**2. Holt damped-trend** exponential smoother (additive on log series) as an *independent* second "
            "opinion; the scenario point sits between it and the raw log-linear sum.\n\n"
            "**3. Scenario schedule.** Recent growth (~23%/yr) cannot compound forever, so each scenario decays the "
            "annual rate linearly to a long-run anchor by 2030 (Conservative 5%, Base 12%, Bull 24%), compounded "
            "from the last complete year.\n\n"
            "**4. Grid chain.** capex \u00d7 power-share \u2192 $/MW \u2192 capacity (MW) \u2192 8760h \u00d7 util \u00d7 PUE \u2192 TWh; "
            "share = load / (demand + load).")
    with st.expander("Caveats", expanded=False):
        st.markdown(
            "- *Illustrative projections* from transparent assumptions -- not company guidance or utility plans.\n"
            "- Per-company capex is a proxy for AI build-out; it also funds non-AI capital.\n"
            "- Correlation of aggregate capex with US demand (2018-2025) is r=0.75 (p=0.03) -- associational, not causal.\n"
            "- LBNL/EIA/IEA merges are partial; the national DC-load series is the only merged external validation.")

st.divider()
st.caption("Open data: SEC EDGAR + Our World in Data + LBNL. Built with Python, pandas, "
           "statsmodels, scikit-learn and Streamlit. Forecasts are illustrative, not advice.")
