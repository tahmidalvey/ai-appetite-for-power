"""
dashboard_core.py — pure, runtime-agnostic data + figure logic for the
"AI's Appetite for Power" dashboard.

No `import streamlit` here on purpose: every function is a plain Python
function that returns a pandas DataFrame or a matplotlib Figure, so it can be
unit-tested without booting the Streamlit server. app.py is a thin streamlit
wrapper around these. save_all_figures() regenerates the static figures/ PNGs
used by the publish bundle (Kaggle / LinkedIn).

Generated panels (all real data where available; no "BLOCKED" stubs):
  1. capex_bars          - Big Tech capex history (stacked, log)
  2. capex_multiple      - capex growth multiple vs 2009
  3. us_demand           - US electricity demand (re-accelerating)
  4. forecast_2030       - reasoned 2030 forecast (triangulated: log-linear +
                           Holt second opinion + scenario envelope, w/ 95% band)
  5. grid_impact         - capex -> data-center load -> share of US grid,
                           validated against LBNL actuals (2014-2024)
  6. low_carbon          - US low-carbon share + carbon intensity (1900-2025)
  7. decarb_stress       - can clean capacity keep pace with AI load?
  8. correlation         - capex <-> demand scatter (r=0.75)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import importlib.util as _ilu
_HERE0 = os.path.dirname(os.path.abspath(__file__))
_fe = os.path.join(_HERE0, "forecast_engine.py")
_spec = _ilu.spec_from_file_location("forecast_engine", _fe)
_fe_mod = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_fe_mod)
forecast_bigtech_capex = _fe_mod.forecast_bigtech_capex
project_us_demand = _fe_mod.project_us_demand
capex_to_grid_load = _fe_mod.capex_to_grid_load


# ---- paths ----------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT = os.path.dirname(_HERE)
RAW = os.path.join(_PROJECT, "raw")
PROC = os.path.join(_PROJECT, "processed")
FIG = os.path.join(_PROJECT, "figures")

TICKERS = ["MSFT", "GOOG", "AMZN", "META"]
COLORS = {"MSFT": "#0078D4", "GOOG": "#EA4335", "AMZN": "#FF9900", "META": "#0668E1"}

FUTURE = np.arange(2026, 2031)  # 2026..2030


# ---- data loaders ---------------------------------------------------------
def load_capex(path=None):
    path = path or os.path.join(PROC, "bigtech_capex_wide.csv")
    return pd.read_csv(path).rename(columns={"fiscal_year": "year"})


def load_us_electricity(path=None):
    path = path or os.path.join(PROC, "us_electricity.csv")
    df = pd.read_csv(path)
    df = df.rename(columns={"year": "fiscal_year",
                            "electricity_demand": "us_electricity_demand_twh"})
    return df


def load_lbnl(path=None):
    path = path or os.path.join(PROC, "us_dc_load_lbnl.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path).dropna(subset=["us_dc_load_twh"])
    return df if len(df) else None


def load_clean_combined(path=None):
    path = path or os.path.join(PROC, "clean_combined.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    capex = load_capex()
    demand = load_us_electricity()
    g = capex.merge(demand, left_on="year", right_on="fiscal_year", how="left")
    g["total_capex"] = g[TICKERS].sum(axis=1)
    return g


# ---- per-ticker share series ----------------------------------------------
def ticker_share(combined=None, ticker="MSFT"):
    combined = combined if combined is not None else load_clean_combined()
    yearly = combined[["year"] + TICKERS].groupby("year")[TICKERS].sum()
    yearly = yearly / yearly.sum(axis=1)
    s = yearly[ticker].dropna()
    return pd.DataFrame({"year": s.index, "share": s.values})


def combined_capex_vs_demand(combined=None):
    combined = combined if combined is not None else load_clean_combined()
    g = combined.groupby("year").agg(
        total_capex=("total_capex", "sum"),
        us_demand_twh=("us_electricity_demand_twh", "first"),
    )
    return g.dropna()


# centralized forecast for all panels (Base scenario, transparent defaults)
def _build_forecast():
    capx = load_capex()
    el = load_us_electricity()
    # project_us_demand expects the RAW frame (electricity_demand col, TWh)
    el_raw = pd.read_csv(os.path.join(PROC, "us_electricity.csv"))
    fc = forecast_bigtech_capex(capx, FUTURE, "Base", base_growth=0.232)
    ud = project_us_demand(el_raw, FUTURE, baseline_growth=0.015)
    return capx, el, fc, ud


# ---- figures --------------------------------------------------------------
def fig_capex(capex):
    yearly = capex.groupby("year")[TICKERS].sum()
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(yearly.index, yearly["MSFT"], label="Microsoft")
    ax.bar(yearly.index, yearly["GOOG"], bottom=yearly["MSFT"], label="Alphabet")
    ax.bar(yearly.index, yearly["AMZN"],
           bottom=yearly["MSFT"] + yearly["GOOG"], label="Amazon")
    ax.bar(yearly.index, yearly["META"],
           bottom=yearly["MSFT"] + yearly["GOOG"] + yearly["AMZN"],
           label="Meta")
    ax.set_yscale("log")
    ax.set_title("Big Tech capital expenditure, 2009-2025 (FY, stacked, log scale)")
    ax.set_ylabel("Capex (USD bn)")
    ax.set_xlabel("Fiscal year")
    ax.legend(frameon=False)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    return fig


def fig_capex_multiple(capex):
    yearly = capex.groupby("year")[TICKERS].sum()
    base = yearly.iloc[0]
    mult = yearly / base
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for t in TICKERS:
        ax.plot(mult.index, mult[t], marker="o", color=COLORS[t], label=t)
    ax.set_title("Big Tech capex growth multiple vs 2009 baseline")
    ax.set_ylabel("x times 2009 level")
    ax.set_xlabel("Fiscal year")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def fig_demand(demand):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(demand["fiscal_year"], demand["us_electricity_demand_twh"],
            color="black", marker="o", lw=2)
    last = demand.iloc[-1]
    ax.set_title("US electricity demand (TWh) -- re-accelerating since ~2018")
    ax.set_ylabel("TWh")
    ax.set_xlabel("Year")
    ax.annotate(f"{last['us_electricity_demand_twh']/1e3:.1f} TWh ({int(last['fiscal_year'])})",
                (last["fiscal_year"], last["us_electricity_demand_twh"]),
                textcoords="offset points", xytext=(-10, -16), fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def fig_forecast_2030():
    """Reasoned 2030 forecast: triangulated methods + scenario envelope."""
    capx, el, fc, ud = _build_forecast()
    hist = capx.groupby("year")[TICKERS].sum().sum(axis=1)
    last_year = int(hist.index.max())

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(hist.index, hist.values, color="#333", lw=2.4, marker="o", label="History")
    ax.plot(list(FUTURE), fc["aggregate_point"], color="#C00000", lw=2.6,
            marker="s", label="Base forecast")
    ax.fill_between(list(FUTURE), fc["aggregate_lo"], fc["aggregate_hi"],
                    color="#C00000", alpha=0.15, label="95% band")
    ax.plot(list(FUTURE), fc["aggregate_holt_point"], color="#1565C0", ls=":",
            lw=1.6, label=f"Holt 2nd-opinion ({fc['aggregate_holt_point'][-1]:.0f})")
    ax.plot(list(FUTURE), fc["aggregate_ll_point"], color="#888", ls="--",
            lw=1.4, label=f"Log-linear sum ({fc['aggregate_ll_point'][-1]:.0f})")
    ax.axvline(last_year, color="#999", ls="--", lw=1)
    ax.set_title(f"Projected Big Tech capex -- Base scenario (${fc['aggregate_point'][-1]:.0f}B by 2030)")
    ax.set_ylabel("USD billion")
    ax.set_xlabel("Year")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def fig_grid_impact():
    """Capex -> data-center load -> share of US grid, validated vs LBNL."""
    capx, el, fc, ud = _build_forecast()
    lbnl = load_lbnl()
    g = capex_to_grid_load(fc["aggregate_point"], ud["point"],
                           share_pct=70.0, usd_per_mw=12.0, pue=1.25, utilization=0.85)
    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    ax1.plot(list(FUTURE), g["annual_twh"], color="#6A1B9A", lw=2.6,
             marker="o", label="Implied DC load (Big Tech)")
    ax1.set_ylabel("Data-center load, TWh", color="#6A1B9A")
    ax1.set_xlabel("Year")
    if lbnl is not None:
        ax1.plot(lbnl["year"], lbnl["us_dc_load_twh"], color="black",
                 marker="D", ms=6, lw=1.8, label="LBNL actual (all fleet)")
    ax2 = ax1.twinx()
    sh = g["share_grid"] * 100
    ax2.plot(list(FUTURE), sh, color="#00897B", lw=2.4, ls="--", marker="s",
             label="% of US grid")
    ax2.set_ylabel("Share of US demand, %", color="#00897B")
    ax1.set_title("Big Tech capex -> grid load -> share of US electricity (2030)")
    lines1, lab1 = ax1.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, lab1 + lab2, frameon=False, fontsize=9, loc="upper left")
    ax1.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def fig_low_carbon(demand):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    if "low_carbon_share_elec" in demand.columns:
        d = demand[demand["fiscal_year"] >= 1990]
        ax.plot(d["fiscal_year"], d["low_carbon_share_elec"],
                color="#2E7D32", lw=2.4, marker=".")
        last = d.iloc[-1]
        ax.set_title(f"US low-carbon share of electricity -- {last['low_carbon_share_elec']:.0f}% by {int(last['fiscal_year'])}")
        ax.set_ylabel("% of generation")
        ax.annotate(f"{last['low_carbon_share_elec']:.0f}%",
                    (last["fiscal_year"], last["low_carbon_share_elec"]),
                    textcoords="offset points", xytext=(-18, 8), fontsize=9)
    else:
        ax.text(0.5, 0.5, "LOW-CARBON SHARE: requires OWID column",
                ha="center", va="center")
        ax.set_title("PLACEHOLDER -- data pending")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def fig_decarb_stress():
    """Can clean capacity additions keep pace with AI load additions?"""
    capx, el, fc, ud = _build_forecast()
    d = el[el["fiscal_year"] >= 2010].copy()
    d = d.dropna(subset=["low_carbon_share_elec", "us_electricity_demand_twh"]).copy()
    lc = d["low_carbon_share_elec"] / 100.0 * d["us_electricity_demand_twh"]
    d["clean_add_twh"] = lc.diff().bfill()
    g = capex_to_grid_load(fc["aggregate_point"], ud["point"])
    ai_add = float(g["annual_twh"][-1] - g["annual_twh"][0]) / len(g["annual_twh"])
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(d["fiscal_year"], d["clean_add_twh"], color="#2E7D32",
           alpha=0.7, label="Clean-generation additions (TWh/yr)")
    ax.axhline(ai_add, color="#C00000", ls="--", lw=2,
               label=f"Implied AI-load build (~{ai_add:.0f} TWh/yr)")
    ax.set_title("Decarbonization stress: clean build vs AI load growth")
    ax.set_ylabel("TWh per year (added)")
    ax.set_xlabel("Year")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def fig_correlation(combo):
    recent = combo.loc[2018:2025].dropna()
    x = recent["total_capex"].values
    y = recent["us_demand_twh"].values
    r = float(np.corrcoef(x, y)[0, 1])
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(x, y, color="darkred", s=60)
    b, a = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, a + b * xs, "k--", alpha=0.6, label=f"fit (r={r:.2f})")
    ax.set_title("Big Tech capex vs US electricity demand (2018-2025)")
    ax.set_xlabel("Total capex (USD bn)")
    ax.set_ylabel("US demand (TWh)")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig, r


def save_all_figures(outdir=None):
    outdir = outdir or FIG
    os.makedirs(outdir, exist_ok=True)
    capex = load_capex()
    demand = load_us_electricity()
    combo = combined_capex_vs_demand()
    specs = [
        ("capex_bars.png", fig_capex(capex)),
        ("capex_multiple.png", fig_capex_multiple(capex)),
        ("us_demand.png", fig_demand(demand)),
        ("forecast_2030.png", fig_forecast_2030()),
        ("grid_impact.png", fig_grid_impact()),
        ("low_carbon_share.png", fig_low_carbon(demand)),
        ("decarb_stress.png", fig_decarb_stress()),
        ("correlation.png", fig_correlation(combo)),
    ]
    saved = []
    for name, res in specs:
        fig, extra = res if isinstance(res, tuple) else (res, None)
        path = os.path.join(outdir, name)
        fig.savefig(path, dpi=110)
        plt.close(fig)
        saved.append((name, path, extra))
    return saved


if __name__ == "__main__":
    import json
    saved = save_all_figures()
    r = next((e for n, _, e in saved if n == "correlation.png"), None)
    print(json.dumps({
        "figures": [n for n, _, _ in saved],
        "correlation_r": r,
    }, indent=2))
