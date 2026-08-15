"""
dashboard_core.py — pure, runtime-agnostic data + figure logic for the
"AI's Appetite for Power" dashboard.

No `import streamlit` here on purpose: every function is a plain Python
function that returns a pandas DataFrame or a matplotlib Figure, so it can be
unit-tested without booting the Streamlit server (which this sandbox cannot
keep alive for probing). app.py is a thin streamlit wrapper around these.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- paths ----------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT = os.path.dirname(_HERE)
RAW = os.path.join(_PROJECT, "raw")
PROC = os.path.join(_PROJECT, "processed")
FIG = os.path.join(_PROJECT, "figures")

TICKERS = ["MSFT", "GOOG", "AMZN", "META"]


# ---- data loaders ---------------------------------------------------------
def load_capex(path=None):
    # cleaner writes bigtech_capex_wide.csv: fiscal_year + per-ticker $B cols
    path = path or os.path.join(PROC, "bigtech_capex_wide.csv")
    return pd.read_csv(path)


def load_us_electricity(path=None):
    path = path or os.path.join(PROC, "us_electricity.csv")
    df = pd.read_csv(path)
    df = df.rename(columns={"year": "fiscal_year",
                            "electricity_demand": "us_electricity_demand_twh"})
    return df


def load_clean_combined(path=None):
    path = path or os.path.join(PROC, "clean_combined.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    # build on the fly if cleaner hasn't emitted it
    capex = load_capex()
    demand = load_us_electricity()
    g = capex.merge(demand, on="fiscal_year", how="left")
    if "electricity_demand" in g.columns:
        g = g.rename(columns={"electricity_demand": "us_electricity_demand_twh"})
    g["total_capex"] = g[TICKERS].sum(axis=1)
    return g


# ---- per-ticker share series ----------------------------------------------
def ticker_share(combined=None, ticker="MSFT"):
    combined = combined if combined is not None else load_clean_combined()
    yearly = combined[[ "fiscal_year" ] + TICKERS].groupby("fiscal_year")[TICKERS].sum()
    yearly = yearly / yearly.sum(axis=1)
    s = yearly[ticker].dropna()
    return pd.DataFrame({"year": s.index, "share": s.values})


def combined_capex_vs_demand(combined=None):
    combined = combined if combined is not None else load_clean_combined()
    g = combined.groupby("fiscal_year").agg(
        total_capex=("total_capex", "sum"),
        us_demand_twh=("us_electricity_demand_twh", "first"),
    )
    return g.dropna()


# ---- figures --------------------------------------------------------------
def fig_capex(capex):
    yearly = capex.groupby("fiscal_year")[TICKERS].sum()
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(yearly.index, yearly["MSFT"], label="Microsoft")
    ax.bar(yearly.index, yearly["GOOG"], bottom=yearly["MSFT"], label="Alphabet")
    ax.bar(yearly.index, yearly["AMZN"],
           bottom=yearly["MSFT"] + yearly["GOOG"], label="Amazon")
    ax.bar(yearly.index, yearly["META"],
           bottom=yearly["MSFT"] + yearly["GOOG"] + yearly["AMZN"],
           label="Meta")
    ax.set_yscale("log")
    ax.set_title("Big Tech capital expenditure, 2009-2026 (FY, stacked, log scale)")
    ax.set_ylabel("Capex (USD bn)")
    ax.set_xlabel("Fiscal year")
    ax.legend()
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    return fig


def fig_capex_multiple(capex):
    yearly = capex.groupby("fiscal_year")[TICKERS].sum()
    base = yearly.iloc[0]
    mult = yearly / base
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for t in TICKERS:
        ax.plot(mult.index, mult[t], marker="o", label=t)
    ax.set_title("Big Tech capex growth multiple vs 2009 baseline")
    ax.set_ylabel("x times 2009 level")
    ax.set_xlabel("Fiscal year")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def fig_demand(demand):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(demand["fiscal_year"], demand["us_electricity_demand_twh"],
            color="black", marker="o")
    ax.set_title("US electricity demand (TWh) — re-accelerating since ~2018")
    ax.set_ylabel("TWh")
    ax.set_xlabel("Year")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def fig_combo(combo):
    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    ax1.bar(combo.index, combo["total_capex"], color="steelblue",
            alpha=0.7, label="Big Tech capex (L)")
    ax1.set_ylabel("Capex (USD bn)")
    ax2 = ax1.twinx()
    ax2.plot(combo.index, combo["us_demand_twh"], color="darkred",
             marker="o", label="US demand (R)")
    ax2.set_ylabel("Demand (TWh)")
    ax1.set_xlabel("Year")
    ax1.set_title("Big Tech capex vs US electricity demand")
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


def fig_low_carbon(demand):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    if "low_carbon_share_elec" in demand.columns:
        ax.plot(demand["fiscal_year"], demand["low_carbon_share_elec"],
                color="green", marker="o")
        ax.set_title("US low-carbon share of electricity (%)")
        ax.set_ylabel("%")
    else:
        ax.text(0.5, 0.5, "LOW-CARBON SHARE: requires OWID column (see raw/owid_energy_master.csv)",
                ha="center", va="center")
        ax.set_title("PLACEHOLDER — data pending")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def fig_price_stub():
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.text(0.5, 0.5,
            "RETAIL PRICE TREND: BLOCKED — needs EIA API key (Step 1)\n"
            "see notebooks/fetch_eia.py once you have a free key",
            ha="center", va="center", fontsize=12)
    ax.set_title("PLACEHOLDER — EIA retail $/kWh (not yet downloaded)")
    ax.axis("off")
    fig.tight_layout()
    return fig


def fig_load_stub():
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.text(0.5, 0.5,
            "DATA-CENTER LOAD: BLOCKED — needs LBNL 2024 report (Step 2)\n"
            "manual download: LBNL data-center electricity use report",
            ha="center", va="center", fontsize=12)
    ax.set_title("PLACEHOLDER — US data-center electricity load (not yet downloaded)")
    ax.axis("off")
    fig.tight_layout()
    return fig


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
        ("capex_vs_demand.png", fig_combo(combo)),
        ("correlation.png", fig_correlation(combo)),
        ("low_carbon_share.png", fig_low_carbon(demand)),
        ("price_stub.png", fig_price_stub()),
        ("load_stub.png", fig_load_stub()),
    ]
    saved = []
    for name, res in specs:
        if isinstance(res, tuple):
            fig, extra = res
        else:
            fig, extra = res, None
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
