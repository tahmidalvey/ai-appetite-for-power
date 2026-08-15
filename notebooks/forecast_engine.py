"""
forecast_engine.py -- 2030 forecasting logic for "AI's Appetite for Power".

Design goals:
  * Transparent, defensible methods (no black boxes).
  * Triangulation: a parametric log-linear OLS trend + a non-parametric
    Holt damped-trend exponential smoother, averaged for a base case.
  * Scenario layer (Conservative / Base / Bull) that decelerates the
    trend toward a long-run growth rate -- because super-cycle capex
    growth cannot compound at 20-30%/yr forever.
  * Every assumption is a parameter so the dashboard can expose sliders.
  * Outputs are explicitly ILLUSTRATIVE projections, not advice.

All money in USD billions (matching processed/bigtech_capex_wide.csv).
All energy in TWh (matching processed/us_electricity.csv).
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

Z = 1.96  # ~95% normal interval for illustration


# ----------------------------------------------------------------------
# Core forecasting primitives
# ----------------------------------------------------------------------
def loglinear(years, values, future_years):
    """Fit ln(y) = a + b*x on positive observations; return point + 95% band.
    Back-transformed with bias correction (Jones, 1985)."""
    yrs = np.asarray(years, dtype=float)
    logy = np.log(np.asarray(values, dtype=float))
    n = len(yrs)
    xbar = yrs.mean()
    Sxx = np.sum((yrs - xbar) ** 2)
    model = LinearRegression().fit(yrs.reshape(-1, 1), logy)
    a, b = model.intercept_, model.coef_[0]
    resid = logy - model.predict(yrs.reshape(-1, 1))
    sigma2 = float(np.sum(resid ** 2) / max(n - 2, 1))

    out_y, out_lo, out_hi = [], [], []
    for x0 in future_years:
        mean_log = a + b * x0
        var_log = sigma2 * (1.0 + 1.0 / n + (x0 - xbar) ** 2 / Sxx)
        se_log = np.sqrt(var_log)
        point = float(np.exp(mean_log + sigma2 / 2.0))  # bias-corrected
        lo = float(np.exp(mean_log - Z * se_log))
        hi = float(np.exp(mean_log + Z * se_log))
        out_y.append(point)
        out_lo.append(lo)
        out_hi.append(hi)
    return np.array(out_y), np.array(out_lo), np.array(out_hi), (a, b, sigma2)


def holt_damped(years, values, future_years):
    """Holt's linear trend with damping (additive on the LOG series,
    back-transformed). Robust second opinion for the base case."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    yrs = np.asarray(years, dtype=float)
    logy = np.log(np.asarray(values, dtype=float))
    s = pd.Series(np.asarray(logy), index=pd.RangeIndex(len(logy)))
    last_y = int(yrs.max())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit = ExponentialSmoothing(s, trend="add", damped_trend=True,
                                       initialization_method="estimated").fit()
            h = int(round(float(np.asarray(future_years).max() - last_y))) + 1
            fcast = fit.forecast(h)
        except Exception:
            return np.full(len(future_years), float(values[-1]))
    out = []
    for x0 in future_years:
        step = int(round(float(x0) - last_y))
        if 1 <= step <= len(fcast):
            out.append(float(np.exp(fcast.iloc[step - 1])))
        else:
            out.append(float(values[-1]))
    return np.array(out)


# ----------------------------------------------------------------------
# Scenario engine
# ----------------------------------------------------------------------
# Long-run growth anchors (annual, decimal). Rationale documented in app.
SCENARIOS = {
    "Conservative": {"end_growth": 0.05},
    "Base":         {"end_growth": 0.12},
    "Bull":         {"end_growth": 0.24},
}


def decaying_growth_schedule(base_growth, end_growth, future_years):
    """Linear interpolation of the *annual* growth rate from the recent
    base rate down to a long-run end rate across the forecast horizon."""
    k = len(future_years)
    return np.linspace(base_growth, end_growth, k)


def apply_schedule(last_value, schedule):
    """Compound a starting value forward using a per-year growth schedule."""
    out = []
    v = last_value
    for g in schedule:
        v = v * (1.0 + g)
        out.append(v)
    return np.array(out)


# ----------------------------------------------------------------------
# Public API used by app.py
# ----------------------------------------------------------------------
def forecast_bigtech_capex(wide, future_years, scenario="Base", custom_end_growth=None, base_growth=None):
    """Forecast aggregate Big Tech capex ($B) 2026-2030.

    Strategy:
      * Fit each company's log-linear trend on its available history.
      * Combine the parametric point with a Holt damped-trend second opinion.
      * Apply the chosen scenario's decelerating growth schedule on top of
        the recent base growth rate, anchored at the last observed aggregate.
    """
    future_years = np.asarray(future_years, dtype=int)
    companies = [c for c in ["MSFT", "GOOG", "AMZN", "META"] if c in wide.columns]
    comp_paths = {}
    for c in companies:
        sub = wide[["year", c]].dropna()
        if len(sub) < 3:
            continue
        yrs = sub["year"].values.astype(float)
        vls = sub[c].values.astype(float)
        pt, lo, hi, (a, b, s2) = loglinear(yrs, vls, future_years)
        hd = holt_damped(yrs, vls, future_years)
        comp_paths[c] = {
            "base_growth": float(b),
            "ll_point": pt, "ll_lo": lo, "ll_hi": hi, "holt": hd,
            "last": float(vls[-1]), "last_year": int(yrs[-1]),
        }

    agg = wide[["year"] + companies].dropna().copy()
    agg["tot"] = agg[companies].sum(axis=1)
    agg_years = agg["year"].values.astype(float)
    agg_vals = agg["tot"].values.astype(float)
    last_agg = float(agg["tot"].iloc[-1])   # last complete (all-4) year
    _, _, _, (_, base_g, _) = loglinear(agg_years, agg_vals, future_years)
    if base_growth is not None:
        base_g = float(np.clip(base_growth, 0.05, 0.40))
    else:
        base_g = float(np.clip(base_g, 0.05, 0.40))

    if scenario == "Custom" and custom_end_growth is not None:
        end_g = float(custom_end_growth)
    else:
        end_g = SCENARIOS[scenario]["end_growth"]
    schedule = decaying_growth_schedule(base_g, end_g, future_years)
    agg_point = apply_schedule(last_agg, schedule)

    agg_ll, agg_lo, agg_hi, _ = loglinear(agg_years, agg_vals, future_years)
    spread = (agg_hi - agg_lo) / np.clip(agg_ll, 1e-6, None)
    agg_lo_s = agg_point * (1 - spread * 0.8)
    agg_hi_s = agg_point * (1 + spread * 0.8)

    # Method triangulation: independent per-company point paths, summed.
    if comp_paths:
        agg_ll_point = np.sum([cp["ll_point"] for cp in comp_paths.values()], axis=0)
        agg_holt_point = np.sum([cp["holt"] for cp in comp_paths.values()], axis=0)
    else:
        agg_ll_point = agg_point
        agg_holt_point = agg_point

    return {
        "future_years": future_years,
        "scenario": scenario,
        "base_growth": base_g,
        "end_growth": end_g,
        "schedule": schedule,
        "aggregate_point": agg_point,
        "aggregate_lo": agg_lo_s,
        "aggregate_hi": agg_hi_s,
        "aggregate_ll_point": agg_ll_point,
        "aggregate_holt_point": agg_holt_point,
        "companies": comp_paths,
        "last_agg": last_agg,
    }


def project_us_demand(el, future_years, baseline_growth=0.015):
    """Baseline US electricity demand (TWh). Log-linear trend on the recent
    era (2010-2025), floored at the supplied baseline_growth."""
    future_years = np.asarray(future_years, dtype=int)
    d = el.dropna(subset=["electricity_demand"]).copy()
    d = d[d["year"] >= 2010]
    yrs = d["year"].values.astype(float)
    vals = d["electricity_demand"].values.astype(float)
    pt, lo, hi, (a, b, s2) = loglinear(yrs, vals, future_years)
    last = float(vals[-1])
    floored = apply_schedule(last, np.full(len(future_years), baseline_growth))
    pt = np.maximum(pt, floored)
    return {
        "future_years": future_years,
        "point": pt, "lo": lo, "hi": hi,
        "last": last, "last_year": int(yrs[-1]),
        "trend_growth": float(b),
    }


def capex_to_grid_load(agg_capex, us_demand, share_pct=70.0,
                       usd_per_mw=12.0, pue=1.25, utilization=0.85):
    """Convert Big Tech capex ($B) into implied annual data-center load (TWh)
    and its share of US demand.

    Chain (all transparent levers):
      1. share_pct of capex funds the power-bearing AI build-out.
      2. usd_per_mw = total $ spent per MW of delivered capacity.
      3. PUE inflates IT load to facility load.
      4. Annual energy (TWh) = cap_MW * 8760h * utilization * PUE / 1e6.
      5. Share of US grid = load / (us_demand + load).
    """
    share = share_pct / 100.0
    capex_power = agg_capex * share
    cap_mw = capex_power * 1000.0 / usd_per_mw
    annual_twh = cap_mw * 8760.0 * utilization * pue / 1e6
    share_grid = annual_twh / (us_demand + annual_twh)
    return {
        "share_pct": share_pct, "usd_per_mw": usd_per_mw, "pue": pue,
        "utilization": utilization,
        "capex_power": capex_power, "cap_mw": cap_mw,
        "annual_twh": annual_twh, "share_grid": share_grid,
    }
