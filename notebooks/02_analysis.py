"""
02_analysis.py  -- AI's Appetite for Power project
Analysis with data ALREADY on disk (OWID US electricity + SEC Big Tech capex).
Steps that still need external pulls (EIA key, LBNL/IEA/Kaggle) are stubbed with
TODO markers and skipped gracefully.

Builds:
  A) US electricity demand growth 2000-2025 (OWID)
  B) Big Tech AI capex climb 2018-2025 (SEC)  -> the "money for electrons" driver
  C) Correlation of combined capex vs US electricity demand + intensity (SEC x OWID)
  D) crude DC-load proxy = scale capex by implied MWh (placeholder, clearly labelled)
Outputs -> ../processed/analysis_*.csv
"""
import csv, json, os, statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "processed")
RAW = os.path.join(ROOT, "raw")

def read_csv(name):
    with open(os.path.join(PROC, name), newline="") as f:
        return list(csv.DictReader(f))

us = read_csv("us_electricity.csv")
capex = read_csv("bigtech_capex_long.csv")

def fnum(x):
    try: return float(x)
    except: return None

# ---------------------------------------------------------------------------
# A) US electricity demand growth
# ---------------------------------------------------------------------------
us_years = {int(r["year"]): fnum(r["electricity_demand"]) for r in us}
y0, y1 = 2000, 2025
d0, d1 = us_years[y0], us_years[y1]
print(f"[A] US electricity demand {y0}: {d0:.0f} TWh  ->  {y1}: {d1:.0f} TWh")
print(f"    growth {d1-d0:.0f} TWh (+{(d1/d0-1)*100:.1f}%) over 25y; CAGR {((d1/d0)**(1/(y1-y0))-1)*100:.2f}%/yr")
# recent 5y acceleration
d20 = us_years[2020]
print(f"    recent 5y (2020-25): +{(d1/d20-1)*100:.1f}%  (CAGR {((d1/d20)**(1/5)-1)*100:.2f}%/yr)")

# ---------------------------------------------------------------------------
# B) Big Tech AI capex climb (SEC)
# ---------------------------------------------------------------------------
by_year = {}
for r in capex:
    y = int(r["fiscal_year"])
    by_year.setdefault(y, 0.0)
    by_year[y] += fnum(r["capex_usd"]) / 1e9  # $B
years = sorted(by_year)
c0, c1 = years[0], years[-1]
print(f"\n[B] Combined Big Tech capex {c0}: ${by_year[c0]:.1f}B  ->  {c1}: ${by_year[c1]:.1f}B")
print(f"    x{by_year[c1]/by_year[c0]:.1f} over {c1-c0}y; CAGR {((by_year[c1]/by_year[c0])**(1/(c1-c0))-1)*100:.1f}%/yr")
# AI-era subset 2018-2025 where all 4 covered (AMZN starts 2018)
ai_years = [y for y in years if y >= 2018]
print(f"    AI-era (2018-{ai_years[-1]}): ${by_year[2018]:.0f}B -> ${by_year[ai_years[-1]]:.0f}B")

# ---------------------------------------------------------------------------
# C) Correlate combined capex vs US electricity demand / intensity (2018+)
# ---------------------------------------------------------------------------
def pearson(xs, ys):
    n=len(xs); mx=sum(xs)/n; my=sum(ys)/n
    cov=sum((x-mx)*(y-my) for x,y in zip(xs,ys))
    sx=sum((x-mx)**2 for x in xs)**.5; sy=sum((y-my)**2 for y in ys)**.5
    return cov/(sx*sy)

common = [y for y in ai_years if y in us_years]
cap_series = [by_year[y] for y in common]
dem_series = [us_years[y] for y in common]
print(f"\n[C] Capex vs US electricity demand, {common[0]}-{common[-1]} (n={len(common)}):")
print(f"    Pearson r = {pearson(cap_series, dem_series):.3f}")
# intensity (gCO2/kWh) as a 'grid strain' proxy lower=cleaner
inten = [fnum(next(r['carbon_intensity_elec'] for r in us if int(r['year'])==y)) for y in common]
inten = [i for i in inten if i]
print(f"    US carbon intensity {common[0]}: {inten[0]:.0f} gCO2/kWh -> {common[-1]}: {inten[-1]:.0f} gCO2/kWh (grid getting cleaner)")
lcs = [fnum(next(r['low_carbon_share_elec'] for r in us if int(r['year'])==y)) for y in common]
print(f"    low-carbon share of electricity: {lcs[0]:.1f}% -> {lcs[-1]:.1f}%")

# ---------------------------------------------------------------------------
# D) Placeholder DC-load proxy (clearly labelled, NOT official LBNL)
#    Assumes DC capex converts to added load at a rough PUE*intensity rate.
#    Swapped for LBNL actuals once item 2 lands.
# ---------------------------------------------------------------------------
print("\n[D] PLACEHOLDER DC-load proxy -- NOT official; replace with LBNL when item 2 done.")
KWH_PER_DOLLAR = 0.0  # unknown until LBNL; left as 0 to mark as stub
print("    (stub) scale combined capex -> extra data-center MWh once LBNL factor available")

# ---------------------------------------------------------------------------
# Save tidy analysis outputs
# ---------------------------------------------------------------------------
with open(os.path.join(PROC, "analysis_capex_vs_demand.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["year", "combined_capex_billion_usd", "us_electricity_demand_twh", "us_carbon_intensity_gco2_kwh", "us_low_carbon_share_pct"])
    for y in common:
        dem = us_years[y]
        ci = next((r for r in us if int(r["year"]) == y), {}).get("carbon_intensity_elec")
        lc = next((r for r in us if int(r["year"]) == y), {}).get("low_carbon_share_elec")
        w.writerow([y, round(by_year[y], 2), dem, ci, lc])
print("\nSaved processed/analysis_capex_vs_demand.csv")
print("DONE analysis (partial). Items 1,2,3,4 inputs still needed for full EIA x LBNL layers.")
