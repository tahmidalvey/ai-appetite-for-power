"""
01_clean.py  -- AI's Appetite for Power project
Tidy the raw downloads into analysis-ready frames:
  - Big Tech AI-infra capex (from SEC EDGAR companyfacts JSON, FY 10-K only)
  - US electricity demand / low-carbon mix (from OWID energy master)

Outputs go to ../processed/

NOTE on capex tags (SEC us-gaap): firms label capex differently.
  MSFT/GOOG/META report "PaymentsToAcquirePropertyPlantAndEquipment".
  AMZN reports "PaymentsToAcquireProductiveAssets" (covers the AI-era ramp
  2018-2025; its PaymentsToAcquirePPE tag only goes to 2016 and
  PropertyPlantAndEquipmentAdditions stops at 2022). We pick the best tag
  per ticker, with a documented fallback list.
"""
import csv, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "raw")
PROC = os.path.join(ROOT, "processed")
os.makedirs(PROC, exist_ok=True)

# Best-fit capex tag per ticker.
SEC_FILES = {
    "MSFT": ("sec_msft.json", "PaymentsToAcquirePropertyPlantAndEquipment"),
    "GOOG": ("sec_goog.json", "PaymentsToAcquirePropertyPlantAndEquipment"),
    "AMZN": ("sec_amzn.json", "PaymentsToAcquireProductiveAssets"),
    "META": ("sec_meta.json", "PaymentsToAcquirePropertyPlantAndEquipment"),
}
FALLBACK_TAGS = [
    "PaymentsToAcquirePropertyPlantAndEquipment",
    "PropertyPlantAndEquipmentAdditions",
    "PaymentsToAcquireProductiveAssets",
]


def pick_tag(cf, preferred):
    tag = preferred if preferred in cf else None
    if tag is None:
        tag = next((t for t in FALLBACK_TAGS if t in cf), None)
    return tag


def fy_values(cf, tag):
    """Return {fiscal_year: capex_usd} using FY 10-K rows, earliest accn wins."""
    out = {}
    for u in cf[tag]["units"]["USD"]:
        if u.get("fp") == "FY" and u.get("form") == "10-K":
            fy = u["fy"]; accn = u["accn"]
            if fy not in out or accn < out[fy][1]:
                out[fy] = (u["val"], accn)
    return {y: v[0] for y, v in out.items()}


# ---------------------------------------------------------------------------
# 1) SEC -> Big Tech capex by fiscal year
# ---------------------------------------------------------------------------
rows = []
for ticker, (fn, preferred) in SEC_FILES.items():
    d = json.load(open(os.path.join(RAW, fn)))
    cf = d["facts"]["us-gaap"]
    tag = pick_tag(cf, preferred)
    if tag is None:
        print(f"  ! {ticker}: no capex tag, skipping")
        continue
    vals = fy_values(cf, tag)
    for fy, val in sorted(vals.items()):
        rows.append({
            "ticker": ticker,
            "company": d["entityName"],
            "fiscal_year": fy,
            "capex_usd": val,
            "capex_source_tag": tag,
        })
    print(f"  {ticker}: tag '{tag}', {len(vals)} FY rows, range {min(vals)}-{max(vals)}")

with open(os.path.join(PROC, "bigtech_capex_long.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["ticker", "company", "fiscal_year", "capex_usd", "capex_source_tag"])
    w.writeheader(); w.writerows(rows)

years = sorted({r["fiscal_year"] for r in rows})
tickers = list(SEC_FILES)
wide = {y: {"fiscal_year": y} for y in years}
for r in rows:
    wide[r["fiscal_year"]][r["ticker"]] = round(r["capex_usd"] / 1e9, 3)  # $B
with open(os.path.join(PROC, "bigtech_capex_wide.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["fiscal_year"] + tickers)
    w.writeheader()
    for y in years:
        w.writerow(wide[y])
print(f"  -> {len(rows)} long capex rows across {len(tickers)} firms; saved long + wide CSVs")

# ---------------------------------------------------------------------------
# 2) OWID -> US electricity series (subset, tidy)
# ---------------------------------------------------------------------------
cols = ["country", "year", "iso_code", "population", "gdp",
        "electricity_demand", "electricity_generation", "electricity_demand_per_capita",
        "low_carbon_share_elec", "carbon_intensity_elec", "renewables_electricity",
        "fossil_electricity", "nuclear_electricity", "solar_electricity", "wind_electricity"]
us = []
with open(os.path.join(RAW, "owid_energy_master.csv"), newline="", encoding="utf-8") as f:
    r = csv.DictReader(f)
    for row in r:
        if row["country"] == "United States":
            us.append({c: (row[c] if row[c] not in ("", "None") else None) for c in cols})
us.sort(key=lambda x: int(x["year"]))
with open(os.path.join(PROC, "us_electricity.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(us)
print(f"  -> US electricity: {len(us)} years ({us[0]['year']}-{us[-1]['year']}), saved us_electricity.csv")
print("DONE cleaning.")
