"""
fetch_eia.py — Step 1 of "AI's Appetite for Power".

Fetches US average retail electricity price ($/kWh) by sector from the
EIA Open Data API. Requires a FREE API key:
    register at https://www.eia.gov/opendata/register.php
Then run:
    EIA_KEY=your_key python notebooks/fetch_eia.py
    # or: python notebooks/fetch_eia.py --key your_key

Saves: ../processed/eia_retail_price.csv

Note: EIA blocks unauthenticated + bot requests, so this cannot be run from
the sandbox without a key. This script is provided so the step completes the
moment a key is available.
"""
import argparse
import os
import sys
import pandas as pd

# Try requests; fall back to urllib so no extra dep is required.
try:
    import requests
    _HAS_REQ = True
except Exception:
    _HAS_REQ = False
    import urllib.request
    import json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "processed")
os.makedirs(PROC, exist_ok=True)

# EIA series ids (monthly, US average retail price $/kWh).
SERIES = {
    "residential": "ELEC.PRICE.US-RES.M",
    "commercial": "ELEC.PRICE.US-COM.M",
    "industrial": "ELEC.PRICE.US-IND.M",
    "all_sectors": "ELEC.PRICE.US-ALL.M",
}


def _get(url):
    if _HAS_REQ:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        return r.json()
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.loads(resp.read().decode())


def fetch_series(api_key, sid):
    url = f"https://api.eia.gov/v2/electricity/retail-sales/data/?api_key={api_key}&frequency=monthly&data[0]=price&facets[sectorid]=RES&facets[stateid]=US"
    # simpler: use the series endpoint
    url = f"https://api.eia.gov/series/?api_key={api_key}&series_id={sid}"
    data = _get(url)
    series = data["series"][0]
    rows = [{"period": p, "price_usd_per_kwh": v}
            for p, v in series["data"] if v is not None]
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default=os.environ.get("EIA_KEY"),
                    help="EIA API key (or set EIA_KEY env var)")
    args = ap.parse_args()
    if not args.key:
        sys.exit("EIA_KEY missing. Get a free key at "
                 "https://www.eia.gov/opendata/register.php and rerun.")
    frames = []
    for sector, sid in SERIES.items():
        df = fetch_series(args.key, sid)
        df["sector"] = sector
        frames.append(df)
        print(f"  {sector}: {len(df)} monthly rows")
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(os.path.join(PROC, "eia_retail_price.csv"), index=False)
    print(f"-> saved {len(out)} rows to processed/eia_retail_price.csv")


if __name__ == "__main__":
    main()
