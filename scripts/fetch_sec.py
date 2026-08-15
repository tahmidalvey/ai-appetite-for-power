"""
fetch_sec.py  -- regenerate raw/ SEC companyfacts + OWID energy master
No API key required (SEC EDGAR + Our World in Data are both public).

Usage:
    python scripts/fetch_sec.py            # downloads MSFT GOOG AMZN META + OWID
    python scripts/fetch_sec.py --no-owid  # SEC only
    python scripts/fetch_sec.py --tickers AMZN NVDA

Writes:
    raw/sec_*.json                 (SEC companyfacts, one per ticker)
    raw/owid_energy_master.csv    (direct from OWID, CC-BY)
"""
import argparse
import os
import sys
import time
import json

import pandas as pd

try:
    import requests
except ImportError:
    sys.exit("requests is required: pip install requests")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "raw")
os.makedirs(RAW, exist_ok=True)

# CIK must be zero-padded to 10 digits. Ticker -> CIK (verified via SEC).
COMPANY = {
    "MSFT": "0000789019",
    "GOOG": "0001652044",
    "AMZN": "0001018724",
    "META": "0001326801",
}

# SEC requires a descriptive User-Agent (name + contact email).
USER_AGENT = os.environ.get("SEC_USER_AGENT",
                            "AI-Energy-Crunch-Research (contact: [email protected])")

# OWID energy master (CC-BY). Regenerated so we never commit a 9MB binary CSV.
OWID_URL = "https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv"


def fetch_sec(ticker: str) -> None:
    cik = COMPANY[ticker]
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    print(f"[SEC] {ticker} -> {url}")
    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)
    r.raise_for_status()
    out = os.path.join(RAW, f"sec_{ticker.lower()}.json")
    with open(out, "w") as f:
        f.write(r.text)
    print(f"      wrote {out}  ({len(r.text)/1e6:.1f} MB)")


def fetch_owid() -> None:
    print(f"[OWID] -> {OWID_URL}")
    df = pd.read_csv(OWID_URL)
    out = os.path.join(RAW, "owid_energy_master.csv")
    df.to_csv(out, index=False)
    print(f"      wrote {out}  ({len(df):,} rows, {len(df.columns)} cols)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="*", default=list(COMPANY.keys()),
                    help="tickers to fetch from SEC (default: all four)")
    ap.add_argument("--no-owid", action="store_true", help="skip the OWID download")
    args = ap.parse_args()

    for t in args.tickers:
        t = t.upper()
        if t not in COMPANY:
            print(f"  ! unknown ticker {t}, skipping")
            continue
        try:
            fetch_sec(t)
            time.sleep(0.2)  # stay well under SEC's 10 req/s fair-access limit
        except Exception as e:
            print(f"  ! {t} failed: {e}")

    if not args.no_owid:
        try:
            fetch_owid()
        except Exception as e:
            print(f"  ! OWID failed: {e}")


if __name__ == "__main__":
    main()
