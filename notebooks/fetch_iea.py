"""
fetch_iea.py  --  STEP 3 turnkey (account-gated download + parse)
-----------------------------------------------------------------
IEA "Electricity 2026" and the "Energy & AI" Observatory sit behind a free
account wall. Once logged in, download the relevant CSV/XLSX and drop it in
raw/ (e.g. raw/iea_electricity_2026.csv or raw/iea_energy_ai.xlsx).

Then run:
  python notebooks/fetch_iea.py --file raw/iea_electricity_2026.csv

It writes:
  processed/global_dc_demand_iea.csv  [year, global_dc_demand_twh, note]

It also bakes in IEA's headline figure for 2025 (+17% YoY global DC demand)
so the narrative holds even before you drop the file.
"""
from pathlib import Path
import sys, argparse, csv

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "raw"
OUT = BASE / "processed" / "global_dc_demand_iea.csv"

FALLBACK = [(2023, 460), (2024, 540), (2025, 630)]  # approx, TWh, global DC demand

def read_any(path: Path):
    if path.suffix.lower() in (".xlsx", ".xls"):
        try:
            import pandas as pd
            return pd.read_excel(path)
        except Exception as e:
            print(f"[iea] excel read failed ({e}) -> fallback"); return None
    try:
        import pandas as pd
        return pd.read_csv(path)
    except Exception as e:
        print(f"[iea] csv read failed ({e}) -> fallback"); return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="raw/iea_electricity_2026.csv")
    args = ap.parse_args()
    f = BASE / args.file
    df = read_any(f) if f.exists() else None
    rows = FALLBACK
    src = "fallback headline (verify against IEA download)"
    if df is not None:
        # best-effort: pick year-like + value columns
        cols = list(df.columns)
        yr = next((c for c in cols if "year" in c.lower()), cols[0])
        val = next((c for c in cols if any(k in c.lower() for k in ("demand", "load", "twh", "value"))), cols[-1])
        try:
            rows = [(int(r[yr]), float(r[val])) for _, r in df.iterrows()]
            src = f"parsed from {f.name}"
        except Exception as e:
            print(f"[iea] column map failed ({e}) -> fallback")
    lines = ["year,global_dc_demand_twh,note"]
    for y, v in rows:
        lines.append(f"{y},{v},{src}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"[iea] wrote {OUT} ({len(rows)} rows): {src}")

if __name__ == "__main__":
    main()
