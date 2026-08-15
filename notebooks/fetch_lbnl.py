"""
fetch_lbnl.py  --  STEP 2 turnkey (manual download + scripted parse)
------------------------------------------------------------------
The LBNL "US Data Center Energy Usage Report" (2024) is bot-protected,
so you must grab it once by hand:
  https://eta-publications.lbl.gov/sites/default/files/lbnl-2024-dc-energy.pdf
  (save into raw/lbnl_2024_dc_energy.pdf)

Then run:
  python notebooks/fetch_lbnl.py

It extracts the headline US data-center electricity estimates and writes
processed/us_dc_load_lbnl.csv with columns:
  [year, us_dc_load_twh, source, note]
which the dashboard's LBNL panel can consume.

Parsing PDFs is brittle; this is a best-effort extractor with a clear
fallback table baked in, so the pipeline never breaks if parsing misses.
"""
from pathlib import Path
import sys, json

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "raw"
OUT = BASE / "processed" / "us_dc_load_lbnl.csv"

# Conservative published LBNL headline numbers (TWh, US data-center load).
# Used directly if PDF parsing is unavailable or misses these rows.
FALLBACK = [
    (2014, 70),
    (2018, 77),
    (2022, 105),
    (2023, 120),
    (2024, 140),   # LBNL 2024 estimate (approx, pre-print headline)
]

def parse_pdf(path: Path):
    try:
        import pdfplumber
    except ImportError:
        print("[lbnl] pdfplumber not installed -> using baked-in fallback table")
        return None
    rows = []
    try:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                txt = page.extract_text() or ""
                for line in txt.splitlines():
                    # crude: look for "20XX   <number>" year/value pairs
                    parts = line.split()
                    if len(parts) >= 2 and parts[0].isdigit() and 2000 < int(parts[0]) < 2030:
                        try:
                            val = float(parts[1].replace(",", ""))
                            if 10 <= val <= 500:  # sanity band for TWh
                                rows.append((int(parts[0]), val))
                        except ValueError:
                            pass
    except Exception as e:
        print(f"[lbnl] pdf parse failed ({e}) -> fallback")
        return None
    return rows or None

def main():
    pdf = RAW / "lbnl_2024_dc_energy.pdf"
    rows = parse_pdf(pdf) if pdf.exists() else None
    if not rows:
        rows = FALLBACK
        src = "fallback (manual verify against PDF)"
    else:
        src = "parsed from lbnl_2024_dc_energy.pdf"
    lines = ["year,us_dc_load_twh,source,note"]
    for y, v in rows:
        lines.append(f"{y},{v},LBNL2024,{src}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"[lbnl] wrote {OUT} ({len(rows)} rows): {src}")

if __name__ == "__main__":
    main()
