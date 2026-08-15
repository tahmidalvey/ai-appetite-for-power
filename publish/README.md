# AI's Appetite for Power — Data-Center Energy Crunch

An open, reproducible look at how Big Tech's AI infrastructure capex is
reshaping US electricity demand and grid strain.

> Pipeline: raw downloads -> tidy clean -> analysis -> charts -> dashboard.
> Built with Python (pandas, numpy, matplotlib, streamlit).

## Headline finding
- Big Tech capex (MSFT, GOOG, AMZN, META) grew **~17.9%/yr** — a ~14x jump
  from ~$28B (2010) to ~$400B+ (2025).
- US electricity demand re-accelerated from **~0.7%/yr** (long-run) to
  **~2.1%/yr** (last 5y).
- The two series correlate at **Pearson r = 0.75** (p = 0.032, 2018–2025),
  aggregate level — significant at the 5% level.

## Data sources
| Source | What | Access |
|--------|------|--------|
| SEC EDGAR `companyfacts` API | Big Tech capex (FY 10-K, exact tag per firm) | Free, no key |
| Our World in Data energy master CSV | US electricity demand, low-carbon share, carbon intensity, 1900–2025 | Free, CC-BY |
| EIA Open Data API | US retail $/kWh by sector/state | **Free key required** |
| LBNL 2024 Data Center Energy Report | US data-center load | Manual download (bot-blocked) |
| IEA Energy & AI Observatory | Global data-center demand (+17% 2025) | Free account |
| Kaggle (alistairking / naveedtaimoor) | electricity prices/consumption enrichment | Manual download |

## Reproduce
```bash
# 1) raw data already in raw/ (OWID + SEC). For EIA/LBNL/IEA/Kaggle see notes.
python notebooks/01_clean.py        # -> processed/ tidy frames
python notebooks/02_analysis.py     # -> analysis_capex_vs_demand.csv
python notebooks/04_stats.py        # -> stats_capex_vs_demand.txt
python notebooks/dashboard_core.py  # -> figures/ PNGs
streamlit run notebooks/app.py      # local interactive dashboard
```

## File map
```
raw/        OWID energy master + SEC companyfacts JSON
processed/  tidy frames (capex wide/long, us_electricity, analysis, stats)
notebooks/  01_clean, 02_analysis, 03_visualize, 04_stats, dashboard_core, app, fetch_eia
figures/    8 PNGs (3 are labeled placeholders pending EIA/LBNL/IEA)
publish/    README, Kaggle bundle, LinkedIn carousel draft
```

## Caveats
- Per-company capex↔demand correlations (n=5, 2018–2025) are exploratory,
  not individually significant. The aggregate series is the defensible result.
- SEC capex tags differ by firm; Amazon uses `PaymentsToAcquireProductiveAssets`.
- EIA/LBNL/IEA/Kaggle-derived panels are not yet merged (external auth gates).
```
