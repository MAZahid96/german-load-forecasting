# German Electricity Load Forecasting

End-to-end MLOps project: forecasting day-ahead hourly electricity load for the
German (DE-LU) bidding zone using gradient-boosted trees on lag features and
historical weather. Goal: beat ENTSO-E's published day-ahead forecast.

## Status

🚧 Work in progress. Following a phased build:

- [x] Phase 0 — Repo + tooling
- [x] Phase 1 — Data ingestion + cleaning (`build_dataset.py`)
- [x] Phase 2a — Naive baselines (`02_baselines.py`)
- [x] Phase 2b — LightGBM model (`03_train_lgbm.py`)
- [ ] Phase 3 — FastAPI serving + Docker
- [ ] Phase 4 — Monitoring with Evidently
- [ ] Phase 5 — Automated retraining via GitHub Actions
- [ ] Phase 6 — Data versioning with DVC, deployment

## Current results

| Model                       | Test MAPE | Test MAE (MW) |
| --------------------------- | --------- | ------------- |
| Persistence (lag-24h)       | 9.07%     | 4,440         |
| Weekly seasonal (lag-168h)  | 7.05%     | 3,448         |
| ENTSO-E day-ahead forecast  | 5.06%     | 2,426         |
| **LightGBM (this project)** | **4.28%** | **2,063**     |

Test window: last 14 days of available data (2026-04-29 → 2026-05-13), hourly
resolution, 336 predictions.

## Data sources

- **Load**: ENTSO-E Transparency Platform, DE-LU bidding zone, day-ahead total
  load + actual total load (15-min resolution, resampled to hourly UTC).
  https://transparency.entsoe.eu/
- **Weather**: Open-Meteo Historical Weather API (ERA5 reanalysis) for Berlin,
  Hamburg, and Munich. https://open-meteo.com/en/docs/historical-weather-api

Raw files are not committed; see scripts to download and place them under
`datasets/data/raw/`.

## How to run

```bash
pip install pandas openpyxl duckdb holidays pyarrow matplotlib lightgbm joblib

python build_dataset.py    # raw XLSX → features.parquet + energy.duckdb
python 02_baselines.py     # baseline metrics
python 03_train_lgbm.py    # train LightGBM, save model + plots
```

## Tech stack

Python · pandas · DuckDB · LightGBM · matplotlib · (FastAPI · Docker ·
Evidently · GitHub Actions · DVC — coming soon)
