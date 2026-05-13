from pathlib import Path

import duckdb
import holidays
import pandas as pd

PROJECT_ROOT = Path(__file__).parent
RAW_DIR = PROJECT_ROOT / "datasets" / "data" / "raw"
OUT_DIR = PROJECT_ROOT / "datasets" / "data" / "processed"

OUT_DIR.mkdir(parents=True, exist_ok=True)

LOAD_FILE = RAW_DIR / "Load_dayahead.xlsx"
WEATHER_FILE = RAW_DIR / "weather.xlsx"

PARQUET_OUT = OUT_DIR / "features.parquet"
DUCKDB_OUT = OUT_DIR / "energy.duckdb"

def load_entsoe(path: Path) -> pd.DataFrame:
    """Parse ENTSO-E day-ahead load export → hourly UTC dataframe."""
    df = pd.read_excel(path, header=6)

    # MTU column looks like '01/01/2026 00:00 - 01/01/2026 00:15'
    # On DST days you also see '... (CET)' and '... (CEST)' markers.
    df["start_local_str"] = (
        df["MTU"]
        .str.split(" - ").str[0]
        .str.replace(r"\s*\(CES?T\)", "", regex=True)
    )
    df["start_local"] = pd.to_datetime(df["start_local_str"], format="%d/%m/%Y %H:%M")

    # Localize to Europe/Berlin (DST-aware) then convert to UTC.
    # `ambiguous='infer'`     handles fall-back (Oct 25, 2026) — duplicate hour
    # `nonexistent='shift_forward'` handles spring-forward (Mar 29, 2026) — missing hour
    df["timestamp_utc"] = (
        df["start_local"]
        .dt.tz_localize("Europe/Berlin", ambiguous="infer", nonexistent="shift_forward")
        .dt.tz_convert("UTC")
    )

    df["load_mw"] = pd.to_numeric(df["Actual Total Load (MW)"], errors="coerce")
    df["entsoe_forecast_mw"] = pd.to_numeric(
        df["Day-ahead Total Load Forecast (MW)"], errors="coerce"
    )

    # 15-min → hourly average in UTC; drop future rows where load is NaN
    hourly = (
        df.set_index("timestamp_utc")[["load_mw", "entsoe_forecast_mw"]]
        .resample("1h").mean()
        .dropna(subset=["load_mw"])
    )
    return hourly.reset_index()

CITY_LOOKUP = [
    # (lat, lon, name) — match within ±1° tolerance
    (53.55,  9.99, "hamburg"),
    (52.52, 13.40, "berlin"),
    (48.14, 11.58, "munich"),
]


def _city_from_latlon(lat: float, lon: float) -> str:
    for clat, clon, name in CITY_LOOKUP:
        if abs(lat - clat) < 1.0 and abs(lon - clon) < 1.0:
            return name
    return f"loc_{lat:.1f}_{lon:.1f}"


def load_weather(path: Path) -> pd.DataFrame:
    """Parse Open-Meteo multi-location export → wide hourly UTC dataframe."""
    raw = pd.read_excel(path, sheet_name=0, header=None)

    # Block 1: location metadata (rows 0-3)
    meta = raw.iloc[:4].dropna(axis=1, how="all").copy()
    meta.columns = meta.iloc[0]
    meta = meta.iloc[1:].reset_index(drop=True)
    city_map = {
        int(r["location_id"]): _city_from_latlon(float(r["latitude"]), float(r["longitude"]))
        for _, r in meta.iterrows()
    }

    # Block 2: time series (row 5 = header, row 6+ = data)
    ts_header = raw.iloc[5].tolist()
    ts = raw.iloc[6:].copy()
    ts.columns = ts_header
    ts = ts.dropna(subset=["location_id"]).reset_index(drop=True)

    ts["location_id"] = ts["location_id"].astype(int)
    ts["city"] = ts["location_id"].map(city_map)
    ts["timestamp_utc"] = pd.to_datetime(ts["time"]).dt.tz_localize("UTC")

    # Strip units from column names: 'temperature_2m (°C)' → 'temperature_2m'
    ts.columns = [
        c if c in ("location_id", "time", "city", "timestamp_utc") else c.split(" (")[0]
        for c in ts.columns
    ]

    # Pivot: one row per timestamp_utc, columns = variable_city
    value_cols = [
        "temperature_2m", "wind_speed_10m", "wind_speed_100m",
        "cloud_cover", "shortwave_radiation", "precipitation",
    ]
    wide = ts.pivot_table(index="timestamp_utc", columns="city", values=value_cols)
    wide.columns = [f"{var}_{city}" for var, city in wide.columns]
    return wide.reset_index()

def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add hour/dow/month in Berlin local time + German holiday flag."""
    local = df["timestamp_utc"].dt.tz_convert("Europe/Berlin")
    df["hour"] = local.dt.hour
    df["dow"] = local.dt.dayofweek
    df["month"] = local.dt.month
    df["is_weekend"] = (df["dow"] >= 5).astype(int)

    de_holidays = holidays.Germany(years=range(2024, 2028))
    df["is_holiday"] = local.dt.date.isin(de_holidays).astype(int)
    return df

def add_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-city averages — compact summary features for the model."""
    cities = [c for _, _, c in CITY_LOOKUP]
    df["temp_avg"]      = df[[f"temperature_2m_{c}"      for c in cities]].mean(axis=1)
    df["wind_avg"]      = df[[f"wind_speed_100m_{c}"     for c in cities]].mean(axis=1)
    df["radiation_avg"] = df[[f"shortwave_radiation_{c}" for c in cities]].mean(axis=1)
    df["cloud_avg"]     = df[[f"cloud_cover_{c}"         for c in cities]].mean(axis=1)
    return df

def main() -> None:
    print("Loading ENTSO-E load data…")
    load_df = load_entsoe(LOAD_FILE)
    print(f"  → {len(load_df):,} hourly rows  "
          f"({load_df['timestamp_utc'].min()} → {load_df['timestamp_utc'].max()})")

    print("Loading Open-Meteo weather data…")
    weather_df = load_weather(WEATHER_FILE)
    print(f"  → {len(weather_df):,} hourly rows  "
          f"({weather_df['timestamp_utc'].min()} → {weather_df['timestamp_utc'].max()})")

    print("Joining + feature engineering…")
    df = load_df.merge(weather_df, on="timestamp_utc", how="inner")
    df = add_calendar_features(df)
    df = add_aggregates(df)
    df = df.sort_values("timestamp_utc").reset_index(drop=True)
    print(f"  → final shape: {df.shape}")

    # Persist to both formats
    df.to_parquet(PARQUET_OUT, index=False)
    print(f"  ✓ wrote {PARQUET_OUT}")

    con = duckdb.connect(str(DUCKDB_OUT))
    con.execute("CREATE OR REPLACE TABLE features AS SELECT * FROM df")
    con.close()
    print(f"  ✓ wrote {DUCKDB_OUT} (table: features)")

    # Baseline sanity check
    mape = (
        (df["load_mw"] - df["entsoe_forecast_mw"]).abs() / df["load_mw"]
    ).mean() * 100
    print(f"\nENTSO-E day-ahead baseline MAPE on this data: {mape:.2f}%")
    print("  → this is the number your model needs to beat.")


if __name__ == "__main__":
    main()