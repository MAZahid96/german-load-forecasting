"""
Phase 2a — Train/test split + naive baselines.

Loads the cleaned hourly dataset, holds out the last 14 days as a test set,
and evaluates three baselines: lag-24h, lag-168h, and ENTSO-E's published
day-ahead forecast. The numbers we beat in Phase 2b come from here.
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).parent
DATA_PATH = PROJECT_ROOT / "datasets" / "data" / "processed" / "features.parquet"

TEST_DAYS = 14   # how many days of hold-out for evaluation

def mape(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Mean Absolute Percentage Error in percent.

    The industry-standard metric for load forecasting because it normalizes
    by demand size — a 500 MW error matters more at 3am (40 GW load) than at
    7pm (75 GW load). Skip rows where either value is NaN.
    """
    valid = y_true.notna() & y_pred.notna()
    return ((y_true[valid] - y_pred[valid]).abs() / y_true[valid]).mean() * 100


def mae(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Mean Absolute Error in MW. Easier intuition than MAPE."""
    valid = y_true.notna() & y_pred.notna()
    return (y_true[valid] - y_pred[valid]).abs().mean()

def temporal_split(df: pd.DataFrame, test_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out the last `test_days` of the timeline as a test set."""
    cutoff = df["timestamp_utc"].max() - pd.Timedelta(days=test_days)
    train = df[df["timestamp_utc"] <= cutoff].copy()
    test = df[df["timestamp_utc"] > cutoff].copy()
    return train, test

def make_baselines(df: pd.DataFrame) -> pd.DataFrame:
    """Add three baseline prediction columns to df.

    Computed on the full series so that test-set rows always have valid lags
    (the NaNs from .shift() fall at the start of the timeline, far from test).
    """
    df = df.copy()
    df["pred_persistence_24h"] = df["load_mw"].shift(24)    # yesterday, same hour
    df["pred_weekly_168h"]     = df["load_mw"].shift(168)   # 7 days ago, same hour, same DOW
    df["pred_entsoe"]          = df["entsoe_forecast_mw"]   # the published forecast
    return df

def evaluate(df: pd.DataFrame, pred_cols: list[str]) -> pd.DataFrame:
    """Compute MAPE and MAE for each prediction column."""
    rows = []
    for col in pred_cols:
        rows.append({
            "model": col.replace("pred_", ""),
            "MAPE_%": round(mape(df["load_mw"], df[col]), 2),
            "MAE_MW": round(mae(df["load_mw"], df[col]), 0),
            "n":     int((df["load_mw"].notna() & df[col].notna()).sum()),
        })
    return pd.DataFrame(rows)

def main() -> None:
    df = pd.read_parquet(DATA_PATH).sort_values("timestamp_utc").reset_index(drop=True)
    print(f"Loaded {len(df):,} rows  "
          f"({df['timestamp_utc'].min()} → {df['timestamp_utc'].max()})")

    df = make_baselines(df)
    train, test = temporal_split(df, test_days=TEST_DAYS)
    print(f"\nTrain: {len(train):,} rows  "
          f"({train['timestamp_utc'].min()} → {train['timestamp_utc'].max()})")
    print(f"Test : {len(test):,} rows  "
          f"({test['timestamp_utc'].min()} → {test['timestamp_utc'].max()})")

    pred_cols = ["pred_persistence_24h", "pred_weekly_168h", "pred_entsoe"]
    results = evaluate(test, pred_cols)

    print("\n=== Baseline performance on test set ===")
    print(results.to_string(index=False))
    print("\nTargets for the LightGBM model in Phase 2b:")
    print(f"  • Must beat:  {results.iloc[1]['MAPE_%']}% (weekly seasonal)")
    print(f"  • Headline:   {results.iloc[2]['MAPE_%']}% (ENTSO-E forecast)")


if __name__ == "__main__":
    main()