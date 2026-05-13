"""
Phase 2b — LightGBM with lag and rolling features.

Trains a gradient-boosted regressor to predict hourly electricity load.
Uses lag features starting at t-24h to match the day-ahead forecast
horizon (we predict load(t) using only data available 24h earlier).

Holdout: last 14 days as test, prior 14 days as validation for early stopping.
"""

from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).parent
DATA_PATH = PROJECT_ROOT / "datasets" / "data" / "processed" / "features.parquet"
MODEL_DIR = PROJECT_ROOT / "datasets" / "models"
PLOT_DIR = PROJECT_ROOT / "datasets" / "plots"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "load_mw"
TEST_DAYS = 14
VAL_DAYS = 14
MIN_HORIZON_H = 24  # we never use a lag closer than 24h to "now"
def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Lag features — load values from various points in the past.

    Why these specific lags:
      24h  → same hour yesterday (daily pattern)
      25h  → one hour off, smooths noise around 24h
      48h  → two days ago
      72h  → three days ago
      168h → same hour last week (CRUCIAL — captures weekday vs weekend)
      336h → same hour two weeks ago (robustness to one-off weeks)
    """
    df = df.copy()
    for lag in [24, 25, 48, 72, 168, 336]:
        df[f"lag_{lag}h"] = df[TARGET].shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling stats computed on the 24h-lagged series — forecast-time safe.

    `shift(24)` first means the rolling window only sees data ≥24h old, so
    we're never peeking at unobserved future load.
    """
    df = df.copy()
    base = df[TARGET].shift(MIN_HORIZON_H)
    for window in [24, 168]:
        df[f"roll_mean_{window}h"] = base.rolling(window).mean()
        df[f"roll_std_{window}h"]  = base.rolling(window).std()
    return df


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    """All numeric columns the model sees — target and metadata excluded."""
    drop = {TARGET, "entsoe_forecast_mw", "timestamp_utc"}
    return [c for c in df.columns if c not in drop]
def mape(y_true, y_pred):
    return ((y_true - y_pred).abs() / y_true).mean() * 100

def mae(y_true, y_pred):
    return (y_true - y_pred).abs().mean()
def main() -> None:
    print("Loading data…")
    df = pd.read_parquet(DATA_PATH).sort_values("timestamp_utc").reset_index(drop=True)

    print("Engineering features…")
    df = add_lag_features(df)
    df = add_rolling_features(df)

    lag_cols = [c for c in df.columns if c.startswith(("lag_", "roll_"))]
    df = df.dropna(subset=lag_cols).reset_index(drop=True)
    print(f"  → {len(df):,} rows after dropping lag-warmup NaNs")

    # 3-way temporal split
    test_cut = df["timestamp_utc"].max() - pd.Timedelta(days=TEST_DAYS)
    val_cut  = test_cut - pd.Timedelta(days=VAL_DAYS)
    train = df[df["timestamp_utc"] <= val_cut].copy()
    val   = df[(df["timestamp_utc"] > val_cut) & (df["timestamp_utc"] <= test_cut)].copy()
    test  = df[df["timestamp_utc"] > test_cut].copy()
    print(f"  Train: {len(train):,} rows  Val: {len(val):,}  Test: {len(test):,}")

    feat_cols = get_feature_cols(df)
    print(f"  → {len(feat_cols)} features")

    print("\nTraining LightGBM…")
    model = lgb.LGBMRegressor(
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=20,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=5,
        random_state=42,
        verbose=-1,
    )
    model.fit(
        train[feat_cols], train[TARGET],
        eval_set=[(val[feat_cols], val[TARGET])],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)],
    )
    print(f"  → best iteration: {model.best_iteration_}")
    test["pred_lgbm"] = model.predict(test[feat_cols])

    print("\n=== Test set performance ===")
    print(f"{'Model':<32}{'MAPE_%':>9}{'MAE_MW':>10}")
    print("-" * 51)
    for name, col in [
        ("Persistence (lag-24h)",      "lag_24h"),
        ("Weekly seasonal (lag-168h)", "lag_168h"),
        ("ENTSO-E day-ahead",          "entsoe_forecast_mw"),
        ("LightGBM (ours)",            "pred_lgbm"),
    ]:
        print(f"{name:<32}{mape(test[TARGET], test[col]):>8.2f}%{mae(test[TARGET], test[col]):>10.0f}")
        # Save model — Phase 4 (serving) loads this
    model_path = MODEL_DIR / "lgbm_load_v1.joblib"
    joblib.dump(model, model_path)
    print(f"\n✓ Model → {model_path}")

    # Feature-importance plot
    imp = (pd.DataFrame({"feature": feat_cols, "importance": model.feature_importances_})
           .sort_values("importance", ascending=True))
    fig, ax = plt.subplots(figsize=(10, 7))
    top = imp.tail(20)
    ax.barh(top["feature"], top["importance"], color="#1f77b4")
    ax.set_xlabel("Importance (gain)")
    ax.set_title("LightGBM — top 20 features by gain")
    plt.tight_layout()
    fi_path = PLOT_DIR / "feature_importance.png"
    plt.savefig(fi_path, dpi=110, bbox_inches="tight")
    print(f"✓ Plot  → {fi_path}")

    # Predictions vs actuals plot
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(test["timestamp_utc"], test[TARGET],              label="Actual",      linewidth=1.4, color="#1f77b4")
    ax.plot(test["timestamp_utc"], test["pred_lgbm"],         label="LightGBM (ours)", linewidth=1.2, color="#2ca02c")
    ax.plot(test["timestamp_utc"], test["entsoe_forecast_mw"], label="ENTSO-E",     linewidth=1.0, color="#ff7f0e", linestyle="--", alpha=0.7)
    ax.set_ylabel("Load (MW)")
    ax.set_title("Test set (last 14 days) — LightGBM vs ENTSO-E vs Actual")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    pred_path = PLOT_DIR / "predictions_test.png"
    plt.savefig(pred_path, dpi=110, bbox_inches="tight")
    print(f"✓ Plot  → {pred_path}")


if __name__ == "__main__":
    main()