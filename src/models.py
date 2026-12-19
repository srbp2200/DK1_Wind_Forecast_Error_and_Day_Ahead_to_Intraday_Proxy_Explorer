from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Target column produced by src/features.py
TARGET_COL = "wind_forecast_error_mw"

# Candidate features produced by src/features.py.
# Any column missing from a small mock file will be skipped cleanly.
CANDIDATE_FEATURES = [
    "da_price_eur_mwh",
    "actual_load_mw",
    "wind_forecast_mw",
    "net_export_mw",
    "snapshot_age_hours",
    "missing_da_price",
    "missing_wind_forecast",
    "missing_load",
    "hour_sin",
    "hour_cos",
    "is_weekend",
    "wind_forecast_error_mw_lag_1",
    "wind_forecast_error_mw_lag_2",
    "wind_forecast_error_mw_lag_3",
    "wind_forecast_error_mw_lag_24",
    "wind_forecast_mw_lag_1",
    "wind_forecast_mw_lag_3",
    "da_price_eur_mwh_lag_24",
    "wind_forecast_ramp_1h",
    "wind_error_roll_std_24h",
]


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Compute pinball (quantile) loss for a given quantile q in (0, 1).

    In power trading, pinball loss measures asymmetric forecast cost:
    - If q = 0.5, pinball loss equals 0.5 * MAE.
    - If q = 0.9, under-predicting is penalized 9x harder than over-predicting,
      which mirrors asymmetric imbalance penalties during tight grid hours.
    """
    error = y_true - y_pred
    return float(np.mean(np.maximum(quantile * error, (quantile - 1.0) * error)))


def evaluate_point_predictions(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, object]:
    """Compute standard point-forecast metrics on finite pairs only.

    Baselines like lag-1 or lag-24 can contain NaNs at the boundary of a small
    test set; dropping only non-finite rows keeps comparisons explicit and honest.
    """
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() == 0:
        return {"model": name, "n": 0, "rmse": np.nan, "mae": np.nan, "bias": np.nan}

    yt = y_true[mask]
    yp = y_pred[mask]
    return {
        "model": name,
        "n": int(mask.sum()),
        "rmse": round(float(root_mean_squared_error(yt, yp)), 3),
        "mae": round(float(mean_absolute_error(yt, yp)), 3),
        # Positive bias means actual > predicted (under-forecasting error on average)
        "bias": round(float(np.mean(yt - yp)), 3),
    }


def chronological_split(
    df: pd.DataFrame,
    test_frac: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a time-sorted DataFrame into train (earlier) and test (later).

    Never use random k-fold on time series like power prices or wind errors:
    adjacent hours are strongly autocorrelated, so random splits leak future
    weather regimes into the training fold and wildly overstate performance.
    """
    if not 0.0 < test_frac < 1.0:
        raise ValueError(f"test_frac must be in (0, 1), got {test_frac}")

    ordered = df.sort_values("delivery_time").reset_index(drop=True)
    split_idx = int(len(ordered) * (1.0 - test_frac))

    # Guard against tiny mock datasets producing an empty train or test split
    if split_idx <= 0 or split_idx >= len(ordered):
        raise ValueError(
            f"Not enough rows ({len(ordered)}) to split with test_frac={test_frac}"
        )

    return ordered.iloc[:split_idx].copy(), ordered.iloc[split_idx:].copy()


def select_usable_features(train_df: pd.DataFrame, candidates: list[str]) -> list[str]:
    """Keep candidate features that exist and are not entirely NaN in training.

    Checking non-nullness strictly on train_df avoids peeking at the test set.
    """
    usable: list[str] = []
    for col in candidates:
        if col in train_df.columns and train_df[col].notna().any():
            usable.append(col)
    return usable


def build_ridge_pipeline(alpha: float = 10.0) -> Pipeline:
    """Build a regularized linear baseline pipeline.

    Why Pipeline?
    Fitting SimpleImputer and StandardScaler inside the pipeline guarantees
    that test-set means/medians/stds are NEVER used during preprocessing.
    Ridge (L2 regularization) stabilizes weights when features like wind lags
    and ramps are collinear.
    """
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=alpha)),
        ]
    )


def build_quantile_model(quantile: float, random_state: int = 42) -> HistGradientBoostingRegressor:
    """Build a histogram-based gradient boosted tree for a target quantile.

    HistGradientBoostingRegressor handles NaNs natively (important when API feeds
    have missing intervals) and supports quantile loss directly.
    """
    return HistGradientBoostingRegressor(
        loss="quantile",
        quantile=quantile,
        max_iter=150,
        max_depth=4,
        learning_rate=0.05,
        l2_regularization=1.0,
        random_state=random_state,
    )


def run_training_and_evaluation(
    df: pd.DataFrame,
    test_frac: float = 0.25,
    alpha: float = 10.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Run baselines, Ridge, and P10/P50/P90 quantile models on one feature table.

    Returns:
        metrics_df: Comparison table of point metrics across models.
        preds_df:   Test-set predictions for plotting or downstream backtest checks.
        q_summary:  Pinball losses and empirical P10-P90 coverage on the test set.
    """
    # Drop rows where the target itself is missing (cannot train or score without ground truth)
    model_df = df.dropna(subset=[TARGET_COL]).copy()
    if len(model_df) < 8:
        raise ValueError(
            f"Need at least 8 rows with non-null {TARGET_COL} to run split/models; "
            f"got {len(model_df)}."
        )

    train_df, test_df = chronological_split(model_df, test_frac=test_frac)
    feature_cols = select_usable_features(train_df, CANDIDATE_FEATURES)
    if not feature_cols:
        raise ValueError("No usable feature columns found in training data.")

    X_train = train_df[feature_cols]
    y_train = train_df[TARGET_COL].to_numpy(dtype=float)
    X_test = test_df[feature_cols]
    y_test = test_df[TARGET_COL].to_numpy(dtype=float)

    preds_df = pd.DataFrame(
        {
            "delivery_time": test_df["delivery_time"].to_numpy(),
            "y_true": y_test,
        }
    )

    metrics: list[dict[str, object]] = []

    # ------------------------------------------------------------------
    # 1. Naive Baselines (must beat these to prove a model adds value)
    # ------------------------------------------------------------------
    # Baseline A: Always predict 0 error (trust the day-ahead wind forecast as-is)
    preds_df["baseline_zero"] = 0.0
    metrics.append(evaluate_point_predictions("baseline_zero", y_test, preds_df["baseline_zero"].to_numpy()))

    # Baseline B: Mean error observed strictly on the training window
    train_mean = float(np.mean(y_train))
    preds_df["baseline_train_mean"] = train_mean
    metrics.append(
        evaluate_point_predictions(
            "baseline_train_mean", y_test, preds_df["baseline_train_mean"].to_numpy()
        )
    )

    # Baseline C: Persistence (last hour's error) if present in features.py output
    if "wind_forecast_error_mw_lag_1" in test_df.columns:
        lag1 = test_df["wind_forecast_error_mw_lag_1"].to_numpy(dtype=float)
        preds_df["baseline_lag_1h"] = lag1
        metrics.append(evaluate_point_predictions("baseline_lag_1h", y_test, lag1))

    # Baseline D: Yesterday same-hour error if present
    if "wind_forecast_error_mw_lag_24" in test_df.columns:
        lag24 = test_df["wind_forecast_error_mw_lag_24"].to_numpy(dtype=float)
        preds_df["baseline_lag_24h"] = lag24
        metrics.append(evaluate_point_predictions("baseline_lag_24h", y_test, lag24))

    # ------------------------------------------------------------------
    # 2. Linear Benchmark (Ridge Regression)
    # ------------------------------------------------------------------
    ridge = build_ridge_pipeline(alpha=alpha)
    ridge.fit(X_train, y_train)
    ridge_pred = ridge.predict(X_test)
    preds_df["ridge"] = ridge_pred
    metrics.append(evaluate_point_predictions("ridge", y_test, ridge_pred))

    # ------------------------------------------------------------------
    # 3. Probabilistic Forecast (Quantile Gradient Boosting: P10/P50/P90)
    # ------------------------------------------------------------------
    # Note: In small mock datasets, tree models can be noisy or overfit.
    # Always compare P50 against Ridge and naive baselines on real multi-month data.
    q_losses: dict[str, float] = {}
    for q, label in [(0.1, "p10"), (0.5, "p50"), (0.9, "p90")]:
        model = build_quantile_model(quantile=q)
        model.fit(X_train, y_train)
        q_pred = model.predict(X_test)
        preds_df[f"hgbt_{label}"] = q_pred
        q_losses[f"pinball_{label}"] = round(pinball_loss(y_test, q_pred, q), 3)

    metrics.append(
        evaluate_point_predictions("hgbt_p50", y_test, preds_df["hgbt_p50"].to_numpy())
    )

    # Empirical coverage: for a well-calibrated P10-P90 interval, roughly 80%
    # of realized errors should fall inside [P10, P90].
    in_band = (preds_df["y_true"] >= preds_df["hgbt_p10"]) & (
        preds_df["y_true"] <= preds_df["hgbt_p90"]
    )
    q_losses["coverage_p10_p90"] = round(float(in_band.mean()), 3)

    # Count quantile crossings (e.g., P10 > P50 or P50 > P90). Fitting quantiles
    # independently can cause crossings on small samples; worth reporting honestly.
    crossings = (preds_df["hgbt_p10"] > preds_df["hgbt_p50"]) | (
        preds_df["hgbt_p50"] > preds_df["hgbt_p90"]
    )
    q_losses["quantile_crossing_rate"] = round(float(crossings.mean()), 3)

    metrics_df = pd.DataFrame(metrics).sort_values("rmse", na_position="last").reset_index(drop=True)
    return metrics_df, preds_df, q_losses


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train baselines and quantile models on DK_1 feature Parquet."
    )
    parser.add_argument(
        "--in",
        dest="input_path",
        default="data/processed/features_dk1.parquet",
        help="Input feature Parquet produced by src/features.py",
    )
    parser.add_argument(
        "--test-frac",
        type=float,
        default=0.25,
        help="Fraction of latest rows reserved for chronological test set (default: 0.25)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=10.0,
        help="L2 regularization strength for Ridge regression (default: 10.0)",
    )
    parser.add_argument(
        "--out-preds",
        default="data/processed/predictions_dk1.parquet",
        help="Output path for test-set predictions Parquet",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Print metrics without saving predictions Parquet",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_path)
    if not input_path.exists():
        raise FileNotFoundError(
            f"Feature file not found: {input_path}. Run src/features.py first."
        )

    df = pd.read_parquet(input_path)
    df["delivery_time"] = pd.to_datetime(df["delivery_time"], utc=True)

    metrics_df, preds_df, q_summary = run_training_and_evaluation(
        df=df,
        test_frac=args.test_frac,
        alpha=args.alpha,
    )

    print(
        f"Test window: {preds_df['delivery_time'].min()} -> {preds_df['delivery_time'].max()} "
        f"({len(preds_df)} rows)"
    )
    print("\nPoint-forecast comparison (lower RMSE/MAE is better):")
    print(metrics_df.to_string(index=False))

    print("\nProbabilistic / quantile diagnostics (P10-P90 target coverage ~ 0.80):")
    for key, val in q_summary.items():
        print(f"  {key}: {val}")

    if args.no_save:
        print("\nSample test predictions:")
        print(preds_df.head(5).to_string(index=False))
        return

    out_path = Path(args.out_preds)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    preds_df.to_parquet(out_path, index=False)
    print(f"\nSaved test predictions to {out_path}")


if __name__ == "__main__":
    main()