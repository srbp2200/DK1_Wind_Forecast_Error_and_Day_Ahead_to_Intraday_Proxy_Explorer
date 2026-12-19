from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def load_snapshots(input_dir: Path, zone: str | None = None) -> pd.DataFrame:
    """Load all Parquet snapshots from a directory into one bi-temporal table."""
    files = sorted(input_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet snapshots found in {input_dir}")

    frames = [pd.read_parquet(path) for path in files]
    df = pd.concat(frames, ignore_index=True)

    df["delivery_time"] = pd.to_datetime(df["delivery_time"], utc=True)
    df["fetched_at"] = pd.to_datetime(df["fetched_at"], utc=True)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    if zone is not None:
        df = df[df["zone"] == zone].copy()

    # Drop melted index artifacts before as-of deduplication and pivoting.
    if "subseries" in df.columns:
        df = df[df["subseries"] != "index"].copy()

    return df


def select_as_of_snapshots(
    df: pd.DataFrame,
    as_of_time: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Keep only observations known by as_of_time, taking the latest fetched_at per key."""
    if df.empty:
        return df.copy()

    filtered = df.copy()
    if as_of_time is not None:
        cutoff = (
            pd.Timestamp(as_of_time).tz_convert("UTC")
            if pd.Timestamp(as_of_time).tzinfo
            else pd.Timestamp(as_of_time, tz="UTC")
        )
        filtered = filtered[filtered["fetched_at"] <= cutoff].copy()

    if filtered.empty:
        return filtered

    keys = ["zone", "series", "subseries", "delivery_time"]
    filtered = filtered.sort_values("fetched_at").drop_duplicates(subset=keys, keep="last")
    return filtered


def _extract_wind_series(
    long_df: pd.DataFrame,
    series_name: str,
    allow_solar_fallback: bool = False,
) -> pd.Series:
    """Sum wind subseries (e.g. Wind Onshore + Wind Offshore) per delivery_time."""
    sub = long_df[long_df["series"] == series_name].copy()
    if sub.empty:
        return pd.Series(dtype="float64", name=series_name)

    wind_mask = sub["subseries"].astype(str).str.contains("wind", case=False, na=False)
    if wind_mask.any():
        wind_sub = sub[wind_mask]
    elif allow_solar_fallback:
        wind_sub = sub
    else:
        return pd.Series(dtype="float64", name=series_name)

    grouped = wind_sub.groupby("delivery_time", dropna=True)["value"].sum(min_count=1)
    grouped.name = series_name
    return grouped


def build_feature_matrix(
    snapshots: pd.DataFrame,
    zone: str,
    as_of_time: pd.Timestamp | None = None,
    grid_freq: str = "1h",
    allow_solar_fallback: bool = False,
) -> pd.DataFrame:
    """Build a leakage-safe, aligned feature table for one bidding zone."""
    zone_df = snapshots[snapshots["zone"] == zone].copy()
    point_in_time = select_as_of_snapshots(zone_df, as_of_time=as_of_time)

    if point_in_time.empty:
        return pd.DataFrame()

    latest_fetch = (
        point_in_time.groupby("delivery_time")["fetched_at"]
        .max()
        .rename("latest_fetched_at")
    )

    price = (
        point_in_time[point_in_time["series"] == "day_ahead_prices"]
        .groupby("delivery_time")["value"]
        .mean()
        .rename("da_price_eur_mwh")
    )
    load = (
        point_in_time[point_in_time["series"] == "actual_load"]
        .groupby("delivery_time")["value"]
        .mean()
        .rename("actual_load_mw")
    )

    wind_forecast = _extract_wind_series(
        point_in_time,
        "wind_solar_forecast",
        allow_solar_fallback=allow_solar_fallback,
    ).rename("wind_forecast_mw")
    wind_actual = _extract_wind_series(
        point_in_time,
        "actual_generation",
        allow_solar_fallback=allow_solar_fallback,
    ).rename("wind_actual_mw")

    flow_mask = point_in_time["series"].astype(str).str.startswith("flow_")
    flows = (
        point_in_time[flow_mask]
        .groupby(["delivery_time", "series"])["value"]
        .mean()
        .unstack(fill_value=np.nan)
    )
    if not flows.empty:
        flows["net_export_mw"] = flows.sum(axis=1, min_count=1)

    min_t = point_in_time["delivery_time"].min().floor(grid_freq)
    max_t = point_in_time["delivery_time"].max().ceil(grid_freq)
    grid = pd.date_range(min_t, max_t, freq=grid_freq, tz="UTC", name="delivery_time")

    parts = [latest_fetch, price, load, wind_forecast, wind_actual]
    if not flows.empty:
        parts.append(flows)

    features = pd.DataFrame(index=grid)
    for part in parts:
        aligned = part.reindex(grid)
        if isinstance(aligned, pd.DataFrame):
            features = features.join(aligned)
        else:
            features[aligned.name] = aligned

    features["zone"] = zone
    if as_of_time is not None:
        cutoff = (
            pd.Timestamp(as_of_time).tz_convert("UTC")
            if pd.Timestamp(as_of_time).tzinfo
            else pd.Timestamp(as_of_time, tz="UTC")
        )
        features["as_of_time"] = cutoff
        features["snapshot_age_hours"] = (
            cutoff - features["latest_fetched_at"]
        ).dt.total_seconds() / 3600.0
    else:
        features["as_of_time"] = pd.NaT
        features["snapshot_age_hours"] = np.nan

    features["wind_forecast_error_mw"] = (
        features["wind_actual_mw"] - features["wind_forecast_mw"]
    )
    features["wind_abs_error_mw"] = features["wind_forecast_error_mw"].abs()
    features["missing_da_price"] = features["da_price_eur_mwh"].isna().astype(int)
    features["missing_wind_forecast"] = features["wind_forecast_mw"].isna().astype(int)
    features["missing_wind_actual"] = features["wind_actual_mw"].isna().astype(int)
    features["missing_load"] = features["actual_load_mw"].isna().astype(int)

    hour = features.index.hour
    features["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    features["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    features["is_weekend"] = features.index.dayofweek.isin([5, 6]).astype(int)

    for col, lags in [
        ("wind_forecast_error_mw", [1, 2, 3, 24]),
        ("wind_forecast_mw", [1, 3]),
        ("da_price_eur_mwh", [24]),
    ]:
        if col in features.columns:
            for lag in lags:
                features[f"{col}_lag_{lag}"] = features[col].shift(lag)

    features["wind_forecast_ramp_1h"] = features["wind_forecast_mw"].diff(1)
    features["wind_error_roll_std_24h"] = (
        features["wind_forecast_error_mw"]
        .shift(1)
        .rolling(window=24, min_periods=6)
        .std()
    )

    return features.reset_index()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build point-in-time DK_1 / ENTSO-E features from Parquet snapshots."
    )
    parser.add_argument(
        "--in-dir",
        default="data/raw/entsoe",
        help="Directory containing Parquet snapshots from fetch_entsoe.py",
    )
    parser.add_argument("--zone", default="DK_1", help="Bidding zone code (default: DK_1)")
    parser.add_argument(
        "--as-of",
        help="Optional UTC or ISO cutoff timestamp (enforces fetched_at <= as_of)",
    )
    parser.add_argument(
        "--grid-freq",
        default="1h",
        help="Target delivery_time grid frequency (e.g. 1h, 15min)",
    )
    parser.add_argument(
        "--allow-solar-fallback",
        action="store_true",
        help="Fallback to all subseries (e.g. Solar) if no 'wind' subseries is present",
    )
    parser.add_argument(
        "--out",
        default="data/processed/features_dk1.parquet",
        help="Output Parquet path",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Print summary without writing Parquet",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    snapshots = load_snapshots(Path(args.in_dir), zone=args.zone)
    as_of = pd.Timestamp(args.as_of) if args.as_of else None

    feat_df = build_feature_matrix(
        snapshots=snapshots,
        zone=args.zone,
        as_of_time=as_of,
        grid_freq=args.grid_freq,
        allow_solar_fallback=args.allow_solar_fallback,
    )

    if feat_df.empty:
        print("No rows remained after as-of filtering; nothing to save.")
        return

    print(
        f"Built {len(feat_df):,} rows x {feat_df.shape[1]} cols for {args.zone} "
        f"({feat_df['delivery_time'].min()} -> {feat_df['delivery_time'].max()})"
    )
    missing_cols = [c for c in feat_df.columns if c.startswith("missing_")]
    print("Missingness rates:")
    print(feat_df[missing_cols].mean().round(3).to_string())

    if args.no_save:
        print("\nPreview:")
        cols = [
            "delivery_time",
            "da_price_eur_mwh",
            "wind_forecast_mw",
            "wind_actual_mw",
            "wind_forecast_error_mw",
            "missing_wind_actual",
        ]
        present = [c for c in cols if c in feat_df.columns]
        print(feat_df[present].head(8).to_string(index=False))
        return

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_parquet(out_path, index=False)
    print(f"Saved features to {out_path}")


if __name__ == "__main__":
    main()