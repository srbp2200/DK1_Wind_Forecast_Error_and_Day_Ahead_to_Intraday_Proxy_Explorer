from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from entsoe import EntsoePandasClient


def _load_dotenv_if_present(dotenv_path: Path = Path(".env")) -> None:
    """Load simple KEY=VALUE pairs from .env without overriding existing env vars."""
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


class MockEntsoeClient:
    """Offline synthetic client mimicking entsoe-py shapes for DK_1 testing."""

    def query_day_ahead_prices(
        self, zone: str, start: pd.Timestamp, end: pd.Timestamp
    ) -> pd.Series:
        idx = pd.date_range(start, end, freq="1h", inclusive="left")
        return pd.Series([68.5 + i for i in range(len(idx))], index=idx, name="price")

    def query_wind_and_solar_forecast(
        self, zone: str, start: pd.Timestamp, end: pd.Timestamp
    ) -> pd.DataFrame:
        idx = pd.date_range(start, end, freq="15min", inclusive="left")
        return pd.DataFrame(
            {
                "Wind Onshore": [900.0 - 5.0 * i for i in range(len(idx))],
                "Solar": [0.0 for _ in range(len(idx))],
            },
            index=idx,
        )

    def query_generation(
        self, zone: str, start: pd.Timestamp, end: pd.Timestamp
    ) -> pd.DataFrame:
        idx = pd.date_range(start, end, freq="15min", inclusive="left")
        cols = pd.MultiIndex.from_tuples(
            [("Wind Onshore", "Actual Aggregated"), ("Solar", "Actual Aggregated")]
        )
        return pd.DataFrame(
            [[840.0 - 6.0 * i, 0.0] for i in range(len(idx))],
            index=idx,
            columns=cols,
        )

    def query_load(
        self, zone: str, start: pd.Timestamp, end: pd.Timestamp
    ) -> pd.Series:
        idx = pd.date_range(start, end, freq="1h", inclusive="left")
        return pd.Series([2100.0 + 20.0 * i for i in range(len(idx))], index=idx)

    def query_crossborder_flows(
        self, zone_from: str, zone_to: str, start: pd.Timestamp, end: pd.Timestamp
    ) -> pd.Series:
        idx = pd.date_range(start, end, freq="1h", inclusive="left")
        return pd.Series([-150.0 for _ in range(len(idx))], index=idx)


def _normalize_to_long_frame(
    obj: pd.Series | pd.DataFrame,
    zone: str,
    series_name: str,
    fetched_at: pd.Timestamp,
) -> pd.DataFrame:
    """Convert entsoe-py output into a tidy bi-temporal table."""
    columns = ["delivery_time", "fetched_at", "zone", "series", "subseries", "value"]
    if obj is None or (hasattr(obj, "empty") and obj.empty):
        return pd.DataFrame(columns=columns)

    df = obj.to_frame(name="raw_value") if isinstance(obj, pd.Series) else obj.copy()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            " | ".join(str(part) for part in col if str(part) != "")
            for col in df.columns
        ]

    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "delivery_time"
    df = df.reset_index()

    melted = df.melt(
        id_vars=["delivery_time"],
        var_name="subseries",
        value_name="__tmp_value",
    )
    melted["fetched_at"] = fetched_at
    melted["zone"] = zone
    melted["series"] = series_name
    melted["value"] = pd.to_numeric(melted["__tmp_value"], errors="coerce")
    return melted[columns]


def fetch_zone_snapshot(
    client: EntsoePandasClient | MockEntsoeClient,
    zone: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    neighbors: list[str],
    series_filter: set[str] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    fetched_at = pd.Timestamp(datetime.now(timezone.utc))
    frames: list[pd.DataFrame] = []
    report: list[dict[str, object]] = []

    queries: list[tuple[str, object]] = [
        ("day_ahead_prices", lambda: client.query_day_ahead_prices(zone, start=start, end=end)),
        ("wind_solar_forecast", lambda: client.query_wind_and_solar_forecast(zone, start=start, end=end)),
        ("actual_generation", lambda: client.query_generation(zone, start=start, end=end)),
        ("actual_load", lambda: client.query_load(zone, start=start, end=end)),
    ]

    for neighbor in neighbors:
        sub_name = f"flow_{zone}_to_{neighbor}"
        queries.append(
            (
                sub_name,
                lambda z=zone, n=neighbor: client.query_crossborder_flows(z, n, start=start, end=end),
            )
        )

    for name, fn in queries:
        if series_filter and name not in series_filter:
            continue
        try:
            data = fn()
            frame = _normalize_to_long_frame(data, zone, name, fetched_at)
            frames.append(frame)
            non_null = int(frame["value"].notna().sum()) if not frame.empty else 0
            min_t = frame["delivery_time"].min() if not frame.empty else None
            max_t = frame["delivery_time"].max() if not frame.empty else None
            report.append(
                {
                    "series": name,
                    "status": "OK" if len(frame) > 0 else "EMPTY",
                    "rows": len(frame),
                    "non_null": non_null,
                    "min_utc": str(min_t) if min_t is not None else "-",
                    "max_utc": str(max_t) if max_t is not None else "-",
                }
            )
        except Exception as exc:
            report.append(
                {
                    "series": name,
                    "status": f"ERR: {type(exc).__name__}",
                    "rows": 0,
                    "non_null": 0,
                    "min_utc": "-",
                    "max_utc": "-",
                }
            )
            print(f"[WARN] {zone} {name} failed: {exc}", file=sys.stderr)

    columns = ["delivery_time", "fetched_at", "zone", "series", "subseries", "value"]
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)
    return combined, report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch ENTSO-E snapshots into Parquet.")
    parser.add_argument("--zone", default="DK_1", help="Bidding zone code (default: DK_1)")
    parser.add_argument(
        "--neighbors",
        nargs="*",
        default=["DK_2", "DE_LU", "NO_2"],
        help="Neighboring zones for cross-border physical flows",
    )
    parser.add_argument("--start", help="Start date/time (Europe/Brussels, e.g. 2026-12-17)")
    parser.add_argument("--end", help="End date/time (Europe/Brussels, e.g. 2026-12-18)")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Fetch a tiny 24-hour DK_1 window (prices + wind/solar forecast) to verify setup",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate timestamps and client wiring without calling data endpoints",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use synthetic data (MockEntsoeClient) instead of calling the live ENTSO-E API",
    )
    parser.add_argument(
        "--series",
        nargs="*",
        help="Optional subset of series names to query",
    )
    parser.add_argument("--out-dir", default="data/raw/entsoe", help="Output directory")
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Print summary without writing Parquet",
    )
    return parser.parse_args()


def main() -> None:
    _load_dotenv_if_present()
    args = parse_args()

    tz = "Europe/Brussels"
    if args.smoke_test:
        end = pd.Timestamp.now(tz=tz).normalize()
        start = end - pd.Timedelta(days=1)
        series_filter = (
            set(args.series) if args.series else {"day_ahead_prices", "wind_solar_forecast"}
        )
        neighbors: list[str] = []
    else:
        if not args.start or not args.end:
            raise SystemExit("Provide --start and --end, or pass --smoke-test.")
        start = pd.Timestamp(args.start, tz=tz)
        end = pd.Timestamp(args.end, tz=tz)
        series_filter = set(args.series) if args.series else None
        neighbors = args.neighbors

    if end <= start:
        raise SystemExit(f"Invalid range: end ({end}) must be after start ({start}).")

    if args.mock:
        client: EntsoePandasClient | MockEntsoeClient = MockEntsoeClient()
    else:
        api_key = os.getenv("ENTSOE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Set ENTSOE_API_KEY in your environment or .env file before running (or pass --mock)."
            )
        client = EntsoePandasClient(api_key=api_key)

    print(f"Zone={args.zone} | start={start.isoformat()} | end={end.isoformat()}")

    if args.dry_run:
        mode = "mock" if args.mock else "live"
        print(f"Dry run OK ({mode} mode): timestamps valid, client initialized.")
        return

    df, report = fetch_zone_snapshot(
        client,
        args.zone,
        start=start,
        end=end,
        neighbors=neighbors,
        series_filter=series_filter,
    )

    print("\nFetch report:")
    print(pd.DataFrame(report).to_string(index=False))

    if df.empty:
        print("No rows returned; skipping Parquet write.")
        return

    if args.no_save:
        print(f"\nSample rows ({min(5, len(df))} of {len(df)}):")
        print(df.head(5).to_string(index=False))
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    start_tag = start.strftime("%Y%m%d")
    end_tag = end.strftime("%Y%m%d")
    out_path = out_dir / f"{args.zone}_{start_tag}_{end_tag}_fetched_{stamp}.parquet"

    df.to_parquet(out_path, index=False)
    print(f"\nSaved {len(df):,} rows to {out_path}")


if __name__ == "__main__":
    main()