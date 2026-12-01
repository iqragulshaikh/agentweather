import pandas as pd

from src.ingestion.sources import (
    fetch_openmeteo_air,
    fetch_openmeteo_weather,
    fetch_openweather_live,
)


def fuse(past_days=2):
    """One row per UTC hour, past hours only."""
    weather = fetch_openmeteo_weather(past_days)
    air = fetch_openmeteo_air(past_days)
    if weather is None or air is None:
        raise RuntimeError(f"primary source down (weather ok: {weather is not None}, "
                           f"air ok: {air is not None}); no partial write. "
                           "The next hourly run backfills the gap (14-day window).")
    df = weather.merge(air, on="timestamp", how="outer")

    live = fetch_openweather_live()
    if live is not None:
        df = df.merge(live, on="timestamp", how="outer")

    now = pd.Timestamp.now(tz="UTC").floor("h")
    df = df[df["timestamp"] <= now]            # drop future (forecast) hours
    df = df.drop_duplicates("timestamp").sort_values("timestamp")
    return df.reset_index(drop=True)


if __name__ == "__main__":
    df = fuse()
    print("shape:", df.shape)
    print("range:", df["timestamp"].min(), "->", df["timestamp"].max())
    expected = int((df["timestamp"].max() - df["timestamp"].min()) / pd.Timedelta("1h")) + 1
    print("rows:", len(df), "| expected hourly rows:", expected)
    print("\nMissing values per column:\n", df.isna().sum())
    print("\nLast row:\n", df.tail(1).T)
    live_rows = df.dropna(subset=["ow_pm2_5"])
    print("\nAir cross-check (same hour):\n",
          live_rows[["timestamp", "pm2_5", "ow_pm2_5", "pm10", "ow_pm10"]])