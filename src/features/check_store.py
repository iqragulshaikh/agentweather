import pandas as pd

from src.features.hops import get_fs, read_group

fs = get_fs()
for name in ["weather_raw", "weather_features", "weather_targets", "openweather_live"]:
    df = read_group(fs, name)
    last = pd.to_datetime(df["ts"], utc=True).max()
    age = (pd.Timestamp.now(tz="UTC") - last) / pd.Timedelta(hours=1)
    print(f"{name:18s} rows={len(df):6d} newest={last:%Y-%m-%d %H:%M} UTC  age={age:5.1f} h")