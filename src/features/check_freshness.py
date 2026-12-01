import pandas as pd

from src.features.hops import get_fs

fs = get_fs()
for name in ["weather_raw", "weather_features", "weather_targets", "openweather_live"]:
    df = fs.get_feature_group(name, version=2).read()
    last = pd.to_datetime(df["ts"], utc=True).max()
    age = (pd.Timestamp.now(tz="UTC") - last) / pd.Timedelta(hours=1)
    print(f"{name:18s} rows={len(df):6d} newest={last:%Y-%m-%d %H:%M} UTC  age={age:5.1f} h")