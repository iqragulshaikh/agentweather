"""How fresh is the Feature Store?
   python -m src.features.check_freshness                       # just report
   python -m src.features.check_freshness --max-age-hours 36    # exit code 1 if a table is stale
"""
import argparse
import sys

import pandas as pd

from src.features.hops import get_fs, read_group

ap = argparse.ArgumentParser()
ap.add_argument("--max-age-hours", type=float, default=None)
args = ap.parse_args()

fs = get_fs()
stale = []
# (table, extra allowed age): targets are 24 h behind by design; openweather_live only grows per run
for name, extra in [("weather_raw", 0), ("weather_features", 0), ("weather_targets", 24), ("openweather_live", None)]:
    df = read_group(fs, name)
    last = pd.to_datetime(df["ts"], utc=True).max()
    age = (pd.Timestamp.now(tz="UTC") - last) / pd.Timedelta(hours=1)
    print(f"{name:18s} rows={len(df):6d} newest={last:%Y-%m-%d %H:%M} UTC  age={age:5.1f} h")
    if args.max_age_hours is not None and extra is not None and age > args.max_age_hours + extra:
        stale.append(f"{name} is {age:.0f} h old (limit {args.max_age_hours + extra:.0f} h)")
if stale:
    print("STALE: " + "; ".join(stale))
    sys.exit(1)
