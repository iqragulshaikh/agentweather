"""Do the TRAINING source (Historical Forecast API, used for the backfill) and the LIVE source
(forecast API with past_days, used every hour) agree? A systematic difference would mean the models
see different inputs in production than in training (train/serve skew).

   python tools/compare_sources.py
"""
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.ingestion.history import fetch_history
from src.ingestion.sources import fetch_openmeteo_weather

COLS = ["temp_c", "humidity", "precip_mm", "wind_speed_ms", "wind_dir_deg", "uv_index",
        "pressure_hpa", "cloud_pct"]

end = date.today() - timedelta(days=2)
train_src = fetch_history(end - timedelta(days=10), end).set_index("timestamp")
live_src = fetch_openmeteo_weather(past_days=14).set_index("timestamp")
idx = train_src.index.intersection(live_src.index)
print(f"\ncompared {len(idx)} common hours ({idx.min():%Y-%m-%d} -> {idx.max():%Y-%m-%d})\n")

rows = []
for c in COLS:
    a, b = train_src.loc[idx, c].astype(float), live_src.loc[idx, c].astype(float)
    if c == "wind_dir_deg":                                   # circular: angular difference
        d = (b - a + 180) % 360 - 180
        rows.append(dict(variable=c, mean_training_src=np.nan, mean_live_src=np.nan,
                         mean_diff=np.nan, rmse_diff=float(np.sqrt((d ** 2).mean())), correlation=np.nan))
        continue
    rows.append(dict(variable=c, mean_training_src=a.mean(), mean_live_src=b.mean(),
                     mean_diff=(b - a).mean(), rmse_diff=float(np.sqrt(((b - a) ** 2).mean())),
                     correlation=a.corr(b)))
out = pd.DataFrame(rows).round(3)
print(out.to_string(index=False))
print("\nRead it like this: correlation close to 1 and mean_diff close to 0 = the two sources agree.")
print("A large mean_diff (for example pressure of several hPa, or cloud cover of 10+ points) means the")
print("models are served inputs that differ from the ones they were trained on.")
