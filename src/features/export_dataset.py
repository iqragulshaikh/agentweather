from pathlib import Path

import pandas as pd

from src.features.hops import get_fs, read_group

fs = get_fs()
feats = read_group(fs, "weather_features")
targets = read_group(fs, "weather_targets")

# left join keeps the newest 24 rows (no target yet)
df = feats.merge(targets, on="ts", how="left").sort_values("ts").reset_index(drop=True)
df["ts"] = pd.to_datetime(df["ts"], utc=True)

Path("data").mkdir(exist_ok=True)
df.to_parquet("data/dataset.parquet", index=False)
print("saved", df.shape, "| rows with target:", df["target_temp_c"].notna().sum())
