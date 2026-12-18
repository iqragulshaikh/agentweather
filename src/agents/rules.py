"""Fixed alert rules. A rule fires when the forecast crosses its threshold in any hour.

Basis of the thresholds: AQI bands follow the US AQI (101 / 151 / 201); UV bands follow the
WHO scale (6 high, 8 very high, 11 extreme); rain thresholds come from the Day 11 study
(0.1 = "possible", 0.3 = "likely"); heat, cold, wind and humidity thresholds are project
choices for Karachi and can be changed here in one place.
"""

TZ = "Asia/Karachi"
LEVEL_RANK = {"advisory": 1, "warning": 2, "severe": 3}
UNITS = {"aqi": "", "temp_c": "C", "humidity": "%", "uv_index": "", "wind_speed_ms": "m/s",
         "rain_prob": ""}

# Listed from the most to the least severe inside each metric; only the first rule of a
# metric that fires is reported.
RULES = [
    dict(id="aqi_very_unhealthy", metric="aqi", op=">=", thr=201, level="severe", label="Very unhealthy air quality"),
    dict(id="aqi_unhealthy", metric="aqi", op=">=", thr=151, level="warning", label="Unhealthy air quality"),
    dict(id="aqi_sensitive", metric="aqi", op=">=", thr=101, level="advisory", label="Air quality unhealthy for sensitive groups"),
    dict(id="heat_extreme", metric="temp_c", op=">=", thr=42, level="severe", label="Extreme heat"),
    dict(id="heat_high", metric="temp_c", op=">=", thr=38, level="warning", label="High heat"),
    dict(id="heat_humid", metric="temp_c", op=">=", thr=32, level="advisory", label="Hot and humid (heat stress risk)",
         also=("humidity", ">=", 80)),
    dict(id="cold", metric="temp_c", op="<=", thr=8, level="advisory", label="Unusually cold"),
    dict(id="uv_extreme", metric="uv_index", op=">=", thr=11, level="severe", label="Extreme UV"),
    dict(id="uv_very_high", metric="uv_index", op=">=", thr=8, level="warning", label="Very high UV"),
    dict(id="uv_high", metric="uv_index", op=">=", thr=6, level="advisory", label="High UV"),
    dict(id="wind_very_strong", metric="wind_speed_ms", op=">=", thr=14, level="warning", label="Very strong wind"),
    dict(id="wind_strong", metric="wind_speed_ms", op=">=", thr=8, level="advisory", label="Strong wind"),
    dict(id="rain_likely", metric="rain_prob", op=">=", thr=0.3, level="warning", label="Rain likely"),
    dict(id="rain_possible", metric="rain_prob", op=">=", thr=0.1, level="advisory", label="Rain possible"),
    dict(id="dry_air", metric="humidity", op="<=", thr=15, level="advisory", label="Very dry air"),
]

def _cmp(s, op, thr):
    return s >= thr if op == ">=" else s <= thr

def evaluate(fc):
    """fc: forecast frame with ts_target (UTC) and the metric columns. Returns a list of alerts."""
    fc = fc.sort_values("ts_target").reset_index(drop=True)
    local = fc["ts_target"].dt.tz_convert(TZ)
    alerts, done = [], set()
    for r in RULES:
        if r["metric"] in done:
            continue
        mask = _cmp(fc[r["metric"]], r["op"], r["thr"])
        if "also" in r:
            m2, op2, thr2 = r["also"]
            mask &= _cmp(fc[m2], op2, thr2)
        if not mask.any():
            continue
        done.add(r["metric"])
        idx = fc.index[mask]
        vals = fc.loc[mask, r["metric"]]
        peak = float(vals.max() if r["op"] == ">=" else vals.min())
        first, last = idx[0], idx[-1]
        alerts.append(dict(
            alert_id=f"{r['id']}|{local[first]:%Y-%m-%d}", rule=r["id"], metric=r["metric"],
            level=r["level"], label=r["label"], start_ts=fc.loc[first, "ts_target"],
            end_ts=fc.loc[last, "ts_target"], peak=round(peak, 2), hours=int(mask.sum()),
            unit=UNITS.get(r["metric"], ""), start_local=f"{local[first]:%a %H:%M}",
            end_local=f"{local[last]:%a %H:%M}"))
    return sorted(alerts, key=lambda a: -LEVEL_RANK[a["level"]])
