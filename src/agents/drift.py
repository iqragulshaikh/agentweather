"""Drift detection.

DATA drift  : the last 7 days of each feature vs the whole earlier history (the training data).
              Weather is strongly autocorrelated, so PSI / KS tests with fixed thresholds fire
              constantly on stable data (simulation: 66-96% false alarms). Instead the alarm level
              of each feature is calibrated on the history itself: it is the 99th percentile of the
              PSI that ordinary 7-day windows of that history show against the rest (floor 0.25).
              "Drift" therefore means: unusual compared with every week seen in training.
MODEL drift : recent forecast error (last 7 days, forecasts from the Forecast Ledger vs what was
              observed) divided by the champion's validation error. A fixed limit would fire on noise
              (weekly error levels vary a lot), so the limit of each metric is calibrated on the history:
              the 99th percentile of "7-day error / preceding 28-day error" of the persistence forecast
              over all earlier weeks (never below 1.5).
"""
import numpy as np
import pandas as pd

DRIFT_FEATURES = ["aqi", "pm2_5", "pm10", "temp_c", "humidity", "wind_speed_ms",
                  "pressure_hpa", "cloud_pct"]
MODEL_METRICS = ["aqi", "temp_c", "humidity", "uv_index", "wind_speed_ms", "wind_dir_deg"]
PSI_FLOOR, NULL_QUANTILE, NULL_STEP = 0.25, 0.99, 48
RATIO_FLOOR, RATIO_QUANTILE, RECENT_ROWS, REFERENCE_ROWS = 1.5, 0.99, 168, 672
LIVE_DAYS, MIN_LIVE, MIN_HISTORY, MIN_MODEL_ROWS = 7, 72, 24 * 60, 48
TRIGGER_DATA_FEATURES = 3          # this many drifted features, or any drifted model, starts training


def psi(ref, live, bins=10):
    """Population Stability Index; bins are the quantiles of the reference."""
    ref, live = np.asarray(ref, float), np.asarray(live, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(ref, edges)[0] / len(ref), 1e-4, None)
    l = np.clip(np.histogram(live, edges)[0] / len(live), 1e-4, None)
    return float(np.sum((l - r) * np.log(l / r)))


def null_psis(h, w, step):
    """PSI of ordinary windows of length w against the rest of the history."""
    return np.array([psi(np.concatenate([h[:s], h[s + w:]]), h[s:s + w]) for s in range(0, len(h) - w, step)])


def simulate_shift(live):
    """For demos only: a strong, artificial shift of the live window (never stored)."""
    live = live.copy()
    live["aqi"] = live["aqi"] + 60
    live["pm2_5"] = live["pm2_5"] * 2
    live["pm10"] = live["pm10"] * 2
    live["humidity"] = (live["humidity"] - 25).clip(lower=0)
    return live


def data_drift(feats, simulate=False):
    """Returns (rows, description). Each row: metric, score (PSI), threshold, flagged."""
    feats = feats.sort_values("ts")
    live_start = feats["ts"].max() - pd.Timedelta(days=LIVE_DAYS)
    hist, live = feats[feats["ts"] <= live_start], feats[feats["ts"] > live_start]
    if len(live) < MIN_LIVE:
        return [], "insufficient live data"
    if len(hist) < MIN_HISTORY:
        return [], "insufficient history"
    if simulate:
        live = simulate_shift(live)
    rows = []
    for f in DRIFT_FEATURES:
        h, l = hist[f].dropna().to_numpy(), live[f].dropna().to_numpy()
        null = null_psis(h, len(l), NULL_STEP)
        thr = max(PSI_FLOOR, float(np.quantile(null, NULL_QUANTILE))) if len(null) >= 10 else None
        score = psi(h, l)
        rows.append(dict(metric=f, score=score, threshold=thr, flagged=bool(thr is not None and score >= thr)))
    return rows, "earlier history (alarm level = 99th percentile of ordinary 7-day windows)"


def _naive_errors(feats, m):
    """Error of the persistence forecast (same hour 24 h earlier) at every hour of the history."""
    f = feats.sort_values("ts")
    if m == "wind_dir_deg":
        a = np.degrees(np.arctan2(f["wind_sin"], f["wind_cos"])).to_numpy() % 360
        return np.abs((a[24:] - a[:-24] + 180) % 360 - 180)
    s = f[m].to_numpy(float)
    e = s[24:] - s[:-24]
    return np.where(s[24:] > 0, e, np.nan) if m == "uv_index" else e        # UV: daytime hours only


def _rmse(x):
    x = x[~np.isnan(x)]
    return float(np.sqrt(np.mean(x ** 2))) if len(x) >= 10 else float("nan")


def ratio_threshold(feats, m, step=24):
    """Alarm level for the error ratio of metric m: 99th percentile of (7-day error / preceding
    28-day error) over the history, never below RATIO_FLOOR."""
    e = _naive_errors(feats, m)
    ratios = []
    for end in range(RECENT_ROWS + REFERENCE_ROWS, len(e) + 1, step):
        recent = _rmse(e[end - RECENT_ROWS:end])
        ref = _rmse(e[end - RECENT_ROWS - REFERENCE_ROWS:end - RECENT_ROWS])
        if ref > 0 and not np.isnan(recent):
            ratios.append(recent / ref)
    return max(RATIO_FLOOR, float(np.quantile(ratios, RATIO_QUANTILE))) if len(ratios) >= 20 else RATIO_FLOOR


def model_drift(ledger, feats, val_scores, now):
    """Recent error of the issued forecasts vs the champion's validation error."""
    feats = feats.sort_values("ts")
    end = min(now, feats["ts"].max())
    start = end - pd.Timedelta(days=LIVE_DAYS)
    act = feats.assign(ts=pd.to_datetime(feats["ts"], utc=True).astype("datetime64[ns, UTC]")).set_index("ts")
    led = ledger.assign(ts=pd.to_datetime(ledger["ts"], utc=True).astype("datetime64[ns, UTC]"))
    led = led[(led["ts"] > start) & (led["ts"] <= end)]
    rows = []
    for m in MODEL_METRICS:
        l = led[led["metric"] == m].drop_duplicates("ts").set_index("ts")["forecast"]
        idx = l.index.intersection(act.index)
        val = val_scores.get(m)
        thr = ratio_threshold(feats, m)
        row = dict(metric=m, score=float("nan"), threshold=thr, n=int(len(idx)), flagged=False, insufficient=True)
        if len(idx) >= MIN_MODEL_ROWS and val:
            f = l.loc[idx].to_numpy(float)
            if m == "wind_dir_deg":
                a = np.degrees(np.arctan2(act.loc[idx, "wind_sin"], act.loc[idx, "wind_cos"])) % 360
                e = np.abs((f - a.to_numpy(float) + 180) % 360 - 180)
            else:
                a = act.loc[idx, m].to_numpy(float)
                e = (f - a)[a > 0] if m == "uv_index" else f - a       # UV: daytime hours only
            if len(e) >= MIN_MODEL_ROWS // 2:
                recent = float(np.sqrt(np.mean(e ** 2)))
                row.update(score=recent / float(val), recent=recent, val=float(val), n=int(len(e)),
                           flagged=bool(recent / float(val) >= thr), insufficient=False)
        rows.append(row)
    return rows
