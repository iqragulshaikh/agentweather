"""Day 13a: train and score every model family on ONE recent validation window.

Families: classical ML (Ridge, Random Forest), statistical (SARIMAX, rolling refit),
deep learning (LSTM), plus the naive baseline ("same hour 24 h ago").
This is the comparison the daily training job will repeat.

  python -m src.training.scoreboard quick    # LSTM with 1 seed / 8 epochs
  python -m src.training.scoreboard
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.training import day10_lstm as lstm_mod
from src.training.data import load
from src.training.day9_sarimax import design, fit_forecast

VAL_DAYS, GAP = 28, 24                     # validation window = last 28 days, 24 h gap before it
WINDOW, STEP = 24 * 60, 24 * 7             # SARIMAX: refit weekly on the last 60 days
MIN_GAIN_PCT = 2.0                         # a model must beat naive by this much ...
FAMILY = {"ridge": "classical ML", "rf": "classical ML",
          "sarimax_roll": "statistical", "lstm": "deep learning"}

ALL_COMPS = ["aqi", "humidity", "temp_c", "wind_speed_ms", "uv_index", "wind_sin", "wind_cos"]
COMPS = {"aqi": ["aqi"], "humidity": ["humidity"], "temp_c": ["temp_c"],
         "wind_speed_ms": ["wind_speed_ms"], "uv_index": ["uv_index"],
         "wind_dir_deg": ["wind_sin", "wind_cos"]}
CLIP = {"aqi": (0, None), "humidity": (0, 100), "temp_c": (None, None),
        "wind_speed_ms": (0, None), "uv_index": (0, None)}

# (family, params, lambda): the best setting of each family from the offline study
# (Days 8-11). Untested combinations (UV / wind direction for SARIMAX and LSTM) use
# a neutral lambda and are judged by the validation window like everything else.
CANDIDATES = {
    "aqi":           [("ridge", {"alpha": 1000}, .75), ("rf", {}, .25), ("sarimax_roll", {}, .25), ("lstm", {}, .75)],
    "humidity":      [("ridge", {"alpha": 1000}, .5),  ("rf", {}, .5),  ("sarimax_roll", {}, .25), ("lstm", {}, .75)],
    "temp_c":        [("ridge", {"alpha": 10}, .25),   ("rf", {}, .25), ("sarimax_roll", {}, .25), ("lstm", {}, .5)],
    "wind_speed_ms": [("ridge", {"alpha": 100}, .5),   ("rf", {}, .5),  ("sarimax_roll", {}, .5),  ("lstm", {}, .75)],
    "uv_index":      [("ridge", {"alpha": 10}, 1.0),   ("rf", {}, 1.0), ("sarimax_roll", {}, .5),  ("lstm", {}, .75)],
    "wind_dir_deg":  [("ridge", {"alpha": 100}, .75),  ("rf", {}, .5),  ("sarimax_roll", {}, .5),  ("lstm", {}, .75)],
}


def rms(x):
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else float("nan")


def compute_scoreboard():
    labeled, X, feats = load()
    n = len(labeled)
    now = {c: labeled[c].to_numpy(float) for c in ALL_COMPS}
    tgt = {c: labeled["target_" + c].to_numpy(float) for c in ALL_COMPS}
    XD = design(labeled["ts"].dt.hour.to_numpy())
    va = np.arange(n - VAL_DAYS * 24, n)
    tr = np.arange(0, va[0] - GAP)
    print(f"{n} labelled rows | train {len(tr)} rows | validation {len(va)} rows: "
          f"{labeled.loc[va[0], 'ts']:%Y-%m-%d} -> {labeled.loc[va[-1], 'ts']:%Y-%m-%d}")

    def change(comps):
        return np.column_stack([tgt[c] - now[c] for c in comps])

    def now_va(comps):
        return np.column_stack([now[c][va] for c in comps])

    # ---- one prediction function per family; each returns the forecast LEVEL (lambda = 1)
    def pred_ridge(comps, alpha):
        m = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(X.iloc[tr], change(comps)[tr])
        return now_va(comps) + m.predict(X.iloc[va]).reshape(len(va), -1)

    def pred_rf(comps):
        ch = change(comps)[tr]
        m = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, max_features=0.33,
                                  n_jobs=-1, random_state=42)
        m.fit(X.iloc[tr], ch[:, 0] if ch.shape[1] == 1 else ch)
        return now_va(comps) + m.predict(X.iloc[va]).reshape(len(va), -1)

    def pred_sarimax(comps):
        cols = []
        for c in comps:
            fc = np.empty(len(va))
            for i in range(0, len(va), STEP):
                chunk = va[i:i + STEP]
                end = chunk[0] - GAP
                fc[i:i + len(chunk)], _ = fit_forecast(now[c], XD, np.arange(end - WINDOW, end), chunk)
            cols.append(fc)
        return np.column_stack(cols)

    def run_lstm():                       # one joint network for all 7 components
        L = lstm_mod.L
        F = labeled[lstm_mod.SEQ_COLS].astype("float64").copy()
        F["precip_mm"] = np.log1p(F["precip_mm"])
        CH = change(ALL_COMPS)
        n_es = max(int(0.1 * len(tr)), 300)
        es = tr[-n_es:]
        fit = tr[:-(n_es + GAP)]
        fit = fit[fit >= L - 1]
        W = lstm_mod.build_windows(F, fit)
        take = lambda r: W[r - (L - 1)]
        sc = CH[fit].std(axis=0)
        Ys = (CH / sc).astype(np.float32)
        pred_s, ep, best = lstm_mod.train_predict(take(fit), Ys[fit], take(es), Ys[es], take(va))
        dp = pred_s * sc
        print(f"  LSTM: epochs {ep}, early-stop loss {np.round(best, 3)}")
        return {c: now[c][va] + dp[:, j] for j, c in enumerate(ALL_COMPS)}

    # ---- scoring
    def transform(metric, P):
        if metric == "wind_dir_deg":
            return np.degrees(np.arctan2(P[:, 0], P[:, 1])) % 360
        lo, hi = CLIP[metric]
        p = P[:, 0]
        return p if lo is None and hi is None else np.clip(p, lo, hi)

    def errors(metric, pred):
        if metric == "wind_dir_deg":
            y = np.degrees(np.arctan2(tgt["wind_sin"][va], tgt["wind_cos"][va])) % 360
            return np.abs((pred - y + 180) % 360 - 180), np.ones(len(y), bool)
        y = tgt[metric][va]
        return pred - y, ((y > 0) if metric == "uv_index" else np.ones(len(y), bool))

    rows = []

    def add(metric, name, family, P):
        e, ok = errors(metric, transform(metric, P))
        h = len(e) // 2
        rows.append(dict(metric=metric, candidate=name, family=family,
                         group=FAMILY.get(family, "baseline"),
                         rmse=rms(e[ok]), mae=float(np.mean(np.abs(e[ok]))),
                         rmse_h1=rms(e[:h][ok[:h]]), rmse_h2=rms(e[h:][ok[h:]])))

    t0 = time.time()
    lstm_levels = run_lstm()
    print(f"LSTM done ({(time.time() - t0) / 60:.1f} min)")
    for metric, cands in CANDIDATES.items():
        comps = COMPS[metric]
        N = now_va(comps)
        add(metric, "naive", "naive", N)
        for family, params, lam in cands:
            if family == "ridge":
                lvl = pred_ridge(comps, **params)
            elif family == "rf":
                lvl = pred_rf(comps)
            elif family == "sarimax_roll":
                lvl = pred_sarimax(comps)
            else:
                lvl = np.column_stack([lstm_levels[c] for c in comps])
            add(metric, candidate_name(family, params, lam), family, N + lam * (lvl - N))
        print(f"{metric} done ({(time.time() - t0) / 60:.1f} min)")

    sb = pd.DataFrame(rows)
    nv = sb[sb.candidate == "naive"].set_index("metric")
    sb["gain_pct"] = (1 - sb["rmse"] / sb["metric"].map(nv["rmse"])) * 100
    sb["halves_better"] = ((sb["rmse_h1"] < sb["metric"].map(nv["rmse_h1"])).astype(int)
                           + (sb["rmse_h2"] < sb["metric"].map(nv["rmse_h2"])).astype(int))
    return sb


def candidate_name(family, params, lam):
    tag = f"_a{params['alpha']}" if "alpha" in params else ""
    return f"{family}{tag}|lam={lam}"


def report(sb):
    nv = sb[sb.candidate == "naive"].set_index("metric")
    Path("docs/results").mkdir(parents=True, exist_ok=True)
    sb.to_csv("docs/results/day13_scoreboard.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n=== SCOREBOARD (RMSE on the validation window; wind direction in degrees; "
          "UV on daytime hours) ===")
    for metric, g in sb.groupby("metric", sort=False):
        print(f"\n{metric}")
        print(g.sort_values("rmse")[["candidate", "group", "rmse", "mae", "gain_pct", "halves_better"]]
              .round(3).to_string(index=False))

    print("\n=== BEST OF EACH FAMILY (RMSE) ===")
    fam = sb[sb.family != "naive"].loc[lambda d: d.groupby(["metric", "group"])["rmse"].idxmin()]
    t = fam.pivot(index="metric", columns="group", values="rmse")
    t["naive"] = nv["rmse"]
    print(t.round(3).to_string())

    print(f"\n=== WINNER PER METRIC (rule: gain >= {MIN_GAIN_PCT}% and better than naive in both halves) ===")
    win = sb[sb.family != "naive"].loc[lambda d: d.groupby("metric")["rmse"].idxmin()].set_index("metric")
    win["decision"] = np.where((win["gain_pct"] >= MIN_GAIN_PCT) & (win["halves_better"] == 2),
                               "MODEL", "naive baseline")
    print(win[["candidate", "group", "rmse", "gain_pct", "halves_better", "decision"]].round(3).to_string())


def main():
    report(compute_scoreboard())


if __name__ == "__main__":
    main()