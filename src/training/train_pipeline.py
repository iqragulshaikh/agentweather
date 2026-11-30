"""Day 13b: the daily training pipeline.

  python -m src.training.train_pipeline --registry local --init      # very first run
  python -m src.training.train_pipeline --registry local             # every day
  python -m src.training.train_pipeline --registry hopsworks --refresh-data

Flags: --registry local|hopsworks   where champions live (local = ./registry_local)
       --init            no champions registered yet (first run)
       --force-refresh   refit and register every champion now (the Drift Agent uses this)
       --refresh-data    re-export features and targets from Hopsworks first
       quick             faster LSTM (smoke test)

Per metric: (1) score every family and the naive baseline on the last 28 days, (2) decide
with champion.decide(), (3) refit the champion on ALL rows and register a new version only
when the champion changed, or its weights are older than REFRESH_DAYS, or --force-refresh.
"""
import argparse
import json
import runpy
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.training.bundles import (fit_bundle, fit_precip_bundle, fit_rain_bundle, make_meta,
                                  write_artifact)
from src.training.champion import decide
from src.training.data import load
from src.training.registry import PREFIX, open_registry
from src.training.scoreboard import CANDIDATES, GAP, VAL_DAYS, candidate_name, compute_scoreboard

REFRESH_DAYS = 7          # refit the champion's weights at least this often
MIN_RAIN_EVENTS = 10      # fewer rainy hours in the window = rain cannot be validated
CFG = {m: {candidate_name(f, p, l): (f, p, l) for f, p, l in c} for m, c in CANDIDATES.items()}


def rain_rows(labeled, X):
    """Rain probability on the same window. Score = Brier (lower is better); the baseline
    row 'naive' is climatology (always the training base rate)."""
    n = len(labeled)
    va = np.arange(n - VAL_DAYS * 24, n)
    tr = np.arange(0, va[0] - GAP)
    y = labeled["target_rain"].astype(int).to_numpy()
    mm = labeled["target_precip_mm"].to_numpy()
    h = len(va) // 2
    inten = mm[tr][y[tr] == 1].mean() if y[tr].sum() else 0.0
    clim_mse = np.mean((mm[va] - mm[tr].mean()) ** 2)

    models = {
        "logreg_C0.1": ("logreg", lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))),
        "rf": ("rf", lambda: RandomForestClassifier(n_estimators=100, min_samples_leaf=10,
                                                    max_features=0.33, n_jobs=-1, random_state=42)),
    }
    probs = {"naive": np.full(len(va), y[tr].mean())}
    for name, (_, make) in models.items():
        probs[name] = make().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]

    def brier(p, s):
        return float(np.mean((p[s] - y[va][s]) ** 2))

    rows = []
    for name, p in probs.items():
        rows.append(dict(metric="rain_prob", candidate=name,
                         family="naive" if name == "naive" else models[name][0],
                         group="baseline" if name == "naive" else "classical ML",
                         rmse=brier(p, slice(None)), mae=np.nan,
                         rmse_h1=brier(p, slice(0, h)), rmse_h2=brier(p, slice(h, None)),
                         precip_skill=np.nan if name == "naive"
                         else float(1 - np.mean((mm[va] - p * inten) ** 2) / clim_mse)))
    df = pd.DataFrame(rows)
    nv = df[df.candidate == "naive"].iloc[0]
    df["gain_pct"] = (1 - df["rmse"] / nv["rmse"]) * 100          # = Brier skill score x 100
    df["halves_better"] = (df["rmse_h1"] < nv["rmse_h1"]).astype(int) + (df["rmse_h2"] < nv["rmse_h2"]).astype(int)
    return df, int(y[va].sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default="local", choices=["local", "hopsworks"])
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--force-refresh", action="store_true")
    ap.add_argument("--refresh-data", action="store_true")
    args, _ = ap.parse_known_args()

    if args.refresh_data:
        runpy.run_module("src.features.export_dataset", run_name="__main__")
    reg = open_registry(args.registry)
    labeled, X, feats = load()
    meta = make_meta(labeled)
    window = f"{labeled.loc[len(labeled) - VAL_DAYS * 24, 'ts']:%Y-%m-%d} -> {labeled['ts'].iloc[-1]:%Y-%m-%d}"
    print(f"validation window: {window}")

    sb = compute_scoreboard()
    rain_df, events = rain_rows(labeled, X)
    summary = []

    for metric in list(CANDIDATES) + ["rain_prob"]:
        name = PREFIX + metric
        cur = reg.latest(name, allow_missing=args.init)
        info = json.loads((cur / "champion.json").read_text()) if cur else None
        champion = info["candidate"] if info else None
        is_rain = metric == "rain_prob"
        rows = rain_df if is_rain else sb[sb.metric == metric]

        if is_rain and events < MIN_RAIN_EVENTS:
            new = champion or "logreg_C0.1"
            dec = dict(new=new, action="initial" if champion is None else "keep", changed=new != champion,
                       naive_rmse=float(rows.loc[rows.candidate == "naive", "rmse"].iloc[0]),
                       deployment_gap=None,
                       reason=f"only {events} rainy hours in the window, rain cannot be validated now"
                              + ("; initial champion chosen from offline cross-validation (Day 11)"
                                 if champion is None else "; champion kept"))
        else:
            dec = decide(rows, champion, {"logreg", "rf"} if is_rain else {"ridge", "rf"},
                         min_gain=5.0 if is_rain else 2.0)

        age = (time.time() - info["registered_at"]) / 86400 if info else None
        refresh = info is None or dec["changed"] or args.force_refresh or age >= REFRESH_DAYS
        version = None
        if refresh:
            new = dec["new"]
            if is_rain:
                bundle = fit_rain_bundle(new, labeled, X, feats, meta)
                family, params, lam = ("naive" if new == "naive" else rows.loc[rows.candidate == new, "family"].iloc[0]), {}, None
            else:
                family, params, lam = ("naive", {}, 0.0) if new == "naive" else CFG[metric][new]
                bundle = fit_bundle(metric, family, params, lam, labeled, X, feats, meta)
            r = rows[rows.candidate == new].iloc[0]
            new_info = dict(candidate=new, family=family, params=params, lam=lam,
                            val_score=float(r["rmse"]), naive_score=dec["naive_rmse"],
                            gain_pct=float(r["gain_pct"]), halves_better=int(r["halves_better"]),
                            window=window, action=dec["action"], reason=dec["reason"],
                            deployment_gap=dec.get("deployment_gap"), registered_at=time.time(),
                            trained_through=meta["data_to"], n_rows=meta["n_rows"])
            with tempfile.TemporaryDirectory() as d:
                write_artifact(bundle, new_info, Path(d))
                version = reg.register(name, Path(d), metrics=dict(
                    registered_at=new_info["registered_at"], val_score=new_info["val_score"],
                    naive_score=new_info["naive_score"], gain_pct=new_info["gain_pct"]),
                    description=f"{metric}: {new} ({dec['action']}) - {dec['reason']}")
            if is_rain:                                     # precipitation (mm) rides on the rain model
                pinfo = dict(candidate="p_rain_x_intensity", family="derived", params={}, lam=None,
                             precip_skill_vs_clim=float(r["precip_skill"]) if pd.notna(r["precip_skill"]) else None,
                             indicative_only=not (pd.notna(r["precip_skill"]) and r["precip_skill"] > 0),
                             window=window, action="refresh", reason="refit together with the rain model",
                             registered_at=time.time(), trained_through=meta["data_to"], n_rows=meta["n_rows"])
                with tempfile.TemporaryDirectory() as d:
                    write_artifact(fit_precip_bundle(labeled, meta), pinfo, Path(d))
                    reg.register(PREFIX + "precip_mm", Path(d),
                                 metrics=dict(registered_at=pinfo["registered_at"]),
                                 description="precipitation (mm) = P(rain) x mean intensity (indicative)")

        summary.append(dict(metric=metric, old=champion or "-", new=dec["new"], action=dec["action"],
                            registered=("v" + str(version)) if refresh else "no change",
                            challenger=dec.get("challenger"), gap=dec.get("deployment_gap"),
                            reason=dec["reason"]))

    s = pd.DataFrame(summary)
    pd.set_option("display.width", 250, "display.max_colwidth", 90)
    print("\n=== DAILY RUN SUMMARY ===")
    print(s[["metric", "old", "new", "action", "registered"]].to_string(index=False))
    print("\nReasons:")
    for _, row in s.iterrows():
        print(f"  {row['metric']:14s} {row['reason']}")
    gaps = s.dropna(subset=["gap"])
    for _, row in gaps.iterrows():
        print(f"  DEPLOYMENT GAP {row['metric']}: {row['gap']} is clearly better but cannot be served yet")
    Path("docs/results").mkdir(parents=True, exist_ok=True)
    s.to_csv("docs/results/day13b_run_summary.csv", index=False)
    return s


if __name__ == "__main__":
    main()