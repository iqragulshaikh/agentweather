"""Fit a champion on ALL labelled rows and write its artifact folder."""
import datetime as dt
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# metric -> (kind used by predict.py, target components, clip)
SPEC = {
    "aqi": ("change", ["aqi"], (0, None)),
    "humidity": ("change", ["humidity"], (0, 100)),
    "temp_c": ("change", ["temp_c"], (None, None)),
    "wind_speed_ms": ("change", ["wind_speed_ms"], (0, None)),
    "uv_index": ("change", ["uv_index"], (0, None)),
    "wind_dir_deg": ("wind_dir", ["wind_sin", "wind_cos"], None),
}


def make_meta(labeled):
    return dict(trained_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                n_rows=int(len(labeled)), sklearn=sklearn.__version__,
                data_from=str(labeled["ts"].min()), data_to=str(labeled["ts"].max()))


def _regressor(family, params):
    if family == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=params["alpha"]))
    return RandomForestRegressor(n_estimators=100, min_samples_leaf=5, max_features=0.33,
                                 n_jobs=-1, random_state=42)


def fit_bundle(metric, family, params, lam, labeled, X, feats, meta):
    kind, comps, clip = SPEC[metric]
    b = dict(metric=metric, kind=kind, features=feats, lam=lam, **meta)
    if kind == "change":
        b.update(now_col=comps[0], clip=clip)
    if family == "naive":                                   # "same hour 24 h ago"
        b.update(model=None, use_model=False)
        return b
    ch = np.column_stack([labeled["target_" + c].to_numpy() - labeled[c].to_numpy() for c in comps])
    y = ch[:, 0] if ch.shape[1] == 1 else ch
    b.update(model=_regressor(family, params).fit(X, y), use_model=True)
    return b


def fit_rain_bundle(candidate, labeled, X, feats, meta):
    y = labeled["target_rain"].astype(int)
    b = dict(metric="rain_prob", kind="rain_prob", features=feats, base_rate=float(y.mean()),
             thresholds={"possible": 0.1, "likely": 0.3}, **meta)
    if candidate == "logreg_C0.1":
        b["model"] = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)).fit(X, y)
    elif candidate == "rf":
        b["model"] = RandomForestClassifier(n_estimators=100, min_samples_leaf=10, max_features=0.33,
                                            n_jobs=-1, random_state=42).fit(X, y)
    else:                                                   # "naive" = climatology (base rate)
        b["model"] = None
    b["use_model"] = b["model"] is not None
    return b


def fit_precip_bundle(labeled, meta):
    """Precipitation (mm) = P(rain) x average amount in rainy hours."""
    rainy = labeled["target_rain"].astype(int) == 1
    intensity = float(labeled.loc[rainy, "target_precip_mm"].mean())
    return dict(metric="precip_mm", kind="precip", intensity=intensity, **meta)


def write_artifact(bundle, info, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, folder / "bundle.joblib", compress=3)
    (folder / "champion.json").write_text(json.dumps(info, indent=2, default=str))