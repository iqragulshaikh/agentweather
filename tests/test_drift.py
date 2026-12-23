"""Tests for the Drift Agent, the GitHub helpers and the workflow files.  python -m pytest -q"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from test_agents import NOW, make_deps, make_features, smart_transport

from src.agents import github
from src.agents.drift import data_drift, model_drift, psi
from src.agents.graph import run_once


# ----------------------------------------------------------------------------- helpers
def long_features(days=375, end="2026-12-14 08:00", seed=1):
    """A year-plus of stable hourly data (daily cycle + noise, no trend)."""
    n = days * 24
    ts = pd.date_range(end=end, periods=n, freq="h", tz="UTC")
    rng = np.random.default_rng(seed)
    h = ts.hour.to_numpy()
    base = make_features(end=end, n=n)
    base["ts"] = ts
    cyc = np.sin(2 * np.pi * (h - 8) / 24)
    base["aqi"] = 90 + 8 * cyc + rng.normal(0, 6, n)
    base["pm2_5"] = 30 + 5 * cyc + rng.normal(0, 4, n)
    base["pm10"] = 60 + 8 * cyc + rng.normal(0, 6, n)
    base["humidity"] = 55 - 12 * cyc + rng.normal(0, 5, n)
    base["cloud_pct"] = np.clip(20 + rng.normal(0, 10, n), 0, 100)
    return base


class Recorder:
    def __init__(self, status="sent"):
        self.calls, self.status = [], status

    def __call__(self, *args):
        self.calls.append(args)
        return self.status


# ----------------------------------------------------------------------------- data drift
def test_psi_is_small_for_the_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 2000)
    assert psi(ref, rng.normal(0, 1, 500)) < 0.1
    assert psi(ref, rng.normal(1.5, 1, 500)) > 0.25
    assert psi(np.ones(100), np.ones(50)) == 0.0                   # constant feature: no PSI


def test_stable_data_raises_no_data_drift_flag():
    rows, how = data_drift(long_features())
    assert "99th percentile" in how and len(rows) == 8
    assert not any(r["flagged"] for r in rows)
    assert all(r["threshold"] >= 0.25 for r in rows)


def test_a_shifted_live_window_is_flagged_on_several_features():
    rows, _ = data_drift(long_features(), simulate=True)
    flagged = {r["metric"] for r in rows if r["flagged"]}
    assert {"aqi", "pm2_5", "pm10", "humidity"} <= flagged


def ar1(n, phi, rng):
    e = rng.normal(0, np.sqrt(1 - phi ** 2), n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def test_strongly_autocorrelated_stable_data_does_not_raise_false_alarms():
    """Regression test: real weather is autocorrelated. A fixed PSI/KS rule flagged 66-96% of
    windows of such data; the history-calibrated rule must stay quiet."""
    rng = np.random.default_rng(5)
    feats = long_features()
    for col, phi in [("pressure_hpa", 0.99), ("cloud_pct", 0.95), ("humidity", 0.97), ("aqi", 0.98),
                     ("pm2_5", 0.97), ("pm10", 0.97), ("temp_c", 0.99), ("wind_speed_ms", 0.9)]:
        feats[col] = 50 + 10 * ar1(len(feats), phi, rng)
    rows, _ = data_drift(feats)
    assert len(rows) == 8 and sum(r["flagged"] for r in rows) <= 1        # 99th-percentile alarm level


def test_too_little_history_is_reported_not_guessed():
    rows, how = data_drift(long_features(days=3))
    assert rows == [] and "insufficient" in how


# ----------------------------------------------------------------------------- model drift
def ledger_and_feats(noise_scale, n_hours=120):
    feats = long_features(days=30)
    end = feats["ts"].max()
    ts = feats["ts"][feats["ts"] > end - pd.Timedelta(hours=n_hours)]
    rng = np.random.default_rng(3)
    rows = []
    act = feats.set_index("ts")
    for m in ["aqi", "temp_c", "humidity", "uv_index", "wind_speed_ms"]:
        a = act.loc[ts, m].to_numpy()
        rows.append(pd.DataFrame(dict(ts=ts, metric=m, forecast=a + rng.normal(0, noise_scale, len(ts)))))
    ang = np.degrees(np.arctan2(act.loc[ts, "wind_sin"], act.loc[ts, "wind_cos"])) % 360
    rows.append(pd.DataFrame(dict(ts=ts, metric="wind_dir_deg", forecast=(ang + rng.normal(0, noise_scale, len(ts))) % 360)))
    return pd.concat(rows, ignore_index=True), feats


def test_model_drift_compares_recent_error_with_validation_error():
    val = {m: 1.0 for m in ["aqi", "temp_c", "humidity", "uv_index", "wind_speed_ms", "wind_dir_deg"]}
    ledger, feats = ledger_and_feats(noise_scale=1.0)
    ok = {r["metric"]: r for r in model_drift(ledger, feats, val, feats["ts"].max())}
    assert not any(r["flagged"] for r in ok.values())
    assert 0.7 < ok["aqi"]["score"] < 1.4                         # about the validation error

    ledger, feats = ledger_and_feats(noise_scale=3.0)
    bad = {r["metric"]: r for r in model_drift(ledger, feats, val, feats["ts"].max())}
    assert bad["aqi"]["flagged"] and bad["temp_c"]["flagged"] and bad["aqi"]["score"] > 2.5


def test_model_drift_alarm_level_follows_the_natural_variability_of_the_errors():
    from src.agents.drift import ratio_threshold
    rng = np.random.default_rng(2)
    calm = long_features()
    spiky = long_features()
    n = len(spiky)
    regime = np.repeat(rng.uniform(0.3, 3.0, n // 168 + 1), 168)[:n]      # error level changes week by week
    spiky["aqi"] = 90 + rng.normal(0, 1, n) * regime * 10
    assert ratio_threshold(calm, "aqi") == 1.5                              # stable: the floor applies
    assert ratio_threshold(spiky, "aqi") > 1.8                              # unstable: a higher bar


def test_model_drift_rows_carry_their_own_alarm_level():
    ledger, feats = ledger_and_feats(noise_scale=1.0)
    rows = model_drift(ledger, feats, {"aqi": 1.0}, feats["ts"].max())
    assert all(r["threshold"] >= 1.5 for r in rows)


def test_model_drift_needs_enough_matured_forecasts():
    ledger, feats = ledger_and_feats(noise_scale=1.0, n_hours=10)
    rows = model_drift(ledger, feats, {"aqi": 1.0}, feats["ts"].max())
    assert all(r["insufficient"] and not r["flagged"] for r in rows)


# ----------------------------------------------------------------------------- the agent
def make_drift_deps(tmp_path, simulate=False, notify=None, trainer=None):
    deps = make_deps(tmp_path, smart_transport, features=long_features(), now=NOW)
    deps.notify, deps.trigger_training, deps.simulate_drift = notify, trainer, simulate
    return deps


def test_stable_data_runs_the_check_without_alerting_the_team(tmp_path):
    notify, trainer = Recorder(), Recorder()
    deps = make_drift_deps(tmp_path, notify=notify, trainer=trainer)
    final, state = run_once(deps)
    assert notify.calls == [] and trainer.calls == [] and state["drift"]["triggered"] is False
    log = deps.store.read("drift_log")
    assert len(log) == 8 + 6 and set(log["drift_type"]) == {"data", "model"}
    assert (log[log["drift_type"] == "model"]["action"] == "insufficient_data").all()   # empty ledger
    assert (log[log["drift_type"] == "data"]["action"] == "none").all()


def test_drift_alerts_the_team_starts_training_and_is_rate_limited(tmp_path):
    notify, trainer = Recorder(), Recorder()
    deps = make_drift_deps(tmp_path, simulate=True, notify=notify, trainer=trainer)
    final, state = run_once(deps)
    assert len(notify.calls) == 1 and len(trainer.calls) == 1
    title, body = notify.calls[0]
    assert "Drift detected" in title and "aqi" in body and "extra training run" in body
    d = state["drift"]
    assert d["triggered"] and d["alert_team"] == "sent" and d["trigger_training"] == "sent"
    log = deps.store.read("drift_log")
    flagged = log[log["action"].str.startswith("alert_team")]
    assert len(flagged) >= 3 and flagged["action"].str.contains("trigger_training: sent").all()
    assert (flagged["score"] >= flagged["threshold"]).all() and (flagged["threshold"] >= 0.25).all()

    deps2 = make_drift_deps(tmp_path, simulate=True, notify=notify, trainer=trainer)
    deps2.now = lambda: NOW + pd.Timedelta(hours=3)
    _, state2 = run_once(deps2)
    assert len(notify.calls) == 1 and len(trainer.calls) == 1             # nothing new within 24 h
    assert "rate-limited" in state2["drift"]["alert_team"] and state2["drift"]["last_issue_ts"] == d["last_issue_ts"]


def test_a_failed_github_call_is_logged_and_retried_next_run(tmp_path):
    deps = make_drift_deps(tmp_path, simulate=True, notify=Recorder("failed (HTTP 403)"), trainer=Recorder("skipped (no token)"))
    _, state = run_once(deps)
    assert state["drift"]["alert_team"] == "failed (HTTP 403)" and state["drift"]["last_issue_ts"] is None
    log = deps.store.read("drift_log")
    flagged = log[log["action"].str.startswith("alert_team")]
    assert len(flagged) >= 3 and flagged["action"].str.contains("alert_team: failed \\(HTTP 403\\)").all()


# ----------------------------------------------------------------------------- GitHub helpers
class FakeResponse:
    def __init__(self, status):
        self.status_code = status


def test_github_helpers(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_REPOSITORY", raising=False)
    assert github.open_issue("t", "b").startswith("skipped")
    monkeypatch.setenv("GITHUB_TOKEN", "tok")
    monkeypatch.setenv("GITHUB_REPOSITORY", "me/agentweather")
    sent = []

    def fake_post(url, json, timeout, headers):
        sent.append((url, json, headers["Authorization"]))
        return FakeResponse(201 if url.endswith("/issues") else 204)

    monkeypatch.setattr(github.requests, "post", fake_post)
    assert github.open_issue("Drift", "body") == "sent"
    assert github.trigger_training() == "sent"
    assert sent[0][0] == "https://api.github.com/repos/me/agentweather/issues" and sent[0][2] == "Bearer tok"
    assert sent[1][0].endswith("/actions/workflows/daily-training.yml/dispatches")
    assert sent[1][1] == {"ref": "main", "inputs": {"force_refresh": "true"}}
    monkeypatch.setattr(github.requests, "post", lambda *a, **k: FakeResponse(403))
    assert github.open_issue("t", "b") == "failed (HTTP 403)"

    def boom(*a, **k):
        raise github.requests.ConnectionError("down")

    monkeypatch.setattr(github.requests, "post", boom)
    assert github.trigger_training() == "failed (ConnectionError)"


# ----------------------------------------------------------------------------- workflow files
WF = Path(".github/workflows")


def load(name):
    doc = yaml.safe_load((WF / name).read_text())
    doc["on"] = doc.get("on", doc.get(True))            # YAML 1.1 reads the key `on` as True
    return doc


def step_text(job, name_part):
    return json.dumps([s for s in job["steps"] if name_part in s.get("name", "")])


def test_hourly_workflow_isolates_ingestion_from_the_agents():
    wf = load("hourly-ingestion.yml")
    assert wf["on"]["schedule"][0]["cron"] == "7 * * * *"
    assert wf["on"]["workflow_dispatch"]["inputs"]["simulate_drift"]["type"] == "boolean"
    assert wf["concurrency"]["cancel-in-progress"] is False
    assert wf["permissions"]["issues"] == "write" and wf["permissions"]["actions"] == "write"
    ingest, agents = wf["jobs"]["ingest"], wf["jobs"]["agents"]
    # ingestion: small proven requirements only, so nothing new can stop the data flowing
    assert "requirements-ingest.txt" in step_text(ingest, "Install") and "requirements-agents" not in json.dumps(ingest)
    assert "run_pipeline 14" in step_text(ingest, "Ingest")
    assert {"OPENWEATHER_API_KEY", "HOPSWORKS_API_KEY", "HOPSWORKS_PROJECT"} <= set(ingest["env"])
    # agents: need ingestion but run even when it failed
    assert agents["needs"] == "ingest" and "cancelled" in agents["if"]
    assert "requirements-agents.txt" in step_text(agents, "Install")
    assert "src.agents.run --mode hopsworks" in step_text(agents, "Agents")
    assert "--max-age-hours 36" in step_text(agents, "Freshness") and "cancelled" in step_text(agents, "Freshness")
    assert {"HOPSWORKS_API_KEY", "HOPSWORKS_PROJECT", "GROQ_API_KEY", "GITHUB_TOKEN"} <= set(agents["env"])


def test_daily_training_workflow_can_be_started_by_the_drift_agent():
    wf = load("daily-training.yml")
    assert wf["on"]["schedule"][0]["cron"] == "30 1 * * *"
    assert wf["on"]["workflow_dispatch"]["inputs"]["force_refresh"]["type"] == "boolean"
    job = wf["jobs"]["train"]
    assert "requirements-train.txt" in step_text(job, "Install") and "whl/cpu" in step_text(job, "Install")
    assert "train_pipeline --registry hopsworks --refresh-data" in step_text(job, "Train")
    assert "--force-refresh" in step_text(job, "Train")


def test_the_dispatch_name_used_by_the_drift_agent_matches_the_workflow_file():
    import inspect
    assert "daily-training.yml" in inspect.signature(github.trigger_training).parameters["workflow"].default
    assert (WF / "daily-training.yml").exists()
