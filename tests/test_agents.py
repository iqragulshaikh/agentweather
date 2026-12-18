"""Tests for the agent layer. Run:  python -m pytest -q"""
import json

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.agents.graph import run_once
from src.agents.llm import LLM
from src.agents.nodes import Deps
from src.agents.rules import evaluate
from src.agents.store import TABLES, LocalStore, normalize
from src.training.registry import LocalRegistry, load_champions

FEATS = ["aqi", "temp_c", "humidity", "uv_index", "wind_speed_ms", "wind_sin", "wind_cos",
         "pressure_hpa", "hour_sin", "hour_cos"]
CLIP = {"aqi": (0, None), "temp_c": (None, None), "humidity": (0, 100),
        "uv_index": (0, None), "wind_speed_ms": (0, None)}
NOW = pd.Timestamp("2026-12-14 08:30", tz="UTC")


# ----------------------------------------------------------------------------- helpers
def make_features(end="2026-12-14 08:00", n=100, aqi=90.0):
    ts = pd.date_range(end=end, periods=n, freq="h", tz="UTC")
    h = ts.hour.to_numpy()
    rng = np.random.default_rng(0)
    ang = rng.uniform(0, 2 * np.pi, n)
    return pd.DataFrame(dict(
        ts=ts, aqi=aqi + rng.normal(size=n), temp_c=25 + 5 * np.sin(2 * np.pi * (h - 8) / 24),
        humidity=60 - 15 * np.sin(2 * np.pi * (h - 8) / 24),
        uv_index=np.where((h >= 6) & (h <= 18), 5 * np.sin(np.pi * (h - 6) / 12), 0.0),
        wind_speed_ms=3 + rng.normal(size=n) * 0.3, wind_sin=np.sin(ang), wind_cos=np.cos(ang),
        pressure_hpa=1012 + rng.normal(size=n), hour_sin=np.sin(2 * np.pi * h / 24),
        hour_cos=np.cos(2 * np.pi * h / 24)))


def make_registry(path, naive=("temp_c", "aqi")):
    reg, df = LocalRegistry(path), make_features()
    X = df[FEATS]
    for metric in ["aqi", "humidity", "temp_c", "wind_speed_ms", "uv_index", "wind_dir_deg",
                   "rain_prob", "precip_mm"]:
        if metric in CLIP:
            use = metric not in naive
            b = dict(metric=metric, kind="change", lam=0.5, now_col=metric, clip=CLIP[metric],
                     features=FEATS, use_model=use,
                     model=make_pipeline(StandardScaler(), Ridge(10)).fit(X, df[metric].diff().fillna(0)) if use else None)
        elif metric == "wind_dir_deg":
            b = dict(metric=metric, kind="wind_dir", lam=0.5, features=FEATS, use_model=True,
                     model=make_pipeline(StandardScaler(), Ridge(10)).fit(X, np.column_stack([df.wind_sin.diff().fillna(0), df.wind_cos.diff().fillna(0)])))
        elif metric == "rain_prob":
            b = dict(metric=metric, kind="rain_prob", features=FEATS, model=None, base_rate=0.05, use_model=False)
        else:
            b = dict(metric=metric, kind="precip", intensity=0.2)
        folder = path / "tmp" / metric
        folder.mkdir(parents=True)
        joblib.dump(b, folder / "bundle.joblib")
        cand = "naive" if (metric in naive or metric in ("rain_prob", "precip_mm")) else "ridge_a10|lam=0.5"
        (folder / "champion.json").write_text(json.dumps(dict(candidate=cand)))
        reg.register("aw_" + metric, folder, {}, "test")
    return reg


def ok(content):
    return 200, json.dumps({"choices": [{"message": {"content": content}}]})


class Script:
    """Fake Groq transport: returns the scripted responses one by one."""
    def __init__(self, *responses):
        self.responses, self.models = list(responses), []

    def __call__(self, model, messages, timeout, key):
        self.models.append(model)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def smart_transport(model, messages, timeout, key):
    """Answers alert prompts with valid JSON for exactly the hazards asked, reports with prose."""
    prompt = messages[-1]["content"]
    if "Hazards:" in prompt:
        facts = json.loads(prompt.split("Hazards: ")[1])
        return ok(json.dumps({f["id"]: dict(
            general_public=f"LLM public advice for {f['hazard']}.",
            sensitive_groups=f"LLM sensitive-group advice for {f['hazard']}.",
            outdoor_workers=f"LLM worker advice for {f['hazard']}.") for f in facts}))
    return ok(" ".join(["Karachi will see a mild day with clear skies and light winds."] * 10))


def failing_transport(model, messages, timeout, key):
    return 500, "server error"


def make_deps(tmp_path, transport, now=NOW, features=None, key="k"):
    llm = LLM(models=["m1", "m2"], key=key, transport=transport, sleep=lambda s: None, now=lambda: now)
    reg = make_registry(tmp_path / "reg") if not (tmp_path / "reg").exists() else LocalRegistry(tmp_path / "reg")
    feats = make_features() if features is None else features
    return Deps(store=LocalStore(tmp_path / "store"), llm=llm, get_features=lambda: feats.copy(),
                get_champions=lambda: load_champions(reg), now=lambda: now)


def calm_forecast():
    ts = pd.date_range("2026-12-14 09:00", periods=24, freq="h", tz="UTC")
    return pd.DataFrame(dict(ts_target=ts, aqi=80.0, temp_c=25.0, humidity=50.0, uv_index=2.0,
                             wind_speed_ms=3.0, rain_prob=0.02))


# ----------------------------------------------------------------------------- rules
def test_no_alert_on_a_calm_forecast():
    assert evaluate(calm_forecast()) == []


def test_every_metric_can_alert_and_only_the_highest_rule_per_metric_is_reported():
    fc = calm_forecast()
    fc.loc[10:14, "aqi"] = 160           # unhealthy (>=151), not very unhealthy
    fc.loc[12:15, "temp_c"] = 39         # high heat (>=38)
    fc.loc[12:15, "humidity"] = 85       # would be heat_humid, but temp already has a higher rule
    fc.loc[3, "humidity"] = 10           # dry air
    fc.loc[16:17, "uv_index"] = 6.5
    fc.loc[5, "wind_speed_ms"] = 9
    fc.loc[20:22, "rain_prob"] = 0.35
    alerts = {a["metric"]: a for a in evaluate(fc)}
    assert set(alerts) == {"aqi", "temp_c", "humidity", "uv_index", "wind_speed_ms", "rain_prob"}
    assert alerts["aqi"]["rule"] == "aqi_unhealthy" and alerts["aqi"]["peak"] == 160 and alerts["aqi"]["hours"] == 5
    assert alerts["temp_c"]["rule"] == "heat_high"
    assert alerts["humidity"]["rule"] == "dry_air" and alerts["humidity"]["peak"] == 10
    assert alerts["uv_index"]["rule"] == "uv_high"
    assert alerts["rain_prob"]["rule"] == "rain_likely"
    levels = [a["level"] for a in evaluate(fc)]
    assert levels == sorted(levels, key=lambda l: -{"advisory": 1, "warning": 2, "severe": 3}[l])


def test_heat_humid_needs_both_conditions():
    fc = calm_forecast()
    fc.loc[5:8, "temp_c"] = 33
    assert evaluate(fc) == []                       # hot but not humid
    fc.loc[6:7, "humidity"] = 85
    a = evaluate(fc)
    assert [x["rule"] for x in a] == ["heat_humid"] and a[0]["hours"] == 2


def test_alert_id_is_stable_for_the_same_event():
    fc = calm_forecast()
    fc.loc[4:6, "aqi"] = 120
    assert evaluate(fc)[0]["alert_id"] == evaluate(fc.copy())[0]["alert_id"] == "aqi_sensitive|2026-12-14"


# ----------------------------------------------------------------------------- LLM client
def parse_any(t):
    return t.strip()


def test_retry_once_on_429_then_success_is_logged_as_two_calls():
    s = Script((429, "rate limited"), ok("hello"))
    llm = LLM(models=["m1", "m2"], key="k", transport=s, sleep=lambda x: None)
    assert llm.ask("alert", "sys", "usr", parse_any) == "hello"
    assert [c["status"] for c in llm.calls] == ["http_error", "ok"] and s.models == ["m1", "m1"]


def test_invalid_output_falls_through_to_the_second_model():
    s = Script(ok("not json at all"), ok('{"a": 1}'))
    llm = LLM(models=["m1", "m2"], key="k", transport=s, sleep=lambda x: None)
    parse = lambda t: __import__("src.agents.llm", fromlist=["extract_json"]).extract_json(t)
    assert llm.ask("alert", "s", "u", parse) == {"a": 1}
    assert [(c["model"], c["status"]) for c in llm.calls] == [("m1", "invalid_output"), ("m2", "ok")]


def test_timeouts_and_5xx_are_retried_once_per_model_then_the_chain_is_exhausted():
    s = Script(requests.Timeout("slow"), requests.Timeout("slow"), (500, "x"), (500, "x"))
    llm = LLM(models=["m1", "m2"], key="k", transport=s, sleep=lambda x: None)
    assert llm.ask("report", "s", "u", parse_any) is None
    assert [(c["model"], c["status"]) for c in llm.calls] == [
        ("m1", "timeout"), ("m1", "timeout"), ("m2", "http_error"), ("m2", "http_error")]
    assert all(c["error"] for c in llm.calls)


def test_a_400_error_is_not_retried():
    s = Script((400, "bad request"), (400, "bad request"))
    llm = LLM(models=["m1", "m2"], key="k", transport=s, sleep=lambda x: None)
    assert llm.ask("report", "s", "u", parse_any) is None
    assert s.models == ["m1", "m2"]


def test_empty_response_and_missing_key():
    llm = LLM(models=["m1"], key="k", transport=Script(ok("   ")), sleep=lambda x: None)
    assert llm.ask("a", "s", "u", parse_any) is None and llm.calls[0]["status"] == "empty"
    llm2 = LLM(models=["m1"], key="", transport=Script(), sleep=lambda x: None)
    assert llm2.ask("a", "s", "u", parse_any) is None and llm2.calls[0]["status"] == "no_api_key"


def test_extract_json_handles_text_around_the_object():
    from src.agents.llm import extract_json
    assert extract_json('Sure! Here it is: {"a": {"b": 2}} Hope that helps.') == {"a": {"b": 2}}
    assert extract_json("no braces here") is None


# ----------------------------------------------------------------------------- store
def test_tables_have_stable_dtypes_even_when_empty_or_partial():
    want = {"ts": "datetime64[us, UTC]", "float": "float64", "int": "int64"}
    for table, spec in TABLES.items():
        for df in (pd.DataFrame(), pd.DataFrame([{list(spec["cols"])[0]: None}])):
            out = normalize(table, df)
            assert list(out.columns) == list(spec["cols"])
            for c, kind in spec["cols"].items():
                if kind == "str":
                    assert all(isinstance(v, str) for v in out[c])
                else:
                    assert str(out[c].dtype) == want[kind]


def test_local_store_upserts_on_the_primary_key(tmp_path):
    st = LocalStore(tmp_path)
    row = lambda v: pd.DataFrame([dict(ts=NOW, origin_ts=NOW, run_ts=NOW, metric="aqi", forecast=v, champion="x")])
    st.write("forecast_ledger", row(1.0))
    st.write("forecast_ledger", row(2.0))
    out = st.read("forecast_ledger")
    assert len(out) == 1 and out.iloc[0]["forecast"] == 2.0


# ----------------------------------------------------------------------------- graph
def smoggy():
    return make_features(aqi=170.0)


def test_full_run_writes_ledger_alerts_report_and_state(tmp_path):
    deps = make_deps(tmp_path, smart_transport, features=smoggy())
    final, state = run_once(deps)
    st = deps.store
    assert len(st.read("forecast_ledger")) == 24 * 8
    assert state["data_age_h"] == 0.5 and state["warnings"] == []
    a = final["alerts"][0]
    assert a["rule"].startswith("aqi") and a["source"] == "llm" and a["general_public"].startswith("LLM public")
    assert final["report"]["trigger"] == "new_alert" and final["report"]["source"] == "llm"
    assert "Method:" in final["report"]["text"] and "same hour 24 h earlier" in final["report"]["text"]
    log = st.read("agent_call_log")
    assert list(log["status"]) == ["ok", "ok"] and set(log["agent"]) == {"alert", "report"}
    assert len(st.read("alert_log")) == len(final["alerts"]) and len(st.read("weather_reports")) == 1
    assert st.load_state()["alerts"][0]["alert_id"] == a["alert_id"]


def test_second_run_the_same_day_reuses_state_and_makes_no_llm_call(tmp_path):
    run_once(make_deps(tmp_path, smart_transport, features=smoggy()))
    deps2 = make_deps(tmp_path, Script(), features=smoggy(), now=NOW + pd.Timedelta(hours=1))
    final, state = run_once(deps2)
    assert deps2.llm.calls == [] and final["new_alerts"] == [] and not final.get("report")
    assert final["alerts"][0]["source"] == "llm"            # texts came from the saved state
    assert len(deps2.store.read("weather_reports")) == 1 and len(deps2.store.read("agent_call_log")) == 2


def test_new_day_triggers_daily_report_even_without_alerts(tmp_path):
    run_once(make_deps(tmp_path, smart_transport, features=make_features()))
    nxt = NOW + pd.Timedelta(days=1)
    deps = make_deps(tmp_path, smart_transport, features=make_features(end="2026-12-15 08:00"), now=nxt)
    final, _ = run_once(deps)
    assert final["alerts"] == [] and final["report"]["trigger"] == "daily"
    assert len(deps.store.read("weather_reports")) == 2


def test_llm_outage_falls_back_to_templates_and_failures_are_logged(tmp_path):
    deps = make_deps(tmp_path, failing_transport, features=smoggy())
    final, _ = run_once(deps)
    a = final["alerts"][0]
    assert a["source"] == "template" and "AQI" in a["general_public"]
    assert final["report"]["source"] == "template" and "Karachi weather outlook" in final["report"]["text"]
    log = deps.store.read("agent_call_log")
    assert len(log) > 0 and set(log["status"]) == {"http_error"}      # the failure log
    assert deps.store.load_state()["alerts"][0]["source"] == "template"


def test_stale_input_data_is_flagged(tmp_path):
    deps = make_deps(tmp_path, smart_transport, features=make_features(end="2026-12-13 22:00"))
    _, state = run_once(deps)
    assert any("h old" in w for w in state["warnings"]) and state["data_age_h"] == 10.5


def test_forecast_uses_the_champion_bundles(tmp_path):
    deps = make_deps(tmp_path, smart_transport, features=smoggy())
    final, state = run_once(deps)
    assert state["champions"]["temp_c"] == "naive" and state["champions"]["humidity"] == "ridge_a10|lam=0.5"
    fc = pd.DataFrame(final["forecast"])
    feats = smoggy().tail(24).reset_index(drop=True)
    assert np.allclose(fc["temp_c"], feats["temp_c"])                  # naive = same hour yesterday
    assert fc["uv_index"].min() >= 0 and 0 <= fc["humidity"].min() and fc["humidity"].max() <= 100
    assert fc["wind_dir_deg"].between(0, 360).all() and np.allclose(fc["rain_prob"], 0.05)


# ----------------------------------------------------------------------------- fixes after the first real run
def test_guard_accepts_figures_from_the_facts_and_rejects_wrong_units():
    from src.agents.guard import numbers_ok
    facts = {"rain_chance_percent": {"max": 1.0}, "temperature_c": {"min": 15.0, "max": 26.1, "mean": 20.76}}
    assert numbers_ok("Highs near 26.1 C, average 20.8, chance of rain 1%.", facts)
    assert not numbers_ok("A maximum rain probability of 0.01 % at 09:00.", facts)   # the real slip
    assert not numbers_ok("Temperatures reach 31.4 C.", facts)                       # invented figure
    assert numbers_ok("From Monday 23:00 to Tuesday 22:00, over the next 24 hours.", facts)


def test_summary_states_rain_in_percent_and_counts_the_hours():
    from src.agents.texts import summarize
    fc = calm_forecast()
    fc["wind_dir_deg"] = 90.0
    fc.loc[3, "rain_prob"] = 0.35
    s = summarize(fc)
    assert s["rain_chance_percent"]["max"] == 35.0 and s["hours"] == 24 and s["wind_direction"] == "east"


def test_alerts_ignore_hours_that_have_already_passed(tmp_path):
    feats = make_features(end="2026-12-13 22:00")           # input data is 10.5 h old at NOW
    past = (feats["ts"] + pd.Timedelta(hours=24)) <= NOW    # naive AQI: high only for hours already over
    feats.loc[past, "aqi"] = 170.0
    final, state = run_once(make_deps(tmp_path, smart_transport, features=feats))
    assert final["alerts"] == [] and state["data_age_h"] == 10.5
    assert "hours old" in final["report"]["text"]            # the report says the data was old


def test_report_with_a_wrong_unit_is_rejected_and_the_next_model_is_used(tmp_path):
    bad = " ".join(["The chance of rain stays tiny at a maximum probability of 0.01 % this afternoon in Karachi."] * 6)
    good = " ".join(["Karachi will see a mild day with clear skies and light winds."] * 10)

    class Transport:
        reports = 0

        def __call__(self, model, messages, timeout, key):
            if "Hazards:" in messages[-1]["content"]:
                return smart_transport(model, messages, timeout, key)
            Transport.reports += 1
            return ok(bad if Transport.reports == 1 else good)

    deps = make_deps(tmp_path, Transport(), features=make_features())
    final, _ = run_once(deps)
    calls = [(c["agent"], c["model"], c["status"]) for c in deps.llm.calls]
    assert ("report", "m1", "invalid_output") in calls and ("report", "m2", "ok") in calls
    assert final["report"]["source"] == "llm" and "0.01" not in final["report"]["text"]


def test_alert_prompt_forbids_ventilation_advice(tmp_path):
    seen = []

    def transport(model, messages, timeout, key):
        seen.append(messages[0]["content"])
        return smart_transport(model, messages, timeout, key)

    run_once(make_deps(tmp_path, transport, features=smoggy()))
    assert "never suggest ventilating" in seen[0]
