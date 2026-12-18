"""The four agents as LangGraph nodes. They share one state dict."""
import json
from dataclasses import dataclass
from typing import Callable

import pandas as pd

from src.agents.guard import numbers_ok
from src.agents.llm import extract_json
from src.agents.rules import TZ, evaluate
from src.agents.texts import alert_text, method_note, summarize, template_report
from src.training.predict import forecast_frame

METRICS = ["aqi", "humidity", "temp_c", "wind_speed_ms", "uv_index", "wind_dir_deg", "rain_prob", "precip_mm"]


@dataclass
class Deps:
    store: object
    llm: object
    get_features: Callable      # () -> DataFrame (ts + feature columns)
    get_champions: Callable     # () -> (bundles, infos)
    now: Callable = lambda: pd.Timestamp.now(tz="UTC")


def _local_date(ts):
    return pd.Timestamp(ts).tz_convert(TZ).strftime("%Y-%m-%d")


def _to_df(records):
    df = pd.DataFrame(records)
    df["ts_target"] = pd.to_datetime(df["ts_target"], utc=True)
    df["ts_origin"] = pd.to_datetime(df["ts_origin"], utc=True)
    return df


def make_nodes(d: Deps):
    # ------------------------------------------------------------------ Forecast Agent
    def forecast(state):
        feats = d.get_features().sort_values("ts")
        latest = feats.tail(24).reset_index(drop=True)
        bundles, infos = d.get_champions()
        fc = forecast_frame(bundles, latest)
        now = d.now()
        age_h = float((now - latest["ts"].max()) / pd.Timedelta(hours=1))
        warns = []
        if age_h > 6:
            warns.append(f"input data is {age_h:.0f} h old")
        if len(latest) < 24:
            warns.append(f"only {len(latest)} feature rows available")
        champs = {m: infos[m]["candidate"] for m in METRICS}
        ledger = pd.concat([pd.DataFrame(dict(
            ts=fc["ts_target"], origin_ts=fc["ts_origin"], run_ts=now, metric=m,
            forecast=fc[m], champion=champs[m])) for m in METRICS], ignore_index=True)
        d.store.write("forecast_ledger", ledger)
        rec = fc.copy()
        rec["ts_target"] = rec["ts_target"].dt.strftime("%Y-%m-%dT%H:%M:%S%z")
        rec["ts_origin"] = rec["ts_origin"].dt.strftime("%Y-%m-%dT%H:%M:%S%z")
        return dict(forecast=rec.to_dict("records"), data_age_h=round(age_h, 2),
                    champions=champs, warnings=warns)

    # ------------------------------------------------------------------ Alert Agent
    def _alert_texts(new):
        facts = [dict(id=a["alert_id"], hazard=a["label"], level=a["level"], metric=a["metric"],
                      peak=a["peak"], unit=a["unit"], from_local=a["start_local"], to_local=a["end_local"])
                 for a in new]
        ids = [f["id"] for f in facts]

        def parse(text):
            obj = extract_json(text)
            if not isinstance(obj, dict):
                return None
            for i in ids:
                v = obj.get(i)
                if not isinstance(v, dict) or any(
                        not isinstance(v.get(k), str) or not 10 <= len(v[k].strip()) <= 400
                        for k in ("general_public", "sensitive_groups", "outdoor_workers")):
                    return None
            joined = " ".join(obj[i][k] for i in ids for k in ("general_public", "sensitive_groups", "outdoor_workers"))
            return obj if numbers_ok(joined, facts) else None

        system = ("You write short public weather and air-quality alerts for Karachi, Pakistan. "
                  "Use ONLY the facts provided. Do not invent numbers, causes or places. "
                  "Be calm, clear and practical. For an air-quality hazard advise limiting outdoor "
                  "exertion and keeping windows closed; never suggest ventilating or opening windows.")
        user = ("For each hazard below write advice for three audiences: general_public, "
                "sensitive_groups (children, older adults, people with asthma, heart or lung disease) "
                "and outdoor_workers. Each text must be 1-2 sentences, at most 40 words. "
                "Return ONLY a JSON object whose keys are the hazard ids and whose values are objects "
                "with the keys general_public, sensitive_groups, outdoor_workers.\n\n"
                f"Hazards: {json.dumps(facts)}")
        obj = d.llm.ask("alert", system, user, parse)
        if obj:
            return {i: {**{k: obj[i][k].strip() for k in ("general_public", "sensitive_groups", "outdoor_workers")},
                        "source": "llm"} for i in ids}
        return {a["alert_id"]: {**alert_text(a), "source": "template"} for a in new}

    def alert(state):
        now = d.now()
        fc = _to_df(state["forecast"])
        fc = fc[fc["ts_target"] > now]                      # hours that have already passed cannot alert
        prev = state.get("prev", {})
        alerts = evaluate(fc)
        known = {a["alert_id"]: a for a in prev.get("alerts", [])}
        for a in alerts:
            if a["alert_id"] in known:                      # same alert as last run: reuse its texts
                a.update({k: known[a["alert_id"]][k] for k in
                          ("general_public", "sensitive_groups", "outdoor_workers", "source")})
        new = [a for a in alerts if a["alert_id"] not in known]
        if new:
            texts = _alert_texts(new)
            for a in new:
                a.update(texts[a["alert_id"]])
            d.store.write("alert_log", pd.DataFrame([dict(a, ts=now) for a in new]))
        today = _local_date(now)
        trigger = "new_alert" if new else ("daily" if prev.get("last_report_date") != today else None)
        return dict(alerts=json.loads(json.dumps(alerts, default=str)),
                    new_alerts=[a["alert_id"] for a in new], report_trigger=trigger)

    # ------------------------------------------------------------------ Weather Report Agent
    def report(state):
        now = d.now()
        fc = _to_df(state["forecast"])
        fc = fc[fc["ts_target"] > now]
        if fc.empty:                                        # nothing left to report on
            return dict(warnings=state.get("warnings", []) + ["no future forecast hours: report skipped"])
        summary = summarize(fc)
        alerts = state.get("alerts", [])
        alert_facts = [dict(label=a["label"], level=a["level"], from_local=a["start_local"],
                            to_local=a["end_local"]) for a in alerts]

        def parse(text):
            n = len(text.split())
            return text.strip() if 60 <= n <= 350 and numbers_ok(text, [summary, alert_facts]) else None

        system = ("You are a weather reporter writing a short news-style bulletin for Karachi, Pakistan. "
                  "Use ONLY the figures provided; do not invent any number and keep every unit as given "
                  "(rain_chance_percent is already a percentage). Plain text, no markdown, no headings, "
                  "100 to 180 words, neutral and clear.")
        user = (f"Write the bulletin for the forecast window given below.\nForecast summary: {json.dumps(summary)}\n"
                f"Active alerts: {json.dumps(alert_facts)}")
        text = d.llm.ask("report", system, user, parse)
        source = "llm" if text else "template"
        body = text or template_report(summary, alerts)
        age = state.get("data_age_h") or 0
        stale = (f"\n\nNote: this forecast was computed from data {age:.0f} hours old; "
                 "hours that have already passed are left out.") if age > 6 else ""
        full = f"{body}{stale}\n\n{method_note(state.get('champions', {}))}"
        d.store.write("weather_reports", pd.DataFrame(
            [dict(ts=now, trigger=state["report_trigger"], report=full, source=source)]))
        return dict(report=dict(text=full, source=source, trigger=state["report_trigger"]),
                    last_report_date=_local_date(now))

    # ------------------------------------------------------------------ Drift Agent
    def drift(state):
        return dict(drift=state.get("prev", {}).get("drift", {}))     # implemented in the next step

    return forecast, alert, report, drift
