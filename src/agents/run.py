"""Command line entry point:  python -m src.agents.run --mode local|hopsworks [--init] [--no-llm]"""
import argparse

import pandas as pd

from src.agents import github
from src.agents.graph import run_once
from src.agents.llm import LLM
from src.agents.nodes import Deps
from src.training.registry import load_champions, open_registry


def build_deps(mode, init=False, use_llm=True, simulate_drift=False):
    reg = open_registry(mode)
    if mode == "hopsworks":
        from src.agents.store import HopsworksStore
        from src.features.hops import get_fs, read_group
        store = HopsworksStore(init=init)
        fs = get_fs()

        def get_features():
            df = read_group(fs, "weather_features")
            df["ts"] = pd.to_datetime(df["ts"], utc=True)
            return df
    else:
        from src.agents.store import LocalStore
        store = LocalStore()

        def get_features():
            df = pd.read_parquet("data/dataset.parquet")
            df["ts"] = pd.to_datetime(df["ts"], utc=True)
            return df
    return Deps(store=store, llm=LLM(enabled=use_llm), get_features=get_features,
                get_champions=lambda: load_champions(reg), notify=github.open_issue,
                trigger_training=github.trigger_training, simulate_drift=simulate_drift)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="local", choices=["local", "hopsworks"])
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--simulate-drift", action="store_true", help="demo: shift the live window artificially")
    a = ap.parse_args()
    deps = build_deps(a.mode, a.init, not a.no_llm, a.simulate_drift)
    final, state = run_once(deps)

    fc = pd.DataFrame(final["forecast"])
    pd.set_option("display.width", 220)
    print("\n=== FORECAST (next 24 hours, UTC) ===")
    print(fc[["ts_target", "temp_c", "humidity", "aqi", "uv_index", "wind_speed_ms",
              "wind_dir_deg", "rain_prob", "precip_mm"]].round(2).to_string(index=False))
    print(f"\ndata age: {state['data_age_h']} h | warnings: {state['warnings'] or 'none'}")
    print(f"\n=== ALERTS ({len(final['alerts'])}; new: {len(final['new_alerts'])}) ===")
    for al in final["alerts"]:
        print(f"[{al['level']}] {al['label']} | {al['start_local']} -> {al['end_local']} | peak {al['peak']} | text: {al['source']}")
        print("   public:", al["general_public"])
    if final.get("report"):
        print(f"\n=== REPORT (trigger: {final['report']['trigger']}, source: {final['report']['source']}) ===")
        print(final["report"]["text"])
    elif final.get("report_trigger"):
        print(f"\n(report ({final['report_trigger']}) skipped: {state['warnings'] or 'see warnings'})")
    else:
        print("\n(no report this run: already written today and no new alert)")
    dr = state.get("drift", {})
    print(f"\n=== DRIFT (reference: {dr.get('reference')}) | data flagged: {dr.get('data_flagged')} "
          f"| model flagged: {dr.get('model_flagged')} ===")
    for c in final.get("drift_checks", []):
        print(f"  {c['type']:5s} {c['metric']:14s} score={c['score']}  alarm level={c['threshold']}  {'FLAGGED' if c['flagged'] else ''}")
    if dr.get("triggered"):
        print(f"  alert team: {dr['alert_team']} | extra training: {dr['trigger_training']}")
    calls = deps.llm.calls
    bad = [c for c in calls if c["status"] != "ok"]
    print(f"\nLLM calls: {len(calls)} | failed: {len(bad)}")
    for c in bad:
        print(f"   {c['agent']:7s} {c['model']:22s} {c['status']:14s} {c['error']}")


if __name__ == "__main__":
    main()
