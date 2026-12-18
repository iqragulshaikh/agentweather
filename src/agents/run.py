"""Command line entry point:  python -m src.agents.run --mode local|hopsworks [--init] [--no-llm]"""
import argparse

import pandas as pd

from src.agents.graph import run_once
from src.agents.llm import LLM
from src.agents.nodes import Deps
from src.training.registry import load_champions, open_registry


def build_deps(mode, init=False, use_llm=True):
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
                get_champions=lambda: load_champions(reg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="local", choices=["local", "hopsworks"])
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--no-llm", action="store_true")
    a = ap.parse_args()
    deps = build_deps(a.mode, a.init, not a.no_llm)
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
    else:
        print("\n(no report this run: already written today and no new alert)")
    calls = deps.llm.calls
    bad = [c for c in calls if c["status"] != "ok"]
    print(f"\nLLM calls: {len(calls)} | failed: {len(bad)}")
    for c in bad:
        print(f"   {c['agent']:7s} {c['model']:22s} {c['status']:14s} {c['error']}")


if __name__ == "__main__":
    main()
