"""Storage for the agent layer: forecast ledger, logs, reports and the shared state.
LocalStore = parquet files (testing). HopsworksStore = feature groups (production)."""
import json
import time
from pathlib import Path

import pandas as pd

TABLES = {
    "forecast_ledger": dict(pk=["ts", "metric"], cols=dict(
        ts="ts", origin_ts="ts", run_ts="ts", metric="str", forecast="float", champion="str")),
    "agent_call_log": dict(pk=["call_id"], cols=dict(
        call_id="str", ts="ts", agent="str", provider="str", model="str", prompt="str",
        response="str", latency_s="float", status="str", error="str")),
    "alert_log": dict(pk=["alert_id"], cols=dict(
        alert_id="str", ts="ts", rule="str", metric="str", level="str", label="str",
        start_ts="ts", end_ts="ts", peak="float", hours="int", general_public="str",
        sensitive_groups="str", outdoor_workers="str", source="str")),
    "weather_reports": dict(pk=["ts"], cols=dict(ts="ts", trigger="str", report="str", source="str")),
    "agent_state": dict(pk=["key"], cols=dict(key="str", ts="ts", value="str")),
    "drift_log": dict(pk=["drift_id"], cols=dict(
        drift_id="str", ts="ts", metric="str", drift_type="str", score="float",
        threshold="float", action="str")),
}


def normalize(table, df):
    """One fixed dtype per column, so the Hopsworks schema never changes between runs."""
    spec = TABLES[table]["cols"]
    out = {}
    for c, kind in spec.items():
        s = df[c] if c in df.columns else pd.Series([None] * len(df), index=df.index)
        if kind == "ts":
            out[c] = pd.to_datetime(s, utc=True).astype("datetime64[us, UTC]")
        elif kind == "float":
            out[c] = pd.to_numeric(s, errors="coerce").astype("float64")
        elif kind == "int":
            out[c] = pd.to_numeric(s, errors="coerce").fillna(0).astype("int64")
        else:
            out[c] = s.fillna("").astype(str)
    return pd.DataFrame(out).reset_index(drop=True)


class Store:
    def load_state(self):
        df = self.read("agent_state")
        row = df[df["key"] == "state"]
        return json.loads(row.iloc[-1]["value"]) if len(row) else {}

    def save_state(self, state, now):
        self.write("agent_state", pd.DataFrame(
            [dict(key="state", ts=now, value=json.dumps(state, default=str))]))


class LocalStore(Store):
    def __init__(self, root="agent_store_local"):
        self.root = Path(root)
        self.root.mkdir(exist_ok=True)

    def write(self, table, df):
        if df is None or len(df) == 0:
            return
        new = normalize(table, df)
        path = self.root / f"{table}.parquet"
        if path.exists():
            new = pd.concat([pd.read_parquet(path), new], ignore_index=True)
        new.drop_duplicates(TABLES[table]["pk"], keep="last").to_parquet(path, index=False)

    def read(self, table):
        path = self.root / f"{table}.parquet"
        return pd.read_parquet(path) if path.exists() else normalize(table, pd.DataFrame())


class HopsworksStore(Store):
    """Each write starts a Hopsworks materialization job, so we write only what changed."""

    def __init__(self, init=False):
        from src.features.hops import get_fs
        self.fs, self.init = get_fs(), init

    def write(self, table, df):
        if df is None or len(df) == 0:
            return
        fg = self.fs.get_or_create_feature_group(
            name=table, version=1, primary_key=TABLES[table]["pk"], event_time="ts",
            description=f"agent layer: {table}", online_enabled=False, stream=True)
        data = normalize(table, df)
        for attempt in range(1, 4):
            try:
                fg.insert(data, write_options={"wait_for_job": False})
                return
            except Exception as e:
                print(f"[write {table} attempt {attempt}/3] failed: {e}")
                if attempt == 3:
                    raise
                time.sleep(30 * attempt)

    def read(self, table):
        from src.features.hops import read_group
        try:
            return normalize(table, read_group(self.fs, table, version=1))
        except Exception as e:
            if self.init:                       # first run: the feature group does not exist yet
                return normalize(table, pd.DataFrame())
            raise RuntimeError(f"could not read '{table}' ({type(e).__name__}); "
                               "first run? use --init") from e
