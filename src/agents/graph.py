"""One LangGraph graph: forecast -> alert -> (report) -> drift, with one shared state
that is saved between runs (agent_state table).

  python -m src.agents.run --mode local            # parquet files, local registry, local features
  python -m src.agents.run --mode hopsworks        # everything in Hopsworks
"""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from src.agents.nodes import Deps, make_nodes


class AgentState(TypedDict, total=False):
    prev: dict
    forecast: list
    data_age_h: float
    champions: dict
    val_scores: dict
    drift_checks: list
    warnings: list
    alerts: list
    new_alerts: list
    report_trigger: str
    report: dict
    last_report_date: str
    drift: dict


def build_graph(deps: Deps):
    forecast, alert, report, drift = make_nodes(deps)
    g = StateGraph(AgentState)
    g.add_node("forecast", forecast)
    g.add_node("alert", alert)
    g.add_node("report", report)
    g.add_node("drift", drift)
    g.add_edge(START, "forecast")
    g.add_edge("forecast", "alert")
    g.add_conditional_edges("alert", lambda s: "report" if s.get("report_trigger") else "drift",
                            {"report": "report", "drift": "drift"})
    g.add_edge("report", "drift")
    g.add_edge("drift", END)
    return g.compile()


def run_once(deps: Deps):
    """Load the shared state, run the graph, save the new state and the LLM call log."""
    import pandas as pd
    cache, read_features = {}, deps.get_features

    def cached_features():                          # the full feature table is read once per run
        if "df" not in cache:
            cache["df"] = read_features()
        return cache["df"].copy()

    deps.get_features = cached_features
    now = deps.now()
    prev = deps.store.load_state()
    try:
        final = build_graph(deps).invoke({"prev": prev})
    finally:                                        # the call log is saved even if a node fails
        if deps.llm.calls:
            deps.store.write("agent_call_log", pd.DataFrame(deps.llm.calls))
    state = dict(
        run_ts=str(now), alerts=final.get("alerts", []), data_age_h=final.get("data_age_h"),
        warnings=final.get("warnings", []), champions=final.get("champions", {}),
        last_report_date=final.get("last_report_date", prev.get("last_report_date", "")),
        drift=final.get("drift", {}))
    deps.store.save_state(state, now)
    return final, state
