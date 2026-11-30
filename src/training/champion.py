"""Champion / challenger decision for ONE metric (a pure function, easy to test)."""

PREFER = {"ridge": 0, "logreg": 0, "rf": 1}      # simpler family first when results are tied


def _pick(ok, tol):
    """Simplest family whose rmse is within `tol` % of the best one."""
    best = ok["rmse"].min()
    near = ok[ok["rmse"] <= best * (1 + tol / 100)]
    order = near["family"].map(PREFER).fillna(9)
    return near.assign(_o=order).sort_values(["_o", "rmse"]).index[0]


def decide(rows, champion, deployable, min_gain=2.0, margin=2.0, promote_gain=None, tol=1.0):
    """rows: scoreboard rows of one metric (columns: candidate, family, rmse, gain_pct,
    halves_better); the baseline row has candidate == 'naive'. Lower rmse is better.
    champion: candidate name, 'naive', or None (nothing registered yet).

    Hysteresis, so the champion does not flip-flop on a noisy 28-day window:
      - to LEAVE naive (first run, promotion, or after a demotion) a candidate must
        gain >= promote_gain % (default 2 x min_gain) and beat naive in both halves
      - a model champion STAYS while it gains >= min_gain % and beats naive in both halves
      - a model champion is REPLACED only by a candidate that is >= margin % better
        (lower rmse) on the same window
    Among near-equal candidates (within tol %) the simplest family wins.
    """
    promote_gain = 2 * min_gain if promote_gain is None else promote_gain
    r = rows.set_index("candidate")
    models = r[r["family"] != "naive"]
    both = models["halves_better"] == 2
    servable = models["family"].isin(deployable)
    enter = models[both & servable & (models["gain_pct"] >= promote_gain)]
    stay = models[both & servable & (models["gain_pct"] >= min_gain)]
    out = dict(champion=champion, challenger=None, naive_rmse=float(r.loc["naive", "rmse"]),
               champion_rmse=None, deployment_gap=None)

    # a family that cannot be served is clearly better than the best servable option
    nd = models[both & ~servable & (models["gain_pct"] >= min_gain)]
    if len(nd):
        best_nd = nd["rmse"].idxmin()
        ref = float(stay["rmse"].min()) if len(stay) else out["naive_rmse"]
        if nd.loc[best_nd, "rmse"] <= ref * (1 - margin / 100):
            out["deployment_gap"] = best_nd

    def result(new, action, reason):
        out.update(new=new, action=action, reason=reason, changed=(new != champion))
        return out

    entrant = _pick(enter, tol) if len(enter) else None
    out["challenger"] = entrant
    if champion is None:
        return result(entrant or "naive", "initial",
                      "no champion registered yet; " + (f"{entrant} clears the entry bar" if entrant
                                                         else "no candidate clears the entry bar, naive is used"))
    if champion == "naive":
        if entrant:
            return result(entrant, "promote",
                          f"{entrant} gains {r.loc[entrant, 'gain_pct']:.1f}% over naive in both halves")
        return result("naive", "keep", f"no servable candidate gains >= {promote_gain:g}% over naive in both halves")
    if champion not in r.index:
        return result(entrant or "naive", "replace", "champion setting is no longer a candidate")

    champ = r.loc[champion]
    out["champion_rmse"] = float(champ["rmse"])
    if not (champ["gain_pct"] >= min_gain and champ["halves_better"] == 2):
        return result(entrant or "naive", "demote",
                      f"champion no longer beats naive (gain {champ['gain_pct']:.1f}%, "
                      f"halves {int(champ['halves_better'])}/2)")
    rival = _pick(stay, tol) if len(stay) else None
    out["challenger"] = rival
    if rival and rival != champion and r.loc[rival, "rmse"] <= champ["rmse"] * (1 - margin / 100):
        return result(rival, "replace",
                      f"{rival} is {(1 - r.loc[rival, 'rmse'] / champ['rmse']) * 100:.1f}% "
                      f"better than the champion on the same window")
    return result(champion, "keep", "champion still beats naive; no challenger is clearly better")