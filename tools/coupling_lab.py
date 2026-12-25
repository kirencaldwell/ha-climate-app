#!/usr/bin/env python3
"""Does a room's model predict better with a link to the first floor (and/or heat from the air handler)?

Data check 12-24 (all units idle, >= 1 h after the room's own run): Davis's Room warmed +0.21 F/h per F the first floor
was warmer than it (90% +0.18..+0.24; night with the door closed +0.26), and +0.8 F/h while the air handler ran with
its own unit fully off. The nightly fit has its coupling to living_room / dining_area / kitchen and its air handler heat
at 0 (a small basement coupling instead). Fit the house on 14-day windows of the mirrored log, then refit the room's
simulated 2 h paths (fit.refine_paths) several ways and score each on the held-out last quarter (all paths, and paths
starting 20:00-06:00):
  refit      - the same refit step, no change (control)
  ff         - first-floor couplings started away from 0 (the path fit is projected at >= 0: from 0 it may stay there)
  ff-base    - the same without the basement coupling
  ah         - the air handler's heat into the room started away from 0
  ff+ah      - both

usage: coupling_lab.py --data DIR --config CFG --room bedroom_3 --cut 2026-12-10 --cut 2026-12-17 ...
"""
import argparse
import copy
import json
import os
import sys
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))
import datalog  # noqa: E402
import fit  # noqa: E402
import local_fit as lf  # noqa: E402

FIRST_FLOOR = ("living_room", "dining_area", "kitchen")
FF_START = 0.07   # per room: about the measured +0.21 F/h per F shared over the three
AH_START = 0.5


def run(rows, layout, rid):
    m, rep = fit.fit(rows, layout, uncertainty=False)
    rooms, units = list(layout["rooms"]), list(layout["units"])
    ts, T, out, sun, Y, U, F, Lk = fit.series(rows, rooms, units, {u: m.units[u] for u in m.units})
    Ye = fit.effective(Y, F, m)
    T = {j: ([v if v is not None else T[rid][k] for k, v in enumerate(T[j])] if j != rid else T[j]) for j in T}
    idx = [k for k, x in enumerate(T[rid]) if x is not None]
    split = idx[int(len(idx) * 0.75)]
    rm0 = m.rooms[rid]
    tau = rm0.mass_tau_h
    Pk = fit.pulse_shapes(fit.comp_on_series(Ye), rm0.leak_pulse_tau_h * 60) if rm0.leak_pulse else None
    pt = rm0.leak_pulse_tau_h * 60
    own = list(rm0.leak)
    Ak = fit.after_series(Ye, {u: Lk[u] for u in own}, rm0.leak_after_tau_h * 60) if rm0.leak_after else None
    at = rm0.leak_after_tau_h * 60 if rm0.leak_after else 0.0
    night = lambda k: ts[k].hour >= 20 or ts[k].hour < 6

    def variant(ff, base, ah):
        rm = copy.deepcopy(rm0)
        if ff:
            for j in FIRST_FLOOR:
                if j in T:
                    rm.coupling[j] = max(rm.coupling.get(j, 0.0), FF_START)
        if not base:
            rm.coupling.pop("basement", None)
        if ah and "air_handler" in rm.heat:
            rm.heat["air_handler"] = max(rm.heat["air_handler"], AH_START)
        return rm

    res = {}
    for name, spec in (("as fit", None), ("refit", (False, True, False)), ("ff", (True, True, False)),
                       ("ff-base", (True, False, False)), ("ah", (False, True, True)), ("ff+ah", (True, True, True))):
        if spec is None:
            rm = rm0
        else:
            rm, _ = fit.refine_paths(rid, variant(*spec), T, out, sun, Ye, Lk, split, tau_h=tau, Pk=Pk, pulse_tau_min=pt,
                                     Ak=Ak, after_tau_min=at)
        sc = {}
        for part, kp in (("all", None), ("night", night)):
            _, sc[part] = fit.refine_paths(rid, rm, T, out, sun, Ye, Lk, len(ts), iters=0, tau_h=tau, Pk=Pk,
                                           pulse_tau_min=pt, start=split, keep=kp, Ak=Ak, after_tau_min=at)
        _, tr = fit.refine_paths(rid, rm, T, out, sun, Ye, Lk, split, iters=0, tau_h=tau, Pk=Pk, pulse_tau_min=pt,
                                 Ak=Ak, after_tau_min=at)
        res[name] = {"train": tr.get("path_rmse_F"), "heldout": sc["all"].get("path_rmse_F"), "paths": sc["all"].get("paths"),
                     "night": sc["night"].get("path_rmse_F"), "night_paths": sc["night"].get("paths"),
                     "coupling": {j: v for j, v in rm.coupling.items() if v}, "heat": {u: v for u, v in rm.heat.items() if v},
                     "leak": rm.leak, "loss": rm.loss}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--room", default="bedroom_3")
    ap.add_argument("--cut", action="append", required=True)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    layout = lf.layout_from_config(cfg.get("data", cfg))
    allres = {}
    for cut in a.cut:
        since = (datetime.fromisoformat(cut) - timedelta(days=a.days)).strftime("%Y-%m-%d")
        seen = {}
        for r in datalog.read_rows(a.data, since):
            if r["t"] < cut:
                seen[r["t"]] = r
        rows = [seen[k] for k in sorted(seen)]
        res = run(rows, layout, a.room)
        allres[cut] = res
        for name, v in res.items():
            print(f"{cut} {name:8s} train {v['train']}  held-out {v['heldout']} F ({v['paths']})  night {v['night']} F "
                  f"({v['night_paths']})  coupling {v['coupling']}  heat {v['heat']}  leak {v['leak']}", flush=True)
    if a.out:
        json.dump(allres, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
