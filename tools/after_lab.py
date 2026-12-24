#!/usr/bin/env python3
"""(after_lab: see AFTER below) Does a door input help a room's model? Fit the house on 14-day windows of the mirrored log, then refit one room's
simulated 2 h paths (fit.refine_paths) three ways and score each on that window's held-out last quarter:
  none   - as the nightly fit has it (no door)
  door   - with a door series: the owner's schedule (closed CLOSED_FROM..CLOSED_TO, open otherwise) until sensors log it
  decoy  - with a wrong schedule of the same length, shifted 12 h: extra parameters alone, the door's timing wrong
Also prints the room's unit heat / leak / door terms per window, to see whether the door makes them steadier.

usage: door_lab.py --data DIR --config CFG --room bedroom_3 --cut 2026-12-09 --cut 2026-12-16 ... [--closed 19:30-06:00]
"""
import argparse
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


def minutes(hhmm):
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def schedule(ts, a, b):
    """1 open / 0 closed per minute: closed from a to b (minutes after midnight, wrapping)."""
    out = []
    for t in ts:
        x = t.hour * 60 + t.minute
        closed = (a <= x < b) if a < b else (x >= a or x < b)
        out.append(0.0 if closed else 1.0)
    return out


def run(rows, layout, rid, taus):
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
    # paths that start within 30 min after the room's own unit stopped (where the after-run leak would act)
    since = {}
    for u in own:
        s_, row = None, []
        for y in Ye[u]:
            s_ = 0 if (y and y > 0) else (None if s_ is None else s_ + 1)
            row.append(s_)
        since[u] = row
    post = lambda k: any(since[u][k] is not None and 0 < since[u][k] <= 30 for u in own)
    res = {}
    for name, tm in [("none", None), ("refit", 0)] + [(f"after{t}", t) for t in taus]:
        Ak = fit.after_series(Ye, {u: Lk[u] for u in own}, tm) if tm else None
        if tm == 0:   # control: the same refit step with no new term
            rm, fr = fit.refine_paths(rid, rm0, T, out, sun, Ye, Lk, split, tau_h=tau, Pk=Pk, pulse_tau_min=pt)
        elif Ak is None:
            rm, fr = rm0, {}
        else:
            rm, fr = fit.refine_paths(rid, rm0, T, out, sun, Ye, Lk, split, tau_h=tau, Pk=Pk, pulse_tau_min=pt, Ak=Ak,
                                      after_tau_min=tm)
        sc = {}
        for part, kp in (("all", None), ("post", post)):
            _, sc[part] = fit.refine_paths(rid, rm, T, out, sun, Ye, Lk, len(ts), iters=0, tau_h=tau, Pk=Pk,
                                           pulse_tau_min=pt, start=split, keep=kp, Ak=Ak, after_tau_min=tm or 0.0)
        res[name] = {"heldout": sc["all"].get("path_rmse_F"), "paths": sc["all"].get("paths"),
                     "post": sc["post"].get("path_rmse_F"), "post_paths": sc["post"].get("paths"),
                     "leak": rm.leak, "leak_after": rm.leak_after, "heat": rm.heat}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--room", default="bedroom_3")
    ap.add_argument("--cut", action="append", required=True)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--taus", default="10,20,40,80", help="after-run fade times to try (min)")
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    layout = lf.layout_from_config(cfg.get("data", cfg))
    taus = [float(x) for x in a.taus.split(",")]
    allres = {}
    for cut in a.cut:
        since = (datetime.fromisoformat(cut) - timedelta(days=a.days)).strftime("%Y-%m-%d")
        seen = {}
        for r in datalog.read_rows(a.data, since):
            if r["t"] < cut:
                seen[r["t"]] = r
        rows = [seen[k] for k in sorted(seen)]
        res = run(rows, layout, a.room, taus)
        allres[cut] = res
        for name, v in res.items():
            print(f"{cut} {name:9s} held-out {v['heldout']} F ({v['paths']})  after-run paths {v['post']} F ({v['post_paths']})  "
                  f"leak {v['leak']}  after {v['leak_after']}  heat {v['heat']}", flush=True)
    if a.out:
        json.dump(allres, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
