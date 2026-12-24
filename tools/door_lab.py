#!/usr/bin/env python3
"""Does a door input help a room's model? Fit the house on 14-day windows of the mirrored log, then refit one room's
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


def run(rows, layout, rid, closed):
    m, rep = fit.fit(rows, layout, uncertainty=False)
    rooms, units = list(layout["rooms"]), list(layout["units"])
    ts, T, out, sun, Y, U, F, Lk = fit.series(rows, rooms, units, {u: m.units[u] for u in m.units})
    Ye = fit.effective(Y, F, m)
    # a neighbour without a reading counts as at the room's temperature (no pull either way), as the model's derivative
    # skips it: otherwise one dead sensor (Sam's Office) voids every path
    T = {j: ([v if v is not None else T[rid][k] for k, v in enumerate(T[j])] if j != rid else T[j]) for j in T}
    idx = [k for k, x in enumerate(T[rid]) if x is not None]
    split = idx[int(len(idx) * 0.75)]
    rm0 = m.rooms[rid]
    tau = rm0.mass_tau_h
    Pk = fit.pulse_shapes(fit.comp_on_series(Ye), rm0.leak_pulse_tau_h * 60) if rm0.leak_pulse else None
    pt = rm0.leak_pulse_tau_h * 60
    a, b = closed
    D = schedule(ts, a, b)
    Dd = schedule(ts, (a + 720) % 1440, (b + 720) % 1440)
    # paths that start where the door is known closed and stay in it for their 2 h (closing time .. opening - 2 h)
    def night(k):
        x = ts[k].hour * 60 + ts[k].minute
        e = (b - 120) % 1440
        return (a <= x < e) if a < e else (x >= a or x < e)
    res = {}
    for name, Ds in (("none", None), ("door", D), ("decoy", Dd)):
        if Ds is None:
            rm = rm0
            fr = {}
        else:
            rm, fr = fit.refine_paths(rid, rm0, T, out, sun, Ye, Lk, split, tau_h=tau, Pk=Pk, pulse_tau_min=pt, D=Ds)
        sc = {}
        for part, kp in (("all", None), ("night", night), ("day", lambda k: not night(k))):
            _, sc[part] = fit.refine_paths(rid, rm, T, out, sun, Ye, Lk, len(ts), iters=0, tau_h=tau, Pk=Pk,
                                           pulse_tau_min=pt, D=Ds, start=split, keep=kp)
        res[name] = {"heldout_path_rmse_F": sc["all"].get("path_rmse_F"), "paths": sc["all"].get("paths"),
                     "night_rmse_F": sc["night"].get("path_rmse_F"), "night_paths": sc["night"].get("paths"),
                     "day_rmse_F": sc["day"].get("path_rmse_F"),
                     "train_path_rmse_F": fr.get("path_rmse_F"), "heat": rm.heat, "leak": rm.leak,
                     "door_coupling": rm.door_coupling, "door_bias": rm.door_bias, "bias": rm.bias, "loss": rm.loss}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--room", default="bedroom_3")
    ap.add_argument("--cut", action="append", required=True)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--closed", default="19:30-06:00")
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    layout = lf.layout_from_config(cfg.get("data", cfg))
    c0, c1 = a.closed.split("-")
    closed = (minutes(c0), minutes(c1))
    allres = {}
    for cut in a.cut:
        since = (datetime.fromisoformat(cut) - timedelta(days=a.days)).strftime("%Y-%m-%d")
        seen = {}
        for r in datalog.read_rows(a.data, since):
            if r["t"] < cut:
                seen[r["t"]] = r
        rows = [seen[k] for k in sorted(seen)]
        res = run(rows, layout, a.room, closed)
        allres[cut] = res
        for name, v in res.items():
            print(f"{cut} {name:5s} held-out {v['heldout_path_rmse_F']} F ({v['paths']} paths)  night {v['night_rmse_F']} ({v['night_paths']})  day {v['day_rmse_F']}  train {v['train_path_rmse_F']}  "
                  f"heat {v['heat']}  leak {v['leak']}  door {v['door_coupling']} bias+{v['door_bias']}  bias {v['bias']}",
                  flush=True)
    if a.out:
        json.dump(allres, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
