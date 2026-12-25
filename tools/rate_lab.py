#!/usr/bin/env python3
"""Does the model get HOW heat reaches a room right? (12-24, Davis's Room)

Measured (December, 30-min stretches with Davis's unit not running and >= 40 min after it last ran): with nothing
running the room drifts about -0.4 (unit off) to -0.7 (unit idle in heat) F/h; with the air handler running it is
about +0.8 F/h better with its own unit fully off (the house's own path: warm air from below) and +1.6 better with the
unit idle in heat (that plus refrigerant leaking through the idle unit). The live model has nothing running -1.4,
air handler + unit off -1.2, air handler + unit idle in heat +2.5: almost all through the leak, 2-3x too big, with a
too-fast loss balancing it on average. Suspect: the fit explains the fast drop after each burst (hot air near the
sensor mixing out) with loss and leak.

Fit the house on 14-day windows of the mirrored log, refit the room's simulated 2 h paths (fit.refine_paths) a few
ways, and score each on the held-out last quarter (all paths, quiet paths = no own run from 40 min before to the path's
end, night paths 20:00-06:00), and on those four drift rates (model.rollout from a typical night):
  refit      - the same refit step, no change (control)
  quiet      - loss / couplings / leak fitted on quiet paths only (the unit's own heat kept from the full fit)
  quiet+ah   - the same, with the air handler's direct heat into the room started away from 0
  ah         - all paths, air handler direct heat started away from 0

usage: rate_lab.py --data DIR --config CFG --room bedroom_3 --cut 2026-12-17 --cut 2026-12-24 ...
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
import model as hm  # noqa: E402

AH_START = 0.5
MASS_K_START = 2.0   # 1/h: air <-> mass exchange to start from (the path fit is projected at >= 0)
QUIET_BEFORE, PATH = 40, fit.OE_HORIZON_MIN
MEASURED = {"nothing, unit off": -0.36, "nothing, unit in heat": -0.72,
            "AH, unit off": -0.36 + 0.81, "AH, unit in heat": -0.72 + 1.58}  # leak.py / regression 12-24


def rates(m, rid, own_unit):
    """F/h over 1 h from a typical night: the room's drift in the four situations."""
    T0 = {r: 64.0 for r in m.rooms}
    T0.update({"basement": 58.0, "loft": 63.0, rid: 64.5, "primary_bedroom": 65.5, "bedroom_2": 66.0})
    T0 = {r: v for r, v in T0.items() if r in m.rooms}
    out = {}
    for name, ah, unit_mode in (("nothing, unit off", False, "off"), ("nothing, unit in heat", False, "heat"),
                                ("AH, unit off", True, "off"), ("AH, unit in heat", True, "heat")):
        mode = {u: "off" for u in m.units}
        sp = {u: 60.0 for u in m.units}
        mode[own_unit] = unit_mode
        if ah:
            mode["air_handler"], sp["air_handler"] = "heat", 72.0
        tr, _, _ = hm.rollout(m, dict(T0), mode, sp, {u: (u == "air_handler" and ah) for u in m.units}, [42.0] * 12,
                              [hm.as_sun(0.0)] * 12, 5 / 60, comp={"h": 0.0, "since": {}})
        out[name] = round(tr[-1][rid] - T0[rid], 2)
    return out


def real_rates(m, rows, ts, T, out, sun, Ye, Lk, rid, own_unit, start=0, end=None, keep_only=False):
    """The model's drift (F/h) on the real quiet stretches of each situation (the room's own unit and Primary's not
    running, >= 40 min after its own run, 30 min long), median, next to what was measured there: {situation: [measured, model]}."""
    import statistics as st
    act = lambda u: [((r.get("units") or {}).get(u) or {}).get("action") == "heating" for r in rows]
    mode = [((r.get("units") or {}).get(own_unit) or {}).get("state") for r in rows]
    if len(rows) != len(ts):
        return None
    run_, ah, pr = act(own_unit), act("air_handler"), act("minisplit_1")
    last, since = None, []
    for k, x in enumerate(run_):
        last = k if x else last
        since.append(None if last is None else k - last)
    res = {}
    end = len(ts) - 30 if end is None else min(end, len(ts) - 30)
    ok_ = []
    for a in range(start, end, 5):
        z = a + 30
        if T[rid][a] is None or T[rid][z] is None or any(run_[a:z + 1]) or any(pr[a:z + 1]):
            continue
        if (since[a] is not None and since[a] < 40) or mode[a] not in ("heat", "off") or any(x != mode[a] for x in mode[a:z]):
            continue
        ahf = sum(ah[a:z]) / 30
        if 0.1 < ahf < 0.9:
            continue
        cls = ("AH" if ahf >= 0.9 else "nothing") + ", unit " + ("in heat" if mode[a] == "heat" else "off")
        ok_.append(a)
        if keep_only:
            continue
        rs = []
        for k in range(a, z, 5):
            temps = {r: T[r][k] for r in T if T[r][k] is not None}
            if out[k] is None:
                continue
            aft = {own_unit: since[k] / 60.0} if since[k] is not None else {}
            d = hm.derivative(m, temps, out[k], sun[k], {u: (Ye[u][k] or 0.0) for u in Ye},
                              leaks={u: (Lk[u][k] or 0.0) for u in Lk}, after=aft)
            if rid in d:
                rs.append(d[rid])
        if rs:
            res.setdefault(cls, ([], []))
            res[cls][0].append((T[rid][z] - T[rid][a]) * 2)
            res[cls][1].append(sum(rs) / len(rs))
    if keep_only:
        return set(ok_)
    return {c: [round(st.median(a), 2), round(st.median(b), 2), len(a)] for c, (a, b) in sorted(res.items())}


def run(rows, layout, rid, only=None, test_days=None):
    m, rep = fit.fit(rows, layout, uncertainty=False, holdout=(test_days / ((len(rows) or 1) / 1440)) if test_days else 0.25)
    rooms, units = list(layout["rooms"]), list(layout["units"])
    ts, T, out, sun, Y, U, F, Lk = fit.series(rows, rooms, units, {u: m.units[u] for u in m.units})
    Ye = fit.effective(Y, F, m)
    T = {j: ([v if v is not None else T[rid][k] for k, v in enumerate(T[j])] if j != rid else T[j]) for j in T}
    idx = [k for k, x in enumerate(T[rid]) if x is not None]
    split = idx[int(len(idx) * 0.75)]
    if test_days:   # the same held-out stretch whatever the fit window: the last test_days before the cut
        tcut = ts[-1] - timedelta(days=test_days)
        split = next((k for k in idx if ts[k] >= tcut), split)
    rm0 = m.rooms[rid]
    own = list(rm0.leak)
    own_unit = own[0] if own else next(u for u, v in rm0.heat.items() if v)
    tau = rm0.mass_tau_h
    Pk = fit.pulse_shapes(fit.comp_on_series(Ye), rm0.leak_pulse_tau_h * 60) if rm0.leak_pulse else None
    pt = rm0.leak_pulse_tau_h * 60
    Ak = fit.after_series(Ye, {u: Lk[u] for u in own}, rm0.leak_after_tau_h * 60) if rm0.leak_after else None
    at = rm0.leak_after_tau_h * 60 if rm0.leak_after else 0.0
    run_on = [bool(y and y > 0) for y in Ye[own_unit]]
    # quiet(k): the room's own unit doesn't run from QUIET_BEFORE min before k to the end of the path from k
    pref = [0]
    for x in run_on:
        pref.append(pref[-1] + x)
    quiet = lambda k: pref[min(len(run_on), k + PATH)] - pref[max(0, k - QUIET_BEFORE)] == 0
    night = lambda k: ts[k].hour >= 20 or ts[k].hour < 6
    kw = dict(tau_h=tau, Pk=Pk, pulse_tau_min=pt, Ak=Ak, after_tau_min=at)

    res = {}
    for name, spec in (("as fit", None), ("refit", (None, False, 0)), ("quiet", (quiet, False, 0)),
                       ("mass10", (None, False, 10)), ("mass20", (None, False, 20)), ("mass40", (None, False, 40)),
                       ("h4", (None, False, 0, 240)), ("h8", (None, False, 0, 480)), ("h12", (None, False, 0, 720)),
                       ("rate0.5", (None, False, 0, fit.OE_HORIZON_MIN, 0.5)), ("rate1", (None, False, 0, fit.OE_HORIZON_MIN, 1.0)),
                       ("rate2", (None, False, 0, fit.OE_HORIZON_MIN, 2.0)), ("rate4", (None, False, 0, fit.OE_HORIZON_MIN, 4.0))):
        if only and name not in only:
            continue
        if spec is None:
            rm = rm0
        else:
            keep, ah, mt = spec[:3]
            hz = spec[3] if len(spec) > 3 else fit.OE_HORIZON_MIN
            rw = spec[4] if len(spec) > 4 else 0.0
            r0 = copy.deepcopy(rm0)
            if mt:   # a fast second state: hot air from a burst mixing into the rest of the room (not lost outdoors)
                r0.mass_tau_h, r0.mass_k = mt / 60.0, MASS_K_START
            if ah and "air_handler" in r0.heat:
                r0.heat["air_handler"] = max(r0.heat["air_handler"], AH_START)
            kw_ = dict(kw, tau_h=mt / 60.0) if mt else kw
            rk = None
            if rw:
                qs = real_rates(None, rows, ts, T, out, sun, Ye, Lk, rid, own_unit, end=split, keep_only=True)
                rk = lambda k: k in qs
            rm, frep = fit.refine_paths(rid, r0, T, out, sun, Ye, Lk, split, keep=keep, horizon=hz, rate_keep=rk, rate_w=rw, **kw_)
            if keep is not None:   # the unit's own heat can't be seen on quiet paths: keep the full fit's
                rm.heat[own_unit] = rm0.heat[own_unit]
        sc = {}
        for part, kp, hz_ in (("all", None, fit.OE_HORIZON_MIN), ("quiet", quiet, fit.OE_HORIZON_MIN),
                              ("night", night, fit.OE_HORIZON_MIN), ("8h", None, 480)):
            kw_ = dict(kw, tau_h=rm.mass_tau_h if rm.mass_k else 0.0)
            _, sc[part] = fit.refine_paths(rid, rm, T, out, sun, Ye, Lk, len(ts), iters=0, start=split, keep=kp,
                                           horizon=hz_, **kw_)
        m2 = copy.deepcopy(m)
        m2.rooms[rid] = rm
        res[name] = {"heldout": sc["all"].get("path_rmse_F"), "paths": sc["all"].get("paths"),
                     "quiet": sc["quiet"].get("path_rmse_F"), "quiet_paths": sc["quiet"].get("paths"),
                     "night": sc["night"].get("path_rmse_F"), "night_paths": sc["night"].get("paths"),
                     "h8": sc["8h"].get("path_rmse_F"), "h8_paths": sc["8h"].get("paths"),
                     "rates": rates(m2, rid, own_unit), "real": real_rates(m2, rows, ts, T, out, sun, Ye, Lk, rid, own_unit),
                     "real_heldout": real_rates(m2, rows, ts, T, out, sun, Ye, Lk, rid, own_unit, start=split),
                     "loss": rm.loss,
                     "leak": rm.leak, "heat": {u: v for u, v in rm.heat.items() if v},
                     "coupling": {j: v for j, v in rm.coupling.items() if v}, "bias": rm.bias,
                     "mass": [rm.mass_tau_h, rm.mass_k]}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--room", default="bedroom_3")
    ap.add_argument("--cut", action="append", required=True)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--test-days", type=float, help="held-out = the last this many days (default: the last quarter)")
    ap.add_argument("--only", help="comma-separated variants to run (default all)")
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    layout = lf.layout_from_config(cfg.get("data", cfg))
    allres = {}
    print("measured rates (F/h):", MEASURED, flush=True)
    for cut in a.cut:
        since = (datetime.fromisoformat(cut) - timedelta(days=a.days)).strftime("%Y-%m-%d")
        seen = {}
        for r in datalog.read_rows(a.data, since):
            if r["t"] < cut:
                seen[r["t"]] = r
        rows = [seen[k] for k in sorted(seen)]
        res = run(rows, layout, a.room, a.only.split(",") if a.only else None, a.test_days)
        allres[cut] = res
        for name, v in res.items():
            print(f"{cut} {name:9s} held-out {v['heldout']} ({v['paths']})  quiet {v['quiet']} ({v['quiet_paths']})  "
                  f"night {v['night']} ({v['night_paths']})  8h {v.get('h8')} ({v.get('h8_paths')})  real(held-out) {v.get('real_heldout')}  rates {v['rates']}  loss {v['loss']} leak {v['leak']} "
                  f"heat {v['heat']} coupling {v['coupling']} bias {v['bias']} mass {v['mass']}", flush=True)
    if a.out:
        json.dump(allres, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
