"""The rooms' response to a unit starting, against the model's forecast from the same minute: for every start in heat
(unit idle 20+ min, then running), each served room's temperature change over the next 90 min, averaged over starts,
real and as forecast by the physics model (physics_rollout, commands really sent, 5-min steps from the start minute).

Run (mini PC): ~/room-climate-watch/venv/bin/python tools/start_burst.py --data <dir> --since 2026-12-06 \
    --physics room_climate_model.json [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))
import learned_house as lh  # noqa: E402
import model as hm  # noqa: E402

MARKS = (5, 10, 15, 20, 30, 45, 60, 75, 90)


def rollout_minutes(L, i, m, minutes):
    """physics_rollout at 5-min resolution: room temps at each mark (min after i)."""
    nr = len(L.rooms)
    temps = {r: (float(L.T[i, k]) if not np.isnan(L.T[i, k]) else float(np.nanmean(L.T[i, :nr]))) for k, r in enumerate(L.rooms)}
    temps = {r: temps.get(r, float(np.nanmean(L.T[i, :nr]))) for r in m.rooms}
    masses, lag = dict(temps), {}
    running = {u: bool(L.run[i, j] > 0.5) for j, u in enumerate(L.units)}
    comp = {"h": 0.0}
    out = {0: dict(temps)}
    ran = {}
    for s in range(max(minutes) // 5):
        t = i + 5 * s
        modes = {u: (lh.MODES[L.mode[t, j]] if L.mode[t, j] >= 0 else "off") for j, u in enumerate(L.units)}
        sps = {u: (None if np.isnan(L.sp[t, j]) else float(L.sp[t, j])) for j, u in enumerate(L.units)}
        fans = {u: (None if L.fan_auto[t, j] else "high") for j, u in enumerate(L.units)}
        v = L.sunv[t]
        sun = [hm.sun_from_irradiance(*v) if v and v[0] is not None else hm.as_sun(0.0)]
        tr, _, running = hm.rollout(m, temps, modes, sps, running, [float(L.out[t])], sun, 5 / 60, 1, lag, None,
                                    fans=fans, masses=masses, comp=comp)
        temps = tr[-1]
        out[5 * (s + 1)] = dict(temps)
        ran[5 * (s + 1)] = dict(running)
    out["running"] = ran
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--since", required=True)
    ap.add_argument("--physics", required=True); ap.add_argument("--json"); ap.add_argument("--quiet-min", type=int, default=20)
    ap.add_argument("--lead", type=int, default=0, help="forecast from this many minutes before each start (the model must see the start coming)")
    a = ap.parse_args()
    L = lh.Log(lh.load_days(a.data))
    m = hm.HouseModel.from_dict(json.load(open(a.physics)))
    since = datetime.fromisoformat(a.since); since = since if since.tzinfo else since.replace(tzinfo=L.t0.tzinfo)
    i0 = max(60, int((since - L.t0).total_seconds() // 60))
    res = {}
    for j, u in enumerate(L.units):
        if u not in m.units:
            continue
        rooms = [r for r in L.rooms if u in (m.rooms[r].units if r in m.rooms and hasattr(m.rooms[r], "units") else [])]
        rooms = rooms or [r for r in m.units[u].sensor_rooms if r in L.rooms]
        ks = [L.rooms.index(r) for r in rooms]
        real = {r: {t: [] for t in MARKS} for r in rooms}
        pred = {r: {t: [] for t in MARKS} for r in rooms}
        runs, n, starts_seen = [], 0, []
        for i in range(i0, L.n - max(MARKS) - 1):
            if not (L.run[i, j] > 0.5 and L.mode[i, j] == 0) or np.isnan(L.run[i - a.quiet_min:i, j]).any() \
                    or (L.run[i - a.quiet_min:i, j] > 0.5).any() or np.isnan(L.out[i:i + max(MARKS)]).any() \
                    or (L.mode[i:i + max(MARKS)] < 0).any():
                continue
            k_end = i
            while k_end < L.n - 1 and L.run[k_end, j] > 0.5 and k_end - i < 600:
                k_end += 1
            runs.append(k_end - i)
            f = rollout_minutes(L, i - a.lead, m, tuple(t + a.lead for t in MARKS))
            f = {**{t: f[t + a.lead] for t in MARKS}, 0: f[a.lead] if a.lead else f[0],
                 "start_by": next((t - a.lead for t, rr in sorted(f["running"].items()) if rr.get(u)), None)}
            starts_seen.append(f["start_by"])
            n += 1
            for r, k in zip(rooms, ks):
                if np.isnan(L.T[i, k]):
                    continue
                for t in MARKS:
                    if not np.isnan(L.T[i + t, k]):
                        real[r][t].append(L.T[i + t, k] - L.T[i, k])
                        pred[r][t].append(f[t][r] - f[0][r])
        mean = lambda v: round(float(np.mean(v)), 2) if v else None
        res[u] = {"starts": n, "run_min_median": int(np.median(runs)) if runs else None,
                  "rooms": {r: {"real": {t: mean(real[r][t]) for t in MARKS}, "model": {t: mean(pred[r][t]) for t in MARKS}}
                            for r in rooms}}
        print(f"{u}: {n} starts in heat after {a.quiet_min}+ min idle; median run {res[u]['run_min_median']} min")
        if a.lead:
            seen = [x for x in starts_seen if x is not None]
            print(f"    forecast from {a.lead} min before: model starts it within 15 min of the real start in "
                  f"{sum(1 for x in seen if abs(x) <= 15)}/{n}; never within the window in {n - len(seen)}/{n}; "
                  f"median model start {np.median(seen) if seen else float('nan'):+.0f} min vs real")
        print("    room              " + " ".join(f"{t:>6d}" for t in MARKS) + "   (F change since the start: real / model)")
        for r in rooms:
            x = res[u]["rooms"][r]
            print(f"    {r:16s}  " + " ".join(f"{x['real'][t]:+.2f}" if x['real'][t] is not None else "   -  " for t in MARKS))
            print(f"    {'':16s}  " + " ".join(f"{x['model'][t]:+.2f}" if x['model'][t] is not None else "   -  " for t in MARKS))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
