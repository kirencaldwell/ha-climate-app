"""Where does the physics model's forecast error come from: the units' on/off timing, or the rooms' response?
2 h rollouts from every half hour with the commands really sent, two ways:
  free: the model decides when each unit runs (as the planner sees it);
  held: each unit's real running state is given each 5 min (hold=True), only how hard it runs and the rooms are modelled.
held error = thermal error; free minus held = what the on/off logic costs. Also: the model's predicted run fraction
vs the real one per unit, and missed / phantom starts.

Run: ~/room-climate-watch/venv/bin/python tools/onoff_lab.py --data <dir> --since 2026-12-14 --physics model.json
"""
from __future__ import annotations
import argparse, json, os, sys
from datetime import datetime, timedelta
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))
import learned_house as lh  # noqa
import model as hm  # noqa

def roll(L, i, m, steps, held):
    nr = len(L.rooms)
    temps = {r: (float(L.T[i, k]) if not np.isnan(L.T[i, k]) else float(np.nanmean(L.T[i, :nr]))) for k, r in enumerate(L.rooms)}
    temps = {r: temps.get(r, float(np.nanmean(L.T[i, :nr]))) for r in m.rooms}
    masses = dict(temps); lag = {}; comp = {"h": 0.0}
    running = {u: bool(L.run[i, j] > 0.5) for j, u in enumerate(L.units)}
    out, runs = [], []
    for s in range(steps * 3):
        t = i + s * 5
        modes = {u: (lh.MODES[L.mode[t, j]] if L.mode[t, j] >= 0 else "off") for j, u in enumerate(L.units)}
        sps = {u: (None if np.isnan(L.sp[t, j]) else float(L.sp[t, j])) for j, u in enumerate(L.units)}
        fans = {u: (None if L.fan_auto[t, j] else ("quiet" if u == "minisplit_2" else "high")) for j, u in enumerate(L.units)}
        v = L.sunv[t]
        sun = hm.sun_from_irradiance(*v) if v and v[0] is not None else hm.as_sun(0.0)
        if held:
            running = {u: bool(L.run[t, j] > 0.5) for j, u in enumerate(L.units)}
        temps, running, _ = hm.step(m, temps, float(L.out[t]), sun, modes, sps, running, 5 / 60, lag, hold=held,
                                    fans=fans, masses=masses, comp=comp)
        runs.append([1.0 if running.get(u) else 0.0 for u in L.units])
        if s % 3 == 2:
            out.append(np.array([temps.get(r, np.nan) for r in L.rooms]))
    return out, np.array(runs)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--since", required=True)
    ap.add_argument("--until"); ap.add_argument("--physics", required=True); ap.add_argument("--every", type=int, default=30)
    ap.add_argument("--json")
    a = ap.parse_args()
    L = lh.Log(lh.load_days(a.data)); nr = len(L.rooms); tz = L.t0.tzinfo
    s = datetime.fromisoformat(a.since); s = s if s.tzinfo else s.replace(tzinfo=tz)
    i0 = max(60, int((s - L.t0).total_seconds() // 60)); i1 = L.n - lh.HORIZON - 1
    if a.until:
        u_ = datetime.fromisoformat(a.until); u_ = u_ if u_.tzinfo else u_.replace(tzinfo=tz)
        i1 = min(i1, int((u_ - L.t0).total_seconds() // 60))
    m = hm.HouseModel.from_dict(json.load(open(a.physics)))
    E = {k: {} for k in ("free", "held")}
    rf = {u: [[], []] for u in L.units}  # predicted, real run fraction per window
    starts = {u: [0, 0, 0] for u in L.units}  # real starts, model starts within +-30 min of a real one, phantom
    n = 0
    for i in range(i0, i1, a.every):
        if np.isnan(L.T[i, :nr]).all() or np.isnan(L.out[i:i + lh.HORIZON]).any() or (L.mode[i:i + lh.HORIZON] < 0).any() \
                or np.isnan(L.run[i - 60:i + lh.HORIZON]).any():
            continue
        n += 1
        for mode in ("free", "held"):
            tr, runs = roll(L, i, m, 8, mode == "held")
            for k in range(nr):
                y = L.T[i + 120, k]
                if not np.isnan(y):
                    E[mode].setdefault(L.rooms[k], []).append(tr[-1][k] - y)
                    hr = (L.t0 + timedelta(minutes=i)).hour
                    E[mode].setdefault((L.rooms[k], "night" if (hr >= 22 or hr < 7) else "day"), []).append(tr[-1][k] - y)
            if mode == "free":
                real = np.array([[L.run[i + 5 * q, j] for j in range(len(L.units))] for q in range(24)])
                for j, u in enumerate(L.units):
                    rf[u][0].append(runs[:, j].mean()); rf[u][1].append(real[:, j].mean())
                    rs = [q for q in range(1, 24) if real[q, j] > .5 and real[q - 1, j] < .5]
                    ms = [q for q in range(1, 24) if runs[q, j] > .5 and runs[q - 1, j] < .5]
                    starts[u][0] += len(rs)
                    starts[u][1] += sum(any(abs(q - p) <= 6 for p in ms) for q in rs)
                    starts[u][2] += sum(not any(abs(q - p) <= 6 for p in rs) for q in ms)
    rm = lambda v: float(np.sqrt(np.mean(np.square(v))))
    res = {"n": n, "rooms": {}, "units": {}}
    print(f"{n} two-hour forecasts. 2 h error per room: free (model decides on/off) vs held (real on/off given)")
    for r in L.rooms:
        if r in E["free"]:
            f, h = E["free"][r], E["held"][r]
            res["rooms"][r] = {"free": rm(f), "held": rm(h), "free_bias": float(np.mean(f)), "held_bias": float(np.mean(h))}
            print(f"  {r:16s} free {rm(f):.2f} (bias {np.mean(f):+.2f})   held {rm(h):.2f} (bias {np.mean(h):+.2f})")
    for r in L.rooms:
        for part in ("night", "day"):
            if (r, part) in E["free"]:
                f, h = E["free"][(r, part)], E["held"][(r, part)]
                res["rooms"][f"{r}:{part}"] = {"free": rm(f), "held": rm(h), "free_bias": float(np.mean(f)), "held_bias": float(np.mean(h)), "n": len(f)}
                print(f"  {r+' '+part:22s} n={len(f):3d} free {rm(f):.2f} (bias {np.mean(f):+.2f})   held {rm(h):.2f} (bias {np.mean(h):+.2f})")
    print("units: run fraction model/real, real starts, caught by model (+-30 min), phantom model starts")
    for u in L.units:
        p, q = np.mean(rf[u][0]), np.mean(rf[u][1]); st = starts[u]
        res["units"][u] = {"run_model": float(p), "run_real": float(q), "starts": st}
        print(f"  {u:12s} run {p:.2f}/{q:.2f}  starts {st[0]}  caught {st[1]}  phantom {st[2]}")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)

if __name__ == "__main__":
    main()
