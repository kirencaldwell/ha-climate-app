"""Run the real joint planner on logged house states twice, with the thermal model and with the learned house model,
and compare: mode, first-block commands, cost, time per plan and how many candidate plans it scored. Offline, read-only.

Run (mini PC): ~/room-climate-watch/venv/bin/python tools/learned_plan_check.py --data <room_climate_data> \
    --model room_climate_model.json --learned room_climate_learned.json --config .storage/room_climate
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import timedelta

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))
import learned_house as lh  # noqa: E402
import core, joint, learned, model as hm  # noqa: E402


def rooms_units(cfg, m):
    rooms = []
    for d in cfg["rooms"]:
        if d["id"] not in m.rooms or not d.get("unit"):
            continue
        rooms.append(core.Room(id=d["id"], name=d.get("name", d["id"]), unit=d["unit"], sensor="x",
                               priority=float(d.get("priority", 3)), default_temp=float(d.get("default_temp", 68)),
                               schedule=[core.ScheduleEntry(list(e["days"]), e["start"], float(e["temp"])) for e in d.get("schedule", [])],
                               priority_schedule=[core.PriorityEntry(list(e["days"]), e["start"], float(e["priority"]))
                                                  for e in d.get("priority_schedule", [])],
                               floor=int(d.get("floor", 1))))
    units = [core.Unit(u["id"], u.get("entity", "climate.x"), float(u.get("min_setpoint", 61)), float(u.get("max_setpoint", 88)))
             for u in cfg["units"] if u["id"] in m.units]
    return rooms, units


def main():
    ap = argparse.ArgumentParser()
    for k in ("data", "model", "learned", "config"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--days", type=float, default=3); ap.add_argument("--every-h", type=float, default=3)
    a = ap.parse_args()
    m = hm.HouseModel.from_dict(json.load(open(a.model)))
    LH = learned.LearnedHouse(json.load(open(a.learned)))
    cfg = json.load(open(a.config))["data"]
    settings = core.settings_from(cfg.get("settings"))
    rooms, units = rooms_units(cfg, m)
    L = lh.Log(lh.load_days(a.data))
    nr = len(L.rooms)
    rows = []
    start = L.n - int(a.days * 1440)
    for i in range(start, L.n - 5, int(a.every_h * 60)):
        if np.isnan(L.out[i]) or np.isnan(L.T[i - 30:i + 1, :nr]).all():
            continue
        now = L.t0 + timedelta(minutes=i)
        temps = {r: float(L.T[i, k]) for k, r in enumerate(L.rooms) if not np.isnan(L.T[i, k])}
        running = {u: bool(L.run[i, j] > 0.5) for j, u in enumerate(L.units)}
        hmode = "heat" if (L.mode[i] == 0).any() else "cool" if (L.mode[i] == 1).any() else "off"
        house = core.HouseState(hmode, now - timedelta(hours=6))
        out, sunv = float(L.out[i]), L.sunv[i]
        sun = hm.sun_from_irradiance(*sunv) if sunv and sunv[0] is not None else hm.as_sun(0.0)
        T0 = [float(x) for x in L.T[i]]
        T15 = [float(x) if not np.isnan(x) else T0[k] for k, x in enumerate(L.T[i - 15])]
        T30 = [float(x) if not np.isnan(x) else T0[k] for k, x in enumerate(L.T[i - 30])]
        past = [[float(v) for v in np.nan_to_num(np.nanmean(L.run[i - 59 + 15 * q:i - 44 + 15 * q], axis=0))] for q in range(4)]
        state = {"T0": T0, "T15": T15, "T30": T30, "past_runs": past, "since": [float(x) for x in L.since[i]],
                 "running": [float(x) for x in np.nan_to_num(L.run[i])], "minute": now.hour * 60 + now.minute}
        unit_temps = {u: float(L.T[i, nr + j]) for j, u in enumerate(L.units) if not np.isnan(L.T[i, nr + j])}
        res = {}
        for name, kw in (("physics", {}), ("learned", {"learned": (LH, state), "unit_temps": unit_temps})):
            jp = joint.JointPlanner()
            t0 = time.perf_counter()
            try:
                p = jp.plan(m, rooms, units, temps, now, house, running, out, sun, settings, **kw)
                res[name] = (p, time.perf_counter() - t0)
            except Exception as e:  # noqa: BLE001
                res[name] = (None, f"{type(e).__name__}: {e}")
        pp, tp = res["physics"]; pl, tl = res["learned"]
        print(f"{now:%m-%d %H:%M} house {hmode:4s} out {out:4.0f}F | physics: {pp.mode if pp else tp} "
              f"{ {u: (v or ['?'])[0] for u, v in (pp.pattern if pp else {}).items()} } {tp if isinstance(tp, str) else f'{tp:.1f}s'} "
              f"evals {pp.evals if pp else '-'}")
        if pl is None:
            print(f"      learned FAILED: {tl}")
        else:
            b3 = pl.predicted.get("bedroom_3", [None])
            print(f"      learned: {pl.mode} { {u: (v or ['?'])[0] for u, v in pl.pattern.items()} } {tl:.1f}s evals {pl.evals} "
                  f"| bedroom_3 now {temps.get('bedroom_3')} -> 2 h {b3[-1] if b3 else None} (target {core.target_temp(next(r for r in rooms if r.id == 'bedroom_3'), now)})")
        rows.append((tp, tl))
    ok = [(p, l) for p, l in rows if not isinstance(p, str) and not isinstance(l, str)]
    if ok:
        print(f"\nmedian time per plan: physics {np.median([p for p, _ in ok]):.1f} s, learned {np.median([l for _, l in ok]):.1f} s (mini PC)")


if __name__ == "__main__":
    main()
