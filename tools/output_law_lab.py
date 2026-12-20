"""Does a different unit output law forecast better? 2 h physics rollouts from every half hour with the commands really
sent (as learned_score.py), for the Green's fitted model and for the same model with only the units' output law
(k0, k1, ymin, knee) swapped. Rooms scored overall, and separately in "big gap" windows, where some unit's setpoint was
2 F+ past its reading at the start (the case the output law matters most for).

Run (mini PC): ~/room-climate-watch/venv/bin/python tools/output_law_lab.py --data <dir> --since 2026-12-13 \
    --physics room_climate_model.json --outputs outputs.json [--refit-days 30 --skip 15]
"""
from __future__ import annotations

import argparse
import copy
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


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--since", required=True)
    ap.add_argument("--until"); ap.add_argument("--physics", required=True)
    ap.add_argument("--outputs", help="unit -> {k0, k1, ymin, knee} (fit.fit_outputs): swap only the units' output law")
    ap.add_argument("--alt", help="or: a whole second model (room_climate_model.json) to score against --physics")
    ap.add_argument("--lag-min", type=float, default=None, help="give every unit this output lag (min) in both models: a stand-in for the compressor's spin-up")
    ap.add_argument("--every", type=int, default=30); ap.add_argument("--gap", type=float, default=2.0)
    a = ap.parse_args()
    L = lh.Log(lh.load_days(a.data))
    nr = len(L.rooms)
    tz = L.t0.tzinfo
    since = datetime.fromisoformat(a.since); since = since if since.tzinfo else since.replace(tzinfo=tz)
    i0 = max(60, int((since - L.t0).total_seconds() // 60))
    i1 = L.n - lh.HORIZON - 1
    if a.until:
        until = datetime.fromisoformat(a.until); until = until if until.tzinfo else until.replace(tzinfo=tz)
        i1 = min(i1, int((until - L.t0).total_seconds() // 60))
    base = hm.HouseModel.from_dict(json.load(open(a.physics)))
    alt = hm.HouseModel.from_dict(json.load(open(a.alt))) if a.alt else copy.deepcopy(base)
    for u, v in (json.load(open(a.outputs)) if a.outputs else {}).items():
        if u in alt.units:
            for k in ("k0", "k1", "ymin", "knee"):
                setattr(alt.units[u], k, v.get(k))
    if a.lag_min is not None:
        for m in (base, alt):
            for u in m.units.values():
                u.lag_h = a.lag_min / 60
    models = {"current": base, "new law": alt}
    E = {(name, h, big): [] for name in models for h in (30, 60, 120) for big in (False, True)}
    per = {}
    n = nb = 0
    for i in range(i0, i1, a.every):
        if np.isnan(L.T[i, :nr]).all() or np.isnan(L.out[i:i + lh.HORIZON]).any() or (L.mode[i:i + lh.HORIZON] < 0).any() \
                or np.isnan(L.run[i - 60:i + lh.HORIZON]).any():
            continue
        temps = {r: L.T[i, k] for k, r in enumerate(L.rooms)}
        big = False
        for j, u in enumerate(L.units):
            if L.mode[i, j] < 0 or np.isnan(L.sp[i, j]) or u not in base.units:
                continue
            rd = hm.unit_reading(base, u, {r: float(v) for r, v in temps.items() if not np.isnan(v)})
            md = lh.MODES[L.mode[i, j]]
            if rd is not None and md in ("heat", "cool"):
                g = (L.sp[i, j] - rd) if md == "heat" else (rd - L.sp[i, j])
                big |= g >= a.gap
        tr = {name: lh.physics_rollout(L, i, hm, m, 8) for name, m in models.items()}
        n += 1; nb += big
        for h in (30, 60, 120):
            y = L.T[i + h]
            for k in range(nr):
                if np.isnan(y[k]) or np.isnan(L.T[i, k]):
                    continue
                for name in models:
                    e = tr[name][h // 15 - 1][k] - y[k]
                    E[(name, h, False)].append(e)
                    if big:
                        E[(name, h, True)].append(e)
                    if h == 120:
                        per.setdefault((L.rooms[k], name), []).append(e)
    rm = lambda v: float(np.sqrt(np.mean(np.square(v)))) if v else float("nan")
    bias = lambda v: float(np.mean(v)) if v else float("nan")
    print(f"{n} two-hour forecasts ({nb} starting with a unit 2 F+ from its setpoint); F RMSE over rooms")
    for big in (False, True):
        print("  big-gap windows" if big else "  all windows")
        for h in (30, 60, 120):
            print(f"    {h:3d} min  " + "   ".join(f"{name} {rm(E[(name, h, big)]):.3f} (bias {bias(E[(name, h, big)]):+.2f})"
                                                   for name in models))
    print("  per room at 120 min, current / new law:")
    for r in L.rooms:
        if (r, "current") in per:
            print(f"    {r:16s} {rm(per[(r, 'current')]):.2f} / {rm(per[(r, 'new law')]):.2f}")


if __name__ == "__main__":
    main()
