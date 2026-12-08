"""Score a trained learned house model (pickle) on a time window: 2 h rollouts from every half hour using the commands
really sent, against what the rooms did, next to the physics model (as fitted on the Green) and "nothing changes".

Run (mini PC): ~/room-climate-watch/venv/bin/python tools/learned_score.py model.pkl --data <dir> --since 2026-12-05T08:40 \
    --physics room_climate_model.json
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))
import learned_house as lh  # noqa: E402
import model as hm  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("pkl"); ap.add_argument("--data", required=True)
    ap.add_argument("--since", required=True); ap.add_argument("--physics")
    a = ap.parse_args()
    M = pickle.load(open(a.pkl, "rb"))
    L = lh.Log(lh.load_days(a.data))
    nr = len(L.rooms)
    since = datetime.fromisoformat(a.since)
    if since.tzinfo is None:
        since = since.replace(tzinfo=L.t0.tzinfo)
    i0 = max(60, int((since - L.t0).total_seconds() // 60))
    pm = hm.HouseModel.from_dict(json.load(open(a.physics))) if a.physics else None
    E = {k: {h: [] for h in (30, 60, 120)} for k in ("learned", "physics", "nothing")}
    per = {}
    n = 0
    for i in range(i0, L.n - lh.HORIZON - 1, 30):
        if np.isnan(L.T[i, :nr]).all() or np.isnan(L.out[i:i + lh.HORIZON]).any() or (L.mode[i:i + lh.HORIZON] < 0).any() \
                or np.isnan(L.run[i - 60:i + lh.HORIZON]).any():
            continue
        tl = lh.rollout(L, i, M["unit_models"], M["room_models"], 8)
        tp = lh.physics_rollout(L, i, hm, pm, 8) if pm else None
        n += 1
        for h in (30, 60, 120):
            y = L.T[i + h]
            for k in range(nr):
                if np.isnan(y[k]) or np.isnan(L.T[i, k]):
                    continue
                el, en = tl[h // 15 - 1][k] - y[k], L.T[i, k] - y[k]
                E["learned"][h].append(el); E["nothing"][h].append(en)
                per.setdefault((L.rooms[k], h), {"learned": [], "physics": [], "nothing": []})
                per[(L.rooms[k], h)]["learned"].append(el); per[(L.rooms[k], h)]["nothing"].append(en)
                if tp:
                    ep = tp[h // 15 - 1][k] - y[k]
                    E["physics"][h].append(ep); per[(L.rooms[k], h)]["physics"].append(ep)
    rm = lambda v: float(np.sqrt(np.mean(np.square(v)))) if v else float("nan")
    bias = lambda v: float(np.mean(v)) if v else float("nan")
    end = L.t0 + __import__("datetime").timedelta(minutes=L.n)
    print(f"{n} two-hour forecasts from {since:%m-%d %H:%M} to {end:%m-%d %H:%M} (F RMSE, rooms)")
    for h in (30, 60, 120):
        print(f"  {h:3d} min  learned {rm(E['learned'][h]):.2f}   physics {rm(E['physics'][h]):.2f}   nothing changes {rm(E['nothing'][h]):.2f}")
    print("  per room at 60 / 120 min, learned / physics / nothing (bias of learned: + = predicted too warm):")
    for r in L.rooms:
        p6, p12 = per.get((r, 60)), per.get((r, 120))
        if p6:
            print(f"    {r:16s} {rm(p6['learned']):.2f} / {rm(p6['physics']):.2f} / {rm(p6['nothing']):.2f}   |   "
                  f"{rm(p12['learned']):.2f} / {rm(p12['physics']):.2f} / {rm(p12['nothing']):.2f}   bias {bias(p12['learned']):+.2f}")


if __name__ == "__main__":
    main()
