"""Train the learned residual (custom_components/room_climate/residual.py): per room, ridge regression of the thermal
model's 2 h error on inputs no command changes (outdoor and sun over the next 2 h, the time of day, the room's own
1 h and 3 h trend, the house's mean minus the room).

    ~/room-climate-watch/venv/bin/python tools/residual_house.py --data <room_climate_data> --model room_climate_model.json \
        [--cut-at 2026-12-14T04:15] [--save room_climate_residual.json] [--report residual_report.json]

The thermal model is rolled out with the commands really sent (learned_house.physics_rollout), so the residual is what it
gets wrong given the units' real behaviour. Scored on the log after --cut-at (default: the last 2 days): physics alone vs
physics + residual, per room, 2 h RMSE. A room keeps its residual only if it helps there (else its weights are zero).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timedelta

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))
import learned_house as lh  # noqa: E402
import model as hm  # noqa: E402
import residual  # noqa: E402

RIDGE = 5.0
CAP = 1.5   # F: the most it may move a room's 2 h forecast


def rows(L, m, lo, hi, every=30):
    """-> list of (i, room index, x, target): target = reading at i+120 minus the thermal model's prediction."""
    nr = len(L.rooms)
    out = []
    for i in range(max(lo, 200), min(hi, L.n - lh.HORIZON - 3), every):
        if np.isnan(L.out[i:i + lh.HORIZON]).any() or (L.mode[i:i + lh.HORIZON + 3] < 0).any():
            continue
        try:
            ph = lh.physics_rollout(L, i, hm, m, lh.NB)[-1]
        except Exception:  # noqa: BLE001
            continue
        now = L.t0 + timedelta(minutes=i)
        with np.errstate(all="ignore"):
            house = float(np.nanmean(L.T[i, :nr]))
        out_mean = float(np.nanmean(L.out[i + 1:i + lh.HORIZON + 1]))
        sun_mean = float(np.nanmean(L.S[i + 1:i + lh.HORIZON + 1, 0])) if hasattr(L, "S") else 0.0
        sun_mean = 0.0 if sun_mean != sun_mean else sun_mean
        for k in range(nr):
            t0, y = L.T[i, k], L.T[i + lh.HORIZON, k]
            if t0 != t0 or y != y or ph[k] != ph[k]:
                continue
            t60, t180 = L.T[i - 60, k], L.T[i - 180, k]
            x = residual.features(now, float(t0), None if t60 != t60 else float(t60), None if t180 != t180 else float(t180),
                                  house, out_mean, sun_mean)
            out.append((i, k, x, float(y - ph[k])))
    return out


def fit_room(X, y):
    X, y = np.array(X), np.array(y)
    pen = RIDGE * np.eye(X.shape[1]); pen[0, 0] = 1e-6   # don't shrink the intercept
    return np.linalg.solve(X.T @ X + pen, X.T @ y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--cut-at"); ap.add_argument("--save"); ap.add_argument("--report")
    a = ap.parse_args()
    t0 = time.time()
    L = lh.Log(lh.load_days(a.data))
    m = hm.HouseModel.from_dict(json.load(open(a.model)))
    tz = L.t0.tzinfo
    if a.cut_at:
        c = datetime.fromisoformat(a.cut_at); c = c.replace(tzinfo=tz) if c.tzinfo is None else c
        cut = int((c - L.t0).total_seconds() // 60)
    else:
        cut = L.n - 2 * 1440
    R = rows(L, m, 0, L.n)
    train = [r for r in R if r[0] + lh.HORIZON <= cut]
    test = [r for r in R if r[0] >= cut]
    rep, rooms = {}, {}
    for k, room in enumerate(L.rooms):
        tr = [(x, y) for i, kk, x, y in train if kk == k]
        te = [(x, y) for i, kk, x, y in test if kk == k]
        if len(tr) < 48:
            continue
        # keep a room's residual only if it helps on the last fifth of the training data (fitted on the rest): the
        # test days must not choose it
        n_fit = int(len(tr) * 0.8)
        wv = fit_room([x for x, _ in tr[:n_fit]], [y for _, y in tr[:n_fit]])
        val = tr[n_fit:]
        cl = lambda w_, x: max(-CAP, min(CAP, float(np.dot(w_, x))))
        v_base = sum(y * y for _, y in val); v_corr = sum((y - cl(wv, x)) ** 2 for x, y in val)
        keep = bool(val) and v_corr < v_base
        w = fit_room([x for x, _ in tr], [y for _, y in tr])
        base = math.sqrt(sum(y * y for _, y in te) / len(te)) if te else None
        corr = math.sqrt(sum((y - (cl(w, x) if keep else 0.0)) ** 2 for x, y in te) / len(te)) if te else None
        rooms[room] = {"w": [float(v) for v in (w if keep else np.zeros_like(w))], "cap": CAP}
        rep[room] = {"n_train": len(tr), "n_test": len(te), "physics_rmse": base, "with_residual": corr, "kept": keep,
                     "val_gain": round(1 - math.sqrt(v_corr / v_base), 3) if v_base else None,
                     "w": dict(zip(residual.FEATURES, [round(float(v), 3) for v in w]))}
        print(f"{room:16s} train {len(tr):5d} test {len(te):4d}  physics {base if base is None else round(base, 2)}  "
              f"+ residual {corr if corr is None else round(corr, 2)}  {'kept' if keep else 'dropped'}", flush=True)
    b2 = [y * y for _, _, _, y in test]
    c2 = []
    for i, k, x, y in test:
        w = rooms.get(L.rooms[k], {}).get("w")
        c2.append((y - (max(-CAP, min(CAP, float(np.dot(w, x)))) if w else 0.0)) ** 2)
    if b2:
        print(f"house 2 h RMSE: physics {math.sqrt(sum(b2) / len(b2)):.3f}, + residual {math.sqrt(sum(c2) / len(c2)):.3f}  ({time.time() - t0:.0f} s)")
    if a.report:
        json.dump({"at": datetime.now(tz).isoformat(), "cut": (L.t0 + timedelta(minutes=cut)).isoformat(), "rooms": rep,
                   "house": {"physics": math.sqrt(sum(b2) / len(b2)) if b2 else None, "with_residual": math.sqrt(sum(c2) / len(c2)) if c2 else None}},
                  open(a.report, "w"), indent=1)
    if a.save:
        json.dump({"kind": "residual", "features": list(residual.FEATURES), "rooms": rooms,
                   "meta": {"exported": time.strftime("%Y-%m-%dT%H:%M:%S"), "trained_until": (L.t0 + timedelta(minutes=cut)).isoformat()}},
                  open(a.save, "w"), indent=1)
        print("saved", a.save)


if __name__ == "__main__":
    main()
