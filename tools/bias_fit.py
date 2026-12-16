"""Disturbance states for the thermal model, fitted by likelihood: per room, a slowly wandering bias b (F per 15 min)

    e_t = T(t+15) - physics one-step prediction(t) = b_t + v_t,   v ~ N(0, r)
    b_{t+1} = b_t + w_t,                                         w ~ N(0, q)

estimated by a Kalman filter, q and r per room chosen by maximum likelihood of the one-step errors on the training days
(Kalman prediction-error likelihood: the method that recovered unbiased parameters where simulation-error fitting did not,
Ham & Kim 2025). Then scored where it matters: 2 h forecasts on the days after --cut-at, physics alone vs physics + the
filtered bias carried forward, per room. Offline: says whether the planner's observer (observer.py) is worth turning on and
how fast it should forget.

    ~/room-climate-watch/venv/bin/python tools/bias_fit.py --data <room_climate_data> --model room_climate_model.json --cut-at 2026-12-12T20:00
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timedelta

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))
import learned_house as lh  # noqa: E402
import model as hm  # noqa: E402

QS = (1e-7, 1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2)     # bias wander per 15 min (F^2)
RS = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.3, 1.0)    # one-step error variance (F^2)


def kalman(e, q, r, b0=0.0, p0=0.05):
    """-> (log-likelihood, filtered bias before each step (what a forecast made then would use))."""
    b, p, ll, before = b0, p0, 0.0, []
    for x in e:
        p += q
        before.append(b)
        if x != x:
            continue
        s = p + r
        ll += -0.5 * (math.log(2 * math.pi * s) + (x - b) ** 2 / s)
        k = p / s
        b += k * (x - b); p *= (1 - k)
    return ll, before


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--model", required=True); ap.add_argument("--cut-at", required=True)
    ap.add_argument("--out")
    ap.add_argument("--select", choices=("likelihood", "2h"), default="likelihood",
                    help="choose q, r by one-step likelihood (textbook) or by 2 h forecast error on the training days (for control)")
    a = ap.parse_args()
    L = lh.Log(lh.load_days(a.data))
    m = hm.HouseModel.from_dict(json.load(open(a.model)))
    tz = L.t0.tzinfo
    c = datetime.fromisoformat(a.cut_at); c = c.replace(tzinfo=tz) if c.tzinfo is None else c
    cut = int((c - L.t0).total_seconds() // 60)
    nr = len(L.rooms)
    grid = list(range(400 - 400 % 15, L.n - lh.HORIZON - 3, 15))
    e = np.full((len(grid), nr), np.nan)       # one-step errors on the 15-min grid
    p8 = np.full((len(grid), nr), np.nan)      # physics 2 h prediction made at each grid point
    for g, i in enumerate(grid):
        if np.isnan(L.out[i:i + lh.HORIZON]).any() or (L.mode[i:i + lh.HORIZON + 3] < 0).any():
            continue
        try:
            pr = lh.physics_rollout(L, i, hm, m, lh.NB)
        except Exception:  # noqa: BLE001
            continue
        e[g] = L.T[i + 15, :nr] - pr[0]
        if g % 2 == 0:   # 2 h forecasts every 30 min
            p8[g] = pr[-1]
    tr = [g for g, i in enumerate(grid) if i + 15 <= cut]
    res = {}
    for k, room in enumerate(L.rooms):
        ek = e[:, k]
        if np.isnan(ek[tr]).all():
            continue
        if a.select == "likelihood":
            best = max(((kalman(ek[:len(tr)], q, r)[0], q, r) for q in QS for r in RS), key=lambda x: x[0])
        else:
            def train_2h(q, r):
                _, bf = kalman(ek[:len(tr)], q, r)
                v = [(p8[g, k] + bf[g] * lh.NB - L.T[grid[g] + lh.HORIZON, k]) for g in tr
                     if p8[g, k] == p8[g, k] and L.T[grid[g] + lh.HORIZON, k] == L.T[grid[g] + lh.HORIZON, k]]
                return -sum(x * x for x in v) / max(1, len(v))
            best = max(((train_2h(q, r), q, r) for q in QS for r in RS), key=lambda x: x[0])
        _, q, r = best
        _, before = kalman(ek, q, r)                     # run causally over everything
        raw, cor = [], []
        for g, i in enumerate(grid):
            if i < cut or p8[g, k] != p8[g, k]:
                continue
            y = L.T[i + lh.HORIZON, k]
            if y != y:
                continue
            raw.append(p8[g, k] - y); cor.append(p8[g, k] + before[g] * lh.NB - y)
        rm = lambda v: math.sqrt(sum(x * x for x in v) / len(v)) if v else None
        res[room] = {"q": q, "r": r, "forget_h": round(0.25 * math.sqrt(r / q), 1), "n_test": len(raw),
                     "physics": rm(raw), "with_bias": rm(cor)}
        print(f"{room:16s} q {q:.0e} r {r:.3f} (memory ~{res[room]['forget_h']} h)  2 h: physics "
              f"{res[room]['physics'] if res[room]['physics'] is None else round(res[room]['physics'], 2)} -> with bias "
              f"{res[room]['with_bias'] if res[room]['with_bias'] is None else round(res[room]['with_bias'], 2)}  n {len(raw)}", flush=True)
    pr_, co_ = [], []
    for v in res.values():
        if v["physics"] is not None:
            pr_.append(v["physics"] ** 2 * v["n_test"]); co_.append(v["with_bias"] ** 2 * v["n_test"])
    n = sum(v["n_test"] for v in res.values() if v["physics"] is not None)
    if n:
        print(f"house 2 h RMSE: physics {math.sqrt(sum(pr_) / n):.3f} -> with bias states {math.sqrt(sum(co_) / n):.3f}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
