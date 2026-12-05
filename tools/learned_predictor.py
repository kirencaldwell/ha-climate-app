"""Prototype: a learned room-temperature predictor that takes the house's inputs, for the MPC to ask "what if".

For each room and horizon (30/60/120 min) it predicts the temperature change from: the current temperatures of all rooms
(and their recent trend), the outdoor temperature and sun over the horizon, the hour, and what each unit does over the
horizon (the fraction of minutes heating and cooling, the plan's inputs). It is scored out of sample, walk-forward by day,
against "nothing changes". `--counterfactual` flips each unit's duty and checks the predicted effect has the right sign.

Run (mini PC): ~/room-climate-watch/venv/bin/python tools/learned_predictor.py --data <room_climate_data dir>
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
from datetime import datetime

import numpy as np

HORIZONS = (30, 60, 120)
STEP = 5  # minutes: samples are taken every 5 min from the minute log


def load_days(path):
    days = {}
    for f in sorted(glob.glob(os.path.join(path, "*.jsonl*"))):
        day = os.path.basename(f).split(".")[0]
        opener = gzip.open if f.endswith(".gz") else open
        try:
            rows = [json.loads(l) for l in opener(f, "rt") if l.strip()]
        except Exception:
            continue
        if len(rows) > len(days.get(day, [])):
            days[day] = rows
    return days


def build(days):
    """One array per minute over the whole log (gaps filled by marking NaN): rooms' temps, units' heat/cool, outdoor, sun."""
    recs = [r for d in sorted(days) for r in days[d]]
    t0 = datetime.fromisoformat(recs[0]["t"])
    rooms = sorted({k for r in recs for k, v in r["rooms"].items() if v.get("temp") is not None})
    units = sorted({k for r in recs for k in (r.get("units") or {})})
    n = int((datetime.fromisoformat(recs[-1]["t"]) - t0).total_seconds() // 60) + 1
    T = np.full((n, len(rooms)), np.nan)
    H = np.zeros((n, len(units))); C = np.zeros((n, len(units)))
    ok = np.zeros(n, bool)
    out = np.full(n, np.nan); sun = np.full(n, np.nan)
    for r in recs:
        i = int((datetime.fromisoformat(r["t"]) - t0).total_seconds() // 60)
        if not 0 <= i < n:
            continue
        ok[i] = True
        for j, k in enumerate(rooms):
            v = (r["rooms"].get(k) or {}).get("temp")
            if v is not None:
                T[i, j] = v
        for j, k in enumerate(units):
            a = ((r.get("units") or {}).get(k) or {}).get("action")
            H[i, j] = 1.0 if a == "heating" else 0.0
            C[i, j] = 1.0 if a == "cooling" else 0.0
        out[i] = r.get("outdoor") if r.get("outdoor") is not None else np.nan
        sun[i] = ((r.get("sun") or {}).get("ghi") or 0.0)
    # fill short gaps by carrying the last value (rooms) so features exist
    for j in range(T.shape[1]):
        s = T[:, j]; m = np.isnan(s)
        idx = np.where(~m, np.arange(n), 0); np.maximum.accumulate(idx, out=idx); filled = s[idx]
        gap = np.arange(n) - idx
        filled[(gap > 30) | (idx == 0) & m] = np.nan
        T[:, j] = filled
    for arr in (out, sun):
        m = np.isnan(arr); idx = np.where(~m, np.arange(n), 0); np.maximum.accumulate(idx, out=idx); arr[:] = arr[idx]
    return t0, rooms, units, T, H, C, out, sun, ok


def features(i, h, T, H, C, out, sun, t0, rooms):
    """Feature vector for predicting every room's change over the next h minutes, from state at minute i and the plan's inputs."""
    cur = T[i]
    tr30 = cur - T[i - 30]; tr10 = cur - T[i - 10]
    hf = H[i + 1:i + h + 1].mean(axis=0); cf = C[i + 1:i + h + 1].mean(axis=0)
    hp = H[i - 29:i + 1].mean(axis=0); cp = C[i - 29:i + 1].mean(axis=0)  # recent history of the units
    o = out[i + 1:i + h + 1].mean(); o0 = out[i]; s = sun[i + 1:i + h + 1].mean(); s0 = sun[i]
    mins = (t0.hour * 60 + t0.minute + i) % 1440
    hs, hc = np.sin(2 * np.pi * mins / 1440), np.cos(2 * np.pi * mins / 1440)
    glob_f = np.concatenate([[o, o0, s, s0, hs, hc], hf, cf, hp, cp])
    return cur, tr10, tr30, glob_f


def dataset(T, H, C, out, sun, t0, rooms, h):
    n = len(T); X = []; Y = []; idx = []
    ci = {r: j for j, r in enumerate(rooms)}
    for i in range(60, n - h - 1, STEP):
        if np.isnan(T[i]).all() or np.isnan(out[i + h]):
            continue
        cur, tr10, tr30, g = features(i, h, T, H, C, out, sun, t0, rooms)
        fut = T[i + h]
        for j, r in enumerate(rooms):
            if np.isnan(cur[j]) or np.isnan(fut[j]) or np.isnan(tr30[j]):
                continue
            nb = np.nan_to_num(cur - cur[j], nan=0.0)  # all rooms relative to this one (neighbour effects, any layout)
            X.append(np.concatenate([[j == k for k in range(len(rooms))], [cur[j], tr10[j], tr30[j]], nb, g]))
            Y.append(fut[j] - cur[j]); idx.append((i, j))
    return np.array(X, float), np.array(Y, float), np.array(idx)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--test-days", type=int, default=7)
    ap.add_argument("--counterfactual", action="store_true"); a = ap.parse_args()
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    days = load_days(a.data)
    t0, rooms, units, T, H, C, out, sun, ok = build(days)
    print("days", len(days), "rooms", rooms, "units", units, "minutes", len(T))
    nd = (len(T) // 1440); cut = len(T) - a.test_days * 1440
    for h in HORIZONS:
        X, Y, idx = dataset(T, H, C, out, sun, t0, rooms, h)
        tr = idx[:, 0] < cut - h; te = idx[:, 0] >= cut
        base = np.sqrt(np.mean(Y[te] ** 2))
        ridge = Ridge(alpha=3.0).fit(X[tr], Y[tr])
        gb = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0, random_state=0).fit(X[tr], Y[tr])
        pr, pg = ridge.predict(X[te]), gb.predict(X[te])
        e = lambda p: np.sqrt(np.mean((Y[te] - p) ** 2))
        print(f"h={h:3d}  nothing {base:.3f}   ridge {e(pr):.3f}   boosted trees {e(pg):.3f}   blend {e((pr + pg) / 2):.3f}   n={te.sum()}")
        per = {}
        for j, r in enumerate(rooms):
            m = idx[te][:, 1] == j
            if m.sum() > 20:
                per[r] = (np.sqrt(np.mean(Y[te][m] ** 2)), np.sqrt(np.mean((Y[te][m] - pg[m]) ** 2)))
        print("   per room (nothing -> trees):", "  ".join(f"{r} {b:.2f}->{g:.2f}" for r, (b, g) in per.items()))
        if a.counterfactual and h == 60:
            # flip each unit's duty over the horizon for the rows where it was heating a lot / not at all; compare predictions
            nu = len(units); gstart = len(rooms) + 3 + len(rooms) + 6  # index where unit duties start in X
            for u, name in enumerate(units):
                own = [j for j, r in enumerate(rooms) if any(r == k for k in [])]
                Xa = X[te].copy(); Xb = X[te].copy()
                Xa[:, gstart + u] = 0.0; Xb[:, gstart + u] = 1.0           # heat duty 0 vs 1
                Xa[:, gstart + nu + u] = 0.0; Xb[:, gstart + nu + u] = 0.0   # no cooling in either
                d = gb.predict(Xb) - gb.predict(Xa)
                byroom = {r: d[idx[te][:, 1] == j].mean() for j, r in enumerate(rooms) if (idx[te][:, 1] == j).any()}
                print(f"   counterfactual {name}: heating the whole hour vs not at all changes the 60-min prediction by (F):",
                      "  ".join(f"{r} {v:+.2f}" for r, v in byroom.items()))


if __name__ == "__main__":
    main()
