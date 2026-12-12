"""Compare designs of the learned room model on held-out blocks of days: overall accuracy, and "what if we heat now?": for every real
heating start (the unit was off, then ran most of the next hour) the predicted change of its rooms against what they did.

Designs: clock (as live), noclock, linear (a signed linear heating response per room, no trees), hybrid (linear + trees on what is left).
Every design gets the run fractions that really happened, so this scores the room models alone. Offline, read-only.

Run (mini PC): ~/room-climate-watch/venv/bin/python tools/learned_lab.py --data <room_climate_data> [--folds 5] [--out scores.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import learned_house as lh  # noqa: E402

ROOMS = {"air_handler": ["living_room", "dining_area", "kitchen"], "minisplit_1": ["primary_bedroom"], "minisplit_2": ["bedroom_3"]}
DESIGNS = ("clock", "noclock", "linear", "hybrid")


def linear_fit(X, y, nT, nu, hb, ridge=3.0):
    """Signed ridge for one temperature: heating can only warm, cooling can only cool. -> (column indexes, coefficients, intercept)."""
    from scipy.optimize import lsq_linear
    b0 = nT + 5 + nT; NB = lh.NB
    heat = [b0 + j * NB + s for j in range(nu) for s in range(hb + 1)]
    cool = [b0 + (nu + j) * NB + s for j in range(nu) for s in range(hb + 1)]
    cols = [nT + 1, nT + 2, nT + 3, nT + 4] + list(range(nT + 5, nT + 5 + nT)) + heat + cool
    A = X[:, cols]; mu = A.mean(0); sd = A.std(0)
    use = sd > 1e-6; cols = [c for c, u in zip(cols, use) if u]; A = (A[:, use] - mu[use]) / sd[use]
    lo = [0.0 if c in heat else -np.inf for c in cols]; hi = [0.0 if c in cool else np.inf for c in cols]
    lo = [v if v < h else v for v, h in zip(lo, hi)]
    A2 = np.vstack([A, np.sqrt(ridge * len(A) / 1000) * np.eye(len(cols))]); ym = y.mean()
    w = lsq_linear(A2, np.concatenate([y - ym, np.zeros(len(cols))]), bounds=(lo, hi)).x / sd[use]
    return cols, w, float(ym - (mu[use] * w).sum())


def linear_predict(fits, X, K):
    out = np.zeros(len(X))
    for k, (cols, w, b) in fits.items():
        m = K == k
        out[m] = X[m][:, cols] @ w + b
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--trees", type=int, default=60); ap.add_argument("--lr", type=float, default=0.2); ap.add_argument("--out")
    a = ap.parse_args()
    from sklearn.ensemble import HistGradientBoostingRegressor
    L = lh.Log(lh.load_days(a.data)); nT, nu = L.T.shape[1], len(L.units); NB = lh.NB
    day = (np.arange(L.n) // 1440); nd = day[-1] + 1
    fold_of = np.minimum(day * a.folds // nd, a.folds - 1)
    res = {"days": int(nd), "overall": {}, "starts": {}}
    for hb in (1, 3, 7):
        h = (hb + 1) * lh.STEP
        X, Y, K, I = [], [], [], []
        for i in range(60, L.n - h - 1, 10):
            for x, y, k in lh.room_rows(L, i, hb):
                X.append(x); Y.append(y); K.append(k); I.append(i)
        X = np.nan_to_num(np.array(X, dtype=np.float32), nan=0.0); Y = np.array(Y); K = np.array(K); I = np.array(I); F = fold_of[I]
        cst = [0] * X.shape[1]; b0 = nT + 5 + nT
        for q in range(nu * NB):
            cst[b0 + q] = 1; cst[b0 + nu * NB + q] = -1
        gbr = lambda: HistGradientBoostingRegressor(max_iter=a.trees, learning_rate=a.lr, max_leaf_nodes=15, l2_regularization=1.0,
                                                    min_samples_leaf=40, random_state=0, monotonic_cst=cst)
        Xn = X.copy(); Xn[:, -2:] = 0.0
        P = {d: np.full(len(Y), np.nan) for d in DESIGNS}
        for f in range(a.folds):
            te = F == f
            tr = ~te & (np.array([fold_of[min(L.n - 1, i + h)] for i in I]) != f)  # no training window that runs into the held-out days
            P["clock"][te] = gbr().fit(X[tr], Y[tr]).predict(X[te])
            P["noclock"][te] = gbr().fit(Xn[tr], Y[tr]).predict(Xn[te])
            lin = {k: linear_fit(Xn[tr & (K == k)].astype(float), Y[tr & (K == k)], nT, nu, hb) for k in range(nT)
                   if (tr & (K == k)).sum() > 500}
            ltr, lte = linear_predict(lin, Xn[tr], K[tr]), linear_predict(lin, Xn[te], K[te])
            P["linear"][te] = lte
            P["hybrid"][te] = lte + gbr().fit(Xn[tr], Y[tr] - ltr).predict(Xn[te])
        rm = lambda v: float(np.sqrt(np.mean(np.square(v))))
        room = K < len(L.rooms)
        res["overall"][h] = {**{d: rm((P[d] - Y)[room]) for d in DESIGNS}, "nothing": rm(Y[room])}
        print(f"\n{h} min ahead, all rooms, RMSE F: " + "  ".join(f"{k} {v:.3f}" for k, v in res["overall"][h].items()), flush=True)
        for j, u in enumerate(L.units):
            m1 = min(60, h)
            st = {}
            for i in np.unique(I):
                past, nxt = L.runH[i - 30:i + 1, j], L.runH[i + 1:i + 61, j]
                if len(nxt) == 60 and np.nanmean(past) < 0.05 and np.nanmean(nxt) >= 0.6 and np.nansum(L.runC[i - 60:i + h + 1]) == 0:
                    st[i] = 1
            for r in ROOMS[u]:
                k = L.rooms.index(r); m = (K == k) & np.isin(I, list(st))
                if not m.any():
                    continue
                ev = np.sort(I[m]); n = 1 + int((np.diff(ev) > 60).sum())
                row = {"starts": n, "rows": int(m.sum()), "real": float(Y[m].mean()),
                       **{d: [float(P[d][m].mean()), rm((P[d] - Y)[m])] for d in DESIGNS}}
                res["starts"][f"{h}|{u}|{r}"] = row
                print(f"  {u:12s} starts {n:3d} (rows {m.sum():3d}) {r:16s} real {row['real']:+.2f} | "
                      + "  ".join(f"{d} {row[d][0]:+.2f} (rmse {row[d][1]:.2f})" for d in DESIGNS), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
