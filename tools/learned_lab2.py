"""Like learned_lab.py, but scored the way the nightly job is used: train on everything before a day, test on the next `--step` days.

Designs: clock (as live); hybrid (signed linear response + trees, no clock); +gap (also how hard each unit was asked to work: run
fraction x setpoint minus its own reading at the block's start); +recent (rows weigh half as much every `--half` days back).
Run fractions are the ones that really happened. Offline, read-only."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import learned_house as lh  # noqa: E402
from learned_lab import ROOMS  # noqa: E402

DESIGNS = ("clock", "hybrid", "hybrid+recent", "hybrid+gap", "hybrid+gap+recent")


def lin_fit(A, y, lo, hi, w, ridge=3.0):
    from scipy.optimize import lsq_linear
    W = w / w.sum(); mu = W @ A; ym = W @ y; sd = np.sqrt(W @ (A - mu) ** 2); use = sd > 1e-6
    q = np.sqrt(W * len(y)); B = (A[:, use] - mu[use]) / sd[use]; n = use.sum()
    M = np.vstack([B * q[:, None], np.sqrt(ridge * len(y) / 1000) * np.eye(n)])
    c = np.zeros(A.shape[1]); c[use] = lsq_linear(M, np.concatenate([(y - ym) * q, np.zeros(n)]), bounds=(lo[use], hi[use])).x / sd[use]
    return c, ym - mu @ c


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--last", type=int, default=24)
    ap.add_argument("--step", type=int, default=3); ap.add_argument("--half", type=float, default=14); ap.add_argument("--out")
    a = ap.parse_args()
    from sklearn.ensemble import HistGradientBoostingRegressor
    L = lh.Log(lh.load_days(a.data)); nr = len(L.rooms); nT, nu, NB = L.T.shape[1], len(L.units), lh.NB
    res = {}
    for hb in (1, 3, 7):
        h = (hb + 1) * lh.STEP; X, Y, K, I, G = [], [], [], [], []
        for i in range(60, L.n - h - 1, 10):
            g = np.zeros((2, nu, NB))
            for s in range(hb + 1):
                t = i + s * lh.STEP; w = slice(t + 1, t + lh.STEP + 1)
                d = np.nan_to_num(L.sp[min(t + 2, L.n - 1)] - L.T[t, nr:], nan=0.0)
                g[0, :, s] = L.runH[w].mean(0) * np.clip(d, 0, 6); g[1, :, s] = L.runC[w].mean(0) * np.clip(-d, 0, 6)
            for x, y, k in lh.room_rows(L, i, hb):
                X.append(x); Y.append(y); K.append(k); I.append(i); G.append(g.ravel())
        X = np.nan_to_num(np.array(X), nan=0.0); G = np.nan_to_num(np.array(G), nan=0.0); Y = np.array(Y); K = np.array(K); I = np.array(I)
        Xn = X[:, :-2]; b0 = nT + 5 + nT; sg = [1] * (nu * NB) + [-1] * (nu * NB)
        P = {d: np.full(len(Y), np.nan) for d in DESIGNS}
        for d0 in range(L.n // 1440 - a.last, L.n // 1440, a.step):
            c0, c1 = d0 * 1440, (d0 + a.step) * 1440; tr = I + h < c0; te = (I >= c0) & (I < c1)
            if not te.any():
                continue
            for d in DESIGNS:
                Z = X if d == "clock" else np.hstack([Xn, G]) if "gap" in d else Xn
                cst = [0] * b0 + sg + ([0, 0] if d == "clock" else sg if "gap" in d else [])
                w = 0.5 ** ((c0 - I[tr]) / 1440 / a.half) if "recent" in d else np.ones(tr.sum())
                ltr, lte = np.zeros(tr.sum()), np.zeros(te.sum())
                if d != "clock":
                    s = np.array(cst); lo = np.where(s > 0, 0, -np.inf); hi = np.where(s < 0, 0, np.inf)
                    for k in range(nT):
                        m = K[tr] == k
                        if m.sum() > 500:
                            c, b = lin_fit(Z[tr][m], Y[tr][m], lo, hi, w[m]); ltr[m] = Z[tr][m] @ c + b; n = K[te] == k; lte[n] = Z[te][n] @ c + b
                g = HistGradientBoostingRegressor(max_iter=60, learning_rate=0.2, max_leaf_nodes=15, l2_regularization=1.0, min_samples_leaf=40,
                                                  random_state=0, monotonic_cst=cst).fit(Z[tr], Y[tr] - ltr, sample_weight=w)
                P[d][te] = lte + g.predict(Z[te])
        ok = ~np.isnan(P["clock"]); rm = lambda v: float(np.sqrt(np.mean(np.square(v)))); room = (K < nr) & ok
        res[h] = {"overall": {**{d: rm((P[d] - Y)[room]) for d in DESIGNS}, "nothing": rm(Y[room])}}
        print(f"\n{h} min ahead, all rooms, RMSE F (n={room.sum()}): " + "  ".join(f"{k} {v:.3f}" for k, v in res[h]["overall"].items()), flush=True)
        for j, u in enumerate(L.units):
            st = [i for i in np.unique(I[ok]) if i + 61 < L.n and np.nanmean(L.runH[i - 30:i + 1, j]) < .05 and np.nanmean(L.runH[i + 1:i + 61, j]) >= .6
                  and np.nansum(L.runC[i - 60:i + h + 1]) == 0]
            for r in ROOMS[u]:
                m = (K == L.rooms.index(r)) & np.isin(I, st) & ok
                if not m.any():
                    continue
                n = 1 + int((np.diff(np.sort(I[m])) > 60).sum())
                res[h][f"{u}|{r}"] = {"starts": n, "real": float(Y[m].mean()), **{d: [float(P[d][m].mean()), rm((P[d] - Y)[m])] for d in DESIGNS}}
                print(f"  {u:12s} {n:3d} starts {r:16s} real {Y[m].mean():+.2f} | " + "  ".join(f"{d} {P[d][m].mean():+.2f} ({rm((P[d] - Y)[m]):.2f})" for d in DESIGNS), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
