"""Does the model know how unsure it is? Forecast ranges vs what really happened.

Two kinds of uncertainty, both learned from the log:
  1. parameters fixed but not pinned down by the data (fit.path_cov -> meta["uncertainty"]; model.sample draws them,
     the covariance widened by --inflate, since the paths overlap and their misses are correlated);
  2. things that change with time and aren't measured (how far a door is open, people in the room): each room gets a
     disturbance d(t), extra F/h, that wanders as an Ornstein-Uhlenbeck process around a mean for the time of day
     (later: for the door's state), d' = mu + a (d - mu) + w. A Kalman filter tracks it from the model's 5-minute misses
     (the units as they really ran); its time constant tau, wander sigma and the misses' noise r are fitted per room by
     maximum likelihood on the training days, the means per regime from the filtered d.

On the test days, from every --every minutes: K scenarios, each a sampled house plus a d path drawn from the filter's
current estimate and wandering on; the units decide on/off themselves (the planner's view). Scored at 30/60/120 min:
how often the real temperature falls inside the scenarios' central 50% and 80% ranges (should be ~50% and ~80%), the
ranges' width, and the scenarios' median error vs the plain model's.

Run: ~/room-climate-watch/venv/bin/python tools/uncertainty_lab.py --data <dir> --physics fit.json \
        --train 2026-12-10 --test 2026-12-17 --until 2026-12-21T08:00 [--inflate 1,10,100] [--k 24]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
from datetime import datetime, timedelta

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))
import learned_house as lh  # noqa: E402
import model as hm  # noqa: E402
import particles as pf  # noqa: E402

H = 5 / 60  # step (h)
TAUS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
SIGMAS = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)     # F/h, the disturbance's stationary spread
RS = (0.05, 0.1, 0.2, 0.4)               # F, a 5-minute step's miss that isn't the disturbance (sensor steps, model)


def regime(t: datetime) -> str:
    return "night" if (t.hour >= 22 or t.hour < 7) else "day"


def inputs(L, t):
    modes = {u: (lh.MODES[L.mode[t, j]] if L.mode[t, j] >= 0 else "off") for j, u in enumerate(L.units)}
    sps = {u: (None if np.isnan(L.sp[t, j]) else float(L.sp[t, j])) for j, u in enumerate(L.units)}
    fans = {u: (None if L.fan_auto[t, j] else ("quiet" if u == "minisplit_2" else "high")) for j, u in enumerate(L.units)}
    v = L.sunv[t]
    sun = hm.sun_from_irradiance(*v) if v and v[0] is not None else hm.as_sun(0.0)
    return modes, sps, fans, sun


def observed(L, t, m):
    nr = len(L.rooms)
    mean = float(np.nanmean(L.T[t, :nr]))
    temps = {r: (float(L.T[t, k]) if not np.isnan(L.T[t, k]) else mean) for k, r in enumerate(L.rooms)}
    return {r: temps.get(r, mean) for r in m.rooms}


def misses(L, m, i0, i1):
    """Per 5-minute step from i0 to i1: the model's miss rate (F/h) for every room, starting each step at the readings
    with the units as they really ran; NaN where a reading is missing. Carries masses, lags, compressor time."""
    rooms = list(m.rooms)
    idx = {r: L.rooms.index(r) for r in rooms if r in L.rooms}
    masses, lag, comp = {}, {}, {"h": 0.0}
    ts, Y = [], []
    for t in range(i0, i1 - 5, 5):
        if np.isnan(L.out[t]) or L.mode[t].min() < 0 or np.isnan(L.run[t]).any():
            masses, lag, comp = {}, {}, {"h": 0.0}
            continue
        temps = observed(L, t, m)
        modes, sps, fans, sun = inputs(L, t)
        run = {u: bool(L.run[t, j] > .5) for j, u in enumerate(L.units)}
        new, _, _ = hm.step(m, temps, float(L.out[t]), sun, modes, sps, run, H, lag, hold=True, fans=fans,
                            masses=masses, comp=comp)
        row = []
        for r in rooms:
            k = idx.get(r)
            a, b = (L.T[t, k], L.T[t + 5, k]) if k is not None else (np.nan, np.nan)
            row.append((b - new[r]) / H if not (np.isnan(a) or np.isnan(b)) else np.nan)
        ts.append(t); Y.append(row)
    return rooms, np.array(ts), np.array(Y)


def kf(y, times, t0, tau, sig, r, mu):
    """Scalar Kalman filter for d along y (miss rates, F/h; NaN = no reading). Returns (loglik, d after each step,
    P after each step). mu: per-step mean (regime). The miss y = d + v, v ~ N(0, (r*sqrt(2)/H)^2)."""
    a = math.exp(-H / tau)
    q = sig ** 2 * (1 - a * a)
    R = 2 * (r / H) ** 2
    d, P = mu[0], sig ** 2
    ll, D, PP = 0.0, [], []
    prev = None
    for k, yk in enumerate(y):
        gap = 1 if prev is None else max(1, (times[k] - prev) // 5)
        prev = times[k]
        ag = a ** gap
        d = mu[k] + ag * (d - mu[k])
        P = ag * ag * P + sig ** 2 * (1 - ag * ag)
        if not np.isnan(yk):
            S = P + R
            e = yk - d
            ll += -0.5 * (math.log(2 * math.pi * S) + e * e / S)
            K = P / S
            d += K * e
            P *= (1 - K)
        D.append(d); PP.append(P)
    return ll, np.array(D), np.array(PP)


def fit_dist(L, rooms, ts, Y):
    """Per room: tau, sigma, r by maximum likelihood, and the regime means of d (two passes: means from a first
    filter with mean 0)."""
    out = {}
    regs = [regime(L.t0 + timedelta(minutes=int(t))) for t in ts]
    for j, r in enumerate(rooms):
        y = Y[:, j]
        if np.isnan(y).all():
            continue
        mu = {"day": 0.0, "night": 0.0}
        best = None
        for _ in range(2):
            mus = np.array([mu[g] for g in regs])
            best = max(((kf(y, ts, ts[0], tau, s, rr, mus)[0], tau, s, rr) for tau in TAUS for s in SIGMAS for rr in RS))
            _, D, _ = kf(y, ts, ts[0], best[1], best[2], best[3], mus)
            mu = {g: float(np.mean([D[k] for k in range(len(D)) if regs[k] == g])) for g in ("day", "night")}
        out[r] = {"tau": best[1], "sigma": best[2], "r": best[3], "mu": mu, "ll": best[0]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--physics", required=True)
    ap.add_argument("--train", required=True); ap.add_argument("--test", required=True); ap.add_argument("--until")
    ap.add_argument("--inflate", default="1,10,100"); ap.add_argument("--k", type=int, default=24)
    ap.add_argument("--every", type=int, default=60); ap.add_argument("--json")
    ap.add_argument("--no-dist", action="store_true", help="parameter uncertainty only (no wandering disturbance)")
    ap.add_argument("--temper", type=float, default=1.0, help="particles: share of each step's miss counted in the weights")
    ap.add_argument("--particles", action="store_true", help="scenarios from a live particle filter (particles.py) run over the log, not fixed draws")
    a = ap.parse_args()
    L = lh.Log(lh.load_days(a.data)); tz = L.t0.tzinfo
    at = lambda s: int(((lambda d: d if d.tzinfo else d.replace(tzinfo=tz))(datetime.fromisoformat(s)) - L.t0).total_seconds() // 60)
    i_tr, i_te = at(a.train), at(a.test)
    i_end = min(at(a.until) if a.until else L.n, L.n) - lh.HORIZON - 1
    m = hm.HouseModel.from_dict(json.load(open(a.physics)))
    rooms, ts_tr, Y_tr = misses(L, m, i_tr, i_te)
    dist = fit_dist(L, rooms, ts_tr, Y_tr)
    print("disturbance per room (fitted on the training days): tau h, sigma F/h, r F, mean day/night F/h")
    for r, v in dist.items():
        print(f"  {r:16s} tau {v['tau']:.1f}  sigma {v['sigma']:.2f}  r {v['r']:.2f}  mu {v['mu']['day']:+.2f}/{v['mu']['night']:+.2f}")
    # the filter over the test days (causal: d at an origin uses only misses before it)
    rooms2, ts_te, Y_te = misses(L, m, i_tr, i_end + lh.HORIZON)
    filt = {}
    for j, r in enumerate(rooms2):
        if r not in dist:
            continue
        v = dist[r]
        regs = [regime(L.t0 + timedelta(minutes=int(t))) for t in ts_te]
        _, D, P = kf(Y_te[:, j], ts_te, ts_te[0], v["tau"], v["sigma"], v["r"], np.array([v["mu"][g] for g in regs]))
        filt[r] = (D, P)
    pos = {int(t): k for k, t in enumerate(ts_te)}
    unc = (m.meta or {}).get("uncertainty") or {}
    print(f"rooms with parameter uncertainty: {sorted(unc)}")
    # --inflate: comma-separated variance factors, or a JSON file of room id -> factor (fitted per room)
    if a.particles:
        return run_particles(a, L, m, dist, rooms, i_tr, i_te, i_end)
    inflates = [json.load(open(a.inflate))] if a.inflate.endswith(".json") else [float(x) for x in a.inflate.split(",")]
    hz = (30, 60, 120)
    res = {}
    for inf in inflates:
        rng = random.Random(0); nrng = np.random.default_rng(0)
        cover = {(r, h, q): [] for r in rooms for h in hz for q in (50, 80)}
        width = {(r, h): [] for r in rooms for h in hz}
        err_med = {(r, h): [] for r in rooms for h in hz}; err_nom = {(r, h): [] for r in rooms for h in hz}
        n = 0
        split = {}
        for i in range(i_te, i_end, a.every):
            i5 = i - ((i - int(ts_te[0])) % 5)
            if i5 - 5 not in pos or np.isnan(L.out[i5:i5 + lh.HORIZON]).any() or (L.mode[i5:i5 + lh.HORIZON] < 0).any() \
                    or np.isnan(L.run[i5:i5 + lh.HORIZON]).any():
                continue
            kpos = pos[i5 - 5]
            n += 1
            sims = []
            for s in range(a.k + 1):
                nominal = s == a.k
                mm = m if nominal else hm.sample(m, rng, inf)
                temps = observed(L, i5, m)
                masses, lag, comp = dict(temps), {}, {"h": 0.0}
                running = {u: bool(L.run[i5, j] > .5) for j, u in enumerate(L.units)}
                d = {}
                for r, (D, P) in filt.items():
                    d[r] = 0.0 if (nominal or a.no_dist) else float(D[kpos] + math.sqrt(max(P[kpos], 0)) * nrng.standard_normal())
                path = {}
                for st in range(lh.HORIZON // 5):
                    t = i5 + 5 * st
                    modes, sps, fans, sun = inputs(L, t)
                    if not (nominal or a.no_dist):
                        g = regime(L.t0 + timedelta(minutes=t))
                        for r in d:
                            v = dist[r]; ag = math.exp(-H / v["tau"])
                            d[r] = v["mu"][g] + ag * (d[r] - v["mu"][g]) + v["sigma"] * math.sqrt(1 - ag * ag) * nrng.standard_normal()
                    temps, running, _ = hm.step(mm, temps, float(L.out[t]), sun, modes, sps, running, H, lag, fans=fans,
                                                masses=masses, comp=comp, offsets=dict(d) if d else None)
                    if (st + 1) * 5 in hz:
                        path[(st + 1) * 5] = dict(temps)
                sims.append(path)
            # did the house act in this window? a unit started, or a setpoint moved 1 F+ (the closest the log gets to
            # "what happens if the controller does something different")
            seg = slice(i5, i5 + lh.HORIZON)
            act = bool(((L.run[i5 + 1:i5 + lh.HORIZON] > .5) & (L.run[i5:i5 + lh.HORIZON - 1] < .5)).any()) or \
                bool((np.nanmax(L.sp[seg], axis=0) - np.nanmin(L.sp[seg], axis=0) >= 1.0).any())
            for h in hz:
                for r in rooms:
                    k = L.rooms.index(r) if r in L.rooms else None
                    if k is None or np.isnan(L.T[i5 + h, k]):
                        continue
                    y = L.T[i5 + h, k]
                    v = np.array([sm[h][r] for sm in sims[:-1]])
                    for q in (50, 80):
                        lo, hi = np.percentile(v, [50 - q / 2, 50 + q / 2])
                        cover[(r, h, q)].append(lo <= y <= hi)
                        split.setdefault((act, h, q), []).append(lo <= y <= hi)
                        if r == "bedroom_3":
                            split.setdefault(("b3", act, h, q), []).append(lo <= y <= hi)
                    width[(r, h)].append(float(np.percentile(v, 90) - np.percentile(v, 10)))
                    err_med[(r, h)].append(float(np.median(v) - y)); err_nom[(r, h)].append(sims[-1][h][r] - y)
        rm = lambda x: float(np.sqrt(np.mean(np.square(x)))) if x else float("nan")
        print(f"\ninflate {inf if isinstance(inf, dict) else format(inf, 'g')}{' (parameters only)' if a.no_dist else ''}: {n} forecasts. per room at 30/60/120 min: "
              f"in 50% range, in 80% range, 80% width F, error median/plain")
        key = "per-room" if isinstance(inf, dict) else inf
        res[key] = {}
        for r in rooms:
            if not err_nom[(r, 120)]:
                continue
            cells = []
            for h in hz:
                c50, c80 = np.mean(cover[(r, h, 50)]), np.mean(cover[(r, h, 80)])
                cells.append(f"{c50:4.0%} {c80:4.0%} w{np.mean(width[(r, h)]):4.1f} e{rm(err_med[(r, h)]):.2f}/{rm(err_nom[(r, h)]):.2f}")
                res[key].setdefault(r, {})[h] = {"in50": float(c50), "in80": float(c80), "w80": float(np.mean(width[(r, h)])),
                                                  "rmse_median": rm(err_med[(r, h)]), "rmse_plain": rm(err_nom[(r, h)])}
            print(f"  {r:16s} " + " | ".join(cells))
        allc = {h: (np.mean([c for r in rooms for c in cover[(r, h, 50)]]), np.mean([c for r in rooms for c in cover[(r, h, 80)]])) for h in hz}
        print("  all rooms        " + " | ".join(f"{h} min {allc[h][0]:.0%}/{allc[h][1]:.0%}" for h in hz))
        for act in (True, False):
            lab = "acted (start / setpoint move)" if act else "quiet windows"
            print(f"  {lab:30s} " + " | ".join(
                f"{h} min {np.mean(split.get((act, h, 50), [np.nan])):.0%}/{np.mean(split.get((act, h, 80), [np.nan])):.0%}"
                f" (Davis {np.mean(split.get(('b3', act, h, 80), [np.nan])):.0%})" for h in hz)
                + f"  n={len(split.get((act, 120, 80), [])) // max(1, len(rooms))}")
        res[key]["split"] = {f"{'acted' if act else 'quiet'}_{h}_{q}": float(np.mean(split[(act, h, q)]))
                             for act in (True, False) for h in hz for q in (50, 80) if (act, h, q) in split}
    if a.json:
        json.dump({"dist": dist, "res": {str(k): v for k, v in res.items()}}, open(a.json, "w"), indent=1)


def run_particles(a, L, m, dist, rooms, i_tr, i_te, i_end):
    """The particle filter run causally over the log from the training start; at each origin, K scenarios drawn from
    it, each rolled out with its disturbance wandering on (as in main); scored the same way."""
    inflate = json.load(open(a.inflate)) if a.inflate.endswith(".json") else float(a.inflate.split(",")[0])
    hf = pf.HouseFilter(m, n=a.k, inflate=inflate, dists={r: pf.Dist.from_dict(v) for r, v in dist.items()},
                       temper=a.temper)
    rng = random.Random(0); nrng = np.random.default_rng(0)
    hz = (30, 60, 120)
    cover = {}; width = {}; err = {}; split = {}
    origins = set(range(i_te, i_end, a.every))
    n = 0
    t = i_tr
    while t < i_end:
        ok = not (np.isnan(L.out[t]) or L.mode[t].min() < 0 or np.isnan(L.run[t]).any())
        if t >= i_te and (t - i_te) % a.every == 0 and ok and not np.isnan(L.out[t:t + lh.HORIZON]).any() \
                and (L.mode[t:t + lh.HORIZON] >= 0).all() and not np.isnan(L.run[t:t + lh.HORIZON]).any():
            n += 1
            seg = slice(t, t + lh.HORIZON)
            act = bool(((L.run[t + 1:t + lh.HORIZON] > .5) & (L.run[t:t + lh.HORIZON - 1] < .5)).any()) or \
                bool((np.nanmax(L.sp[seg], axis=0) - np.nanmin(L.sp[seg], axis=0) >= 1.0).any())
            sims = []
            for mm, offs, masses0 in hf.scenarios(a.k, rng):
                temps = observed(L, t, m)
                masses = dict(temps); masses.update(masses0)
                lag, comp = {}, {"h": 0.0}
                running = {u: bool(L.run[t, j] > .5) for j, u in enumerate(L.units)}
                d = dict(offs); path = {}
                for st in range(lh.HORIZON // 5):
                    tt = t + 5 * st
                    modes, sps, fans, sun = inputs(L, tt)
                    g = regime(L.t0 + timedelta(minutes=tt))
                    for r in d:
                        v = hf.rooms[r].dist; ag = math.exp(-H / v.tau)
                        d[r] = v.mu[g] + ag * (d[r] - v.mu[g]) + v.sigma * math.sqrt(1 - ag * ag) * nrng.standard_normal()
                    temps, running, _ = hm.step(mm, temps, float(L.out[tt]), sun, modes, sps, running, H, lag, fans=fans,
                                                masses=masses, comp=comp, offsets=dict(d))
                    if (st + 1) * 5 in hz:
                        path[(st + 1) * 5] = dict(temps)
                sims.append(path)
            for h in hz:
                for r in rooms:
                    k = L.rooms.index(r) if r in L.rooms else None
                    if k is None or np.isnan(L.T[t + h, k]):
                        continue
                    y = L.T[t + h, k]
                    v = np.array([sm[h][r] for sm in sims])
                    for q in (50, 80):
                        lo, hi = np.percentile(v, [50 - q / 2, 50 + q / 2])
                        cover.setdefault((r, h, q), []).append(lo <= y <= hi)
                        split.setdefault((act, h, q), []).append(lo <= y <= hi)
                        if r == "bedroom_3":
                            split.setdefault(("b3", act, h, q), []).append(lo <= y <= hi)
                    width.setdefault((r, h), []).append(float(np.percentile(v, 90) - np.percentile(v, 10)))
                    err.setdefault((r, h), []).append(float(np.median(v) - y))
        # advance the filter by one 5-minute step
        if ok and t + 5 < L.n:
            temps = observed(L, t, m)
            nxt = {r: (float(L.T[t + 5, L.rooms.index(r)]) if r in L.rooms and not np.isnan(L.T[t + 5, L.rooms.index(r)]) else None)
                   for r in m.rooms}
            modes, sps, fans, sun = inputs(L, t)
            run = {u: bool(L.run[t, j] > .5) for j, u in enumerate(L.units)}
            hf.update(L.t0 + timedelta(minutes=t), temps, nxt, float(L.out[t]), sun, modes, sps, run, fans)
        t += 5
    rm = lambda x: float(np.sqrt(np.mean(np.square(x)))) if x else float("nan")
    print(f"\nparticles (n={a.k}, temper {a.temper}, inflate {inflate}): {n} forecasts. per room at 30/60/120 min: in 50%, in 80%, width, median error")
    for r in rooms:
        if (r, 120) not in err:
            continue
        print(f"  {r:16s} " + " | ".join(f"{np.mean(cover[(r, h, 50)]):4.0%} {np.mean(cover[(r, h, 80)]):4.0%} "
                                          f"w{np.mean(width[(r, h)]):4.1f} e{rm(err[(r, h)]):.2f}" for h in hz))
    print("  all rooms        " + " | ".join(f"{h} min {np.mean([c for r in rooms for c in cover.get((r, h, 50), [])]):.0%}/"
                                             f"{np.mean([c for r in rooms for c in cover.get((r, h, 80), [])]):.0%}" for h in hz))
    for act in (True, False):
        lab = "acted (start / setpoint move)" if act else "quiet windows"
        print(f"  {lab:30s} " + " | ".join(
            f"{h} min {np.mean(split.get((act, h, 50), [np.nan])):.0%}/{np.mean(split.get((act, h, 80), [np.nan])):.0%}"
            f" (Davis {np.mean(split.get(('b3', act, h, 80), [np.nan])):.0%})" for h in hz))
    print("  filter now:", json.dumps(hf.summary())[:1500])


if __name__ == "__main__":
    main()
