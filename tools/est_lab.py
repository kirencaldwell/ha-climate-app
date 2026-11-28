"""A laboratory for the achievable-error estimator: several designs, scored against what the real planner achieved in simulation.

    python3 tools/est_lab.py [--runs reviews/estimator/runs.jsonl] [--designs all] [--limit N]

Reads the draws recorded by tools/est_collect.py and, for each, predicts every room's RMS error with each design, from the
planner's own (nominal) model, the true weather, the start temperatures, and the targets and weights of the draw. Prints how
well each design matches the planner: error in degrees, bias, correlation, and the house error.

Designs are dicts of options (see DESIGNS). numpy / scipy only here; the winner is ported to balance.py (pure Python).
"""
import argparse, json, math, os, sys
from datetime import datetime, timedelta
import os as _os
_os.environ.setdefault('OMP_NUM_THREADS', '1'); _os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
from scipy.linalg import expm
from scipy.optimize import lsq_linear

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))
import coupled  # noqa: E402
import core  # noqa: E402
import disturbed  # noqa: E402
import balance  # noqa: E402
import random as _random

SUB, SAMPLE = 5, 15


class Lab:
    def __init__(self, model, rooms, units, T0, start, hours, outdoor, sun, mode, block_min, use_mass=True, leak_mask=None, offsets=None, effect_scale=None):
        self.rooms = [r for r in rooms if r in model.rooms]
        self.units, self.mode, self.start, self.hours, self.bm = list(units), mode, start, hours, block_min
        n, k = len(self.rooms), len(self.units)
        self.n, self.k = n, k
        ix = {r: i for i, r in enumerate(self.rooms)}
        rm = [model.rooms[r] for r in self.rooms]
        A = np.zeros((2 * n, 2 * n))
        for i, r in enumerate(rm):
            A[i, i] -= r.loss
            for j, c in r.coupling.items():
                if j in ix and c:
                    A[i, i] -= c; A[i, ix[j]] += c
            if use_mass and r.mass_k:
                A[i, i] -= r.mass_k; A[i, n + i] += r.mass_k
                tau = max(r.mass_tau_h, 0.05)
                A[n + i, i] += 1 / tau; A[n + i, n + i] -= 1 / tau
        self.A = A
        es = effect_scale or {}
        self.G = np.array([[(r.heat.get(u, 0.0) if mode == "heat" else -r.cool.get(u, 0.0)) * (es.get(self.rooms[i], {}) or {}).get(u, 1.0)
                            for u in self.units] for i, r in enumerate(rm)])  # n x k
        # leak: a room whose unit u idles gains `leak[u]` per unit of the OTHER units' output (shared compressor), heat mode only
        self.LK = np.array([[r.leak.get(u, 0.0) for u in self.units] for r in rm]) if mode == "heat" else np.zeros((n, k))  # n x k
        dt = SUB / 60
        nsub = int(round(hours * 60 / SUB))
        per_block = block_min // SUB
        per_sample = SAMPLE // SUB
        self.nblocks = max(1, math.ceil(nsub / per_block))
        self.sample_idx = list(range(per_sample, nsub + 1, per_sample))
        self.times = [start + timedelta(minutes=SUB * s) for s in self.sample_idx]
        drive = np.zeros((nsub, 2 * n))
        for s in range(nsub):
            t = start + timedelta(minutes=SUB * s)
            o, sv = outdoor(t), sun(t) or {}
            for i, r in enumerate(rm):
                d = r.bias + (offsets or {}).get(self.rooms[i], 0.0) + r.solar * sv.get("h", 0.0) + sum(c * sv.get(w, 0.0) for w, c in r.sun_dir.items())
                if o is not None:
                    d += r.loss * o
                drive[s, i] = d
        Ad = expm(A * dt)
        N2 = 2 * n
        Mx = np.zeros((2 * N2, 2 * N2)); Mx[:N2, :N2] = A * dt; Mx[:N2, N2:] = np.eye(N2) * dt
        Gam = expm(Mx)[:N2, N2:] / dt * dt                    # integral of exp(A s) over one step: exact response to a constant input
        self.Ad, self.Gam = Ad, Gam
        sset = set(self.sample_idx)
        x = np.concatenate([np.array([T0[r] for r in self.rooms]), np.array([T0[r] for r in self.rooms])])
        self.T0 = x[:n].copy()
        free = []
        for s in range(nsub):
            x = Ad @ x + Gam @ drive[s]
            if (s + 1) in sset:
                free.append(x[:n].copy())
        self.free = np.array(free)                      # S x n
        m = self.nblocks * k
        X = np.zeros((2 * n, m))
        phi = []
        Ginp = np.zeros((2 * n, k)); Ginp[:n] = self.G
        GamG = Gam @ Ginp                               # 2n x k
        # leak_mask[b][u] True: unit u idles in block b, so rooms with a leak on u receive it from the other units' effort
        mask = leak_mask if leak_mask is not None else np.zeros((self.nblocks, k), dtype=bool)
        GamB = {}
        for b in range(self.nblocks):
            cols = np.zeros((N2, k))
            for v in range(k):
                g = self.G[:, v].copy()
                for u in range(k):
                    if u != v and mask[b][u]:
                        g = g + self.LK[:, u]
                cols[:n, v] = g
            GamB[b] = Gam @ cols
        for s in range(nsub):
            b = s // per_block
            X = Ad @ X
            for u in range(k):
                X[:, b * k + u] += GamB[b][:, u]
            if (s + 1) in sset:
                phi.append(X[:n].copy())
        self.phi = np.array(phi)                        # S x n x m
        self.m = m

    def temps(self, a):
        return self.free + np.einsum("sim,m->si", self.phi, a)


def make_inputs(lab, rooms_by_id, controlled, settings, dead_band, band_scale=1.0):
    S = len(lab.times)
    ci = [lab.rooms.index(r) for r in controlled if r in lab.rooms]
    W = np.zeros((S, len(ci))); TG = np.zeros((S, len(ci))); BL = np.zeros((S, len(ci))); AB = np.zeros((S, len(ci)))
    for si, t in enumerate(lab.times):
        for c, i in enumerate(ci):
            r = rooms_by_id[lab.rooms[i]]
            w = core.room_priority(r, t)
            W[si, c] = core.error_weight(w, settings.allowable_ref_f)
            TG[si, c] = core.target_temp(r, t)
            bl, ab = core.room_band(w, settings)
            BL[si, c], AB[si, c] = (bl * band_scale, ab * band_scale) if dead_band else (0.0, 0.0)
    return ci, W, TG, BL, AB


def solve(lab, ci, W, TG, BL, AB, warm, smooth, eff, iters, rh_hours=None, mult=None):
    """Bounded least squares with the planner's dead band (IRLS) and optional receding horizon."""
    k, m = lab.k, lab.m
    mu = np.ones(len(ci)) if mult is None else np.array([mult.get(lab.rooms[i], 1.0) for i in ci])
    Wm = W * mu[None, :]
    # smoothness rows: a[b,u] - a[b-1,u]
    rows = []
    for u in range(k):
        for b in range(1, lab.nblocks):
            r = np.zeros(m); r[b * k + u] = 1; r[(b - 1) * k + u] = -1; rows.append(r)
    D = np.array(rows) * math.sqrt(smooth) if rows else np.zeros((0, m))
    E = np.eye(m) * math.sqrt(eff)

    def fit(active_block_lo, active_block_hi, a_in):
        a = a_in.copy()
        sel = np.arange(active_block_lo * k, min(m, active_block_hi * k))
        if len(sel) == 0:
            return a
        fixed = ~np.isin(np.arange(m), sel)
        s_lo = int(active_block_lo * lab.bm // SAMPLE)
        s_hi = len(lab.times) if active_block_hi >= lab.nblocks else int(active_block_hi * lab.bm // SAMPLE)
        Ssl = slice(s_lo, s_hi)
        a_fix = a * fixed
        base_all = lab.free[Ssl] + np.einsum("sim,m->si", lab.phi[Ssl], a_fix)       # S x n with the fixed part applied
        Dsel, Dfix = D[:, sel], D[:, fixed]
        for _ in range(iters):
            T = base_all + np.einsum("sim,m->si", lab.phi[Ssl][:, :, sel], a[sel])
            Tc = T[:, ci]
            TGs, BLs, ABs, Ws = TG[Ssl], BL[Ssl], AB[Ssl], Wm[Ssl]
            cold = Tc < TGs - BLs
            hot = Tc > TGs + ABs
            tgt = np.where(cold, TGs - BLs, np.where(hot, TGs + ABs, Tc))
            wt = np.where(cold, Ws, np.where(hot, warm * Ws, 0.0))
            A_rows, b_rows = [], []
            for c, i in enumerate(ci):
                sw = np.sqrt(wt[:, c])
                A_rows.append(lab.phi[Ssl][:, i, :][:, sel] * sw[:, None])
                b_rows.append((tgt[:, c] - base_all[:, i]) * sw)
            Aall = np.vstack(A_rows + [Dsel, E[np.ix_(sel, sel)]])
            ball = np.concatenate(b_rows + [-(Dfix @ a[fixed]) if D.shape[0] else np.zeros(0), np.zeros(len(sel))])
            new = lsq_linear(Aall, ball, bounds=(0.0, 1.0), max_iter=80).x
            if np.max(np.abs(new - a[sel])) < 5e-3:
                a[sel] = new
                break
            a[sel] = 0.5 * a[sel] + 0.5 * new                      # damp the regime flipping
        return a

    a = np.full(m, 0.3)
    if rh_hours is None:
        a = fit(0, lab.nblocks, a)
    else:
        nb_h = max(1, int(rh_hours * 60 // lab.bm))
        a = np.zeros(m)
        for b in range(lab.nblocks):
            a = fit(b, b + nb_h, a)
            # the blocks after b+1 are re-planned next time: leave them for now (they keep their last guess)
    T = lab.temps(a)
    return a, T


def discretize(lab, ci, W, TG, BL, AB, warm, a0, ymin, start_pen, sweeps=2):
    """Units cannot deliver less than ymin while running and every start costs: round the continuous efforts to {0, ymin..1} by
    coordinate search on (tracking cost with the planner's dead band + start_pen per start)."""
    k, m = lab.k, lab.m
    a = a0.copy()
    for v in range(m):                                   # start from a rounding of the continuous answer
        y = ymin[v % k]
        a[v] = 0.0 if a[v] < 0.5 * y else max(a[v], y)

    def track(T):
        Tc = T[:, ci]
        cold = np.maximum(0.0, (TG - BL) - Tc)
        hot = np.maximum(0.0, Tc - (TG + AB))
        return float((W * cold * cold).sum() + warm * (W * hot * hot).sum())

    def starts(x):
        n = 0
        for u in range(k):
            prev = 0.0
            for b in range(lab.nblocks):
                cur = x[b * k + u]
                n += (cur > 0 and prev == 0)
                prev = cur
        return n

    T = lab.temps(a)
    J = track(T) + start_pen * starts(a)
    for _ in range(sweeps):
        changed = False
        for v in range(m):
            y = ymin[v % k]
            for cand in {0.0, y, 0.5 * (1 + y), 1.0}:
                if abs(cand - a[v]) < 1e-9:
                    continue
                Tn = T + lab.phi[:, :, v] * (cand - a[v])
                old = a[v]; a[v] = cand
                Jn = track(Tn) + start_pen * starts(a)
                if Jn < J - 1e-9:
                    J, T, changed = Jn, Tn, True
                else:
                    a[v] = old
        if not changed:
            break
    return a, T


def predict(job, design, nominal, cfg, rooms_cfg):
    rooms, units = coupled.rooms_units_from_config(cfg, nominal)
    for r in rooms:
        m = job["mult"].get(r.id, 1.0)
        if m != 1.0:
            r.priority = max(core.MIN_PRIORITY, min(core.MAX_PRIORITY, r.priority * m))
            for e in r.priority_schedule:
                e.priority = max(core.MIN_PRIORITY, min(core.MAX_PRIORITY, e.priority * m))
    byid = {r.id: r for r in rooms}
    settings = coupled.settings_from_config(cfg)
    t0 = datetime.fromisoformat(job["start"])
    w = coupled.Weather(datetime.fromisoformat(job.get("start0", job["start"])), int((job["hours"] + job.get("warm_hours", 0)) / 24) + 2,
                        mean=job["weather_mean"], seed=job["seed"] * 1000 + job["i"])
    controlled = [r.id for r in rooms if r.unit is not None and r.id in nominal.rooms]
    model, outdoor_fn = nominal, w.outdoor
    if design.get("truth"):                     # an oracle: the plant's own model (an upper bound on what any estimator could know)
        d = disturbed.draw(_random.Random(job["seed"] * 1000 + job["i"]), 1.0)
        model = disturbed.perturbed_truth(nominal, d)
        outdoor_fn = (lambda t, _w=w, _b=d.outdoor_bias: _w.outdoor(t) + _b)
    if design.get("pure"):                      # the integration's own pure-Python estimator (balance.py)
        corr = (job.get("corr") or {}) if design.get("obs") else {}
        est, res = balance.best_mode(model, list(job["init"]), [u.id for u in units], t0, job["hours"], job["init"], outdoor_fn, w.sun,
                                     lambda tt, r: core.room_priority(byid[r], tt), lambda tt, r: core.target_temp(byid[r], tt), controlled,
                                     settings, offsets=corr.get("offsets"), effect_scale=corr.get("effect_scale"),
                                     block_min=design.get("block"))
        return {r: {"rms": v["rms"], "bias": v["bias"]} for r, v in res["rooms"].items()}, res["house_error"], res["mode"]
    best = None
    for mode in ("heat", "cool"):
        corr = (job.get("corr") or {}) if design.get("obs") else {}
        lab = Lab(model, list(job["init"]), [u.id for u in units], job["init"], t0, job["hours"], outdoor_fn, w.sun, mode,
                  design["block"], use_mass=design.get("mass", True), offsets=corr.get("offsets"), effect_scale=corr.get("effect_scale"))
        ci, W, TG, BL, AB = make_inputs(lab, byid, controlled, settings, design["dead_band"], design.get("band_scale", 1.0))
        a, T = solve(lab, ci, W, TG, BL, AB, settings.warm_weight, design["smooth"], design["effort"], design.get("iters", 8),
                     rh_hours=design.get("rh"))
        if design.get("leak") and mode == "heat" and np.abs(lab.LK).max() > 0:
            for _ in range(design["leak"]):
                ymin_l = [model.units[u].ymin for u in lab.units]
                mask = np.array([[a[b * lab.k + u] < 0.5 * ymin_l[u] for u in range(lab.k)] for b in range(lab.nblocks)])
                lab = Lab(model, list(job["init"]), [u.id for u in units], job["init"], t0, job["hours"], outdoor_fn, w.sun, mode,
                          design["block"], use_mass=design.get("mass", True), leak_mask=mask)
                a, T = solve(lab, ci, W, TG, BL, AB, settings.warm_weight, design["smooth"], design["effort"], design.get("iters", 8))
        if design.get("disc"):
            ymin = [nominal.units[u].ymin * design.get("ymin_scale", 1.0) for u in lab.units]
            a, T = discretize(lab, ci, W, TG, BL, AB, settings.warm_weight, a, ymin, design["disc"])
        E = T[:, ci] - TG
        J = float((W * E * E).sum())
        if best is None or J < best[0]:
            best = (J, lab, ci, W, TG, E, mode)
    J, lab, ci, W, TG, E, mode = best
    rooms_out = {}
    for c, i in enumerate(ci):
        rooms_out[lab.rooms[i]] = {"rms": float(np.sqrt((E[:, c] ** 2).mean())), "bias": float(E[:, c].mean())}
    house = float(np.sqrt((W * E * E).sum() / W.sum()))
    return rooms_out, house, mode


DESIGNS = {
    "lq":        dict(block=30, smooth=0.15, effort=0.02, dead_band=False),
    "band":      dict(block=30, smooth=0.15, effort=0.02, dead_band=True),
    "band_s1":   dict(block=30, smooth=1.0, effort=0.02, dead_band=True),
    "band_s3":   dict(block=30, smooth=3.0, effort=0.05, dead_band=True),
    "band_rh3":  dict(block=30, smooth=1.0, effort=0.02, dead_band=True, rh=3.0),
    "bs07":      dict(block=30, smooth=0.15, effort=0.02, dead_band=True, band_scale=0.7),
    "bs13":      dict(block=30, smooth=0.15, effort=0.02, dead_band=True, band_scale=1.3),
    "bs16":      dict(block=30, smooth=0.15, effort=0.02, dead_band=True, band_scale=1.6),
    "e01":       dict(block=30, smooth=0.15, effort=0.1, dead_band=True),
    "e03":       dict(block=30, smooth=0.15, effort=0.3, dead_band=True),
    "pure":      dict(block=30, smooth=0.15, effort=0.02, dead_band=True, pure=True),
    "pure_obs":  dict(block=30, smooth=0.15, effort=0.02, dead_band=True, pure=True, obs=True),
    "obs":       dict(block=30, smooth=0.15, effort=0.02, dead_band=True, obs=True),
    "b60":       dict(block=60, smooth=0.15, effort=0.02, dead_band=True),
    "nomass":    dict(block=30, smooth=0.15, effort=0.02, dead_band=True, mass=False),
    "leak2":     dict(block=30, smooth=0.15, effort=0.02, dead_band=True, leak=2),
    "truth":     dict(block=30, smooth=0.15, effort=0.02, dead_band=True, truth=True),
    "disc0":     dict(block=30, smooth=0.15, effort=0.02, dead_band=True, disc=1e-6),
    "disc1":     dict(block=30, smooth=0.15, effort=0.02, dead_band=True, disc=1.0),
    "disc3":     dict(block=30, smooth=0.15, effort=0.02, dead_band=True, disc=3.0),
    "disc10":    dict(block=30, smooth=0.15, effort=0.02, dead_band=True, disc=10.0),
    "disc30":    dict(block=30, smooth=0.15, effort=0.02, dead_band=True, disc=30.0),
}


_CTX = None


def _init(cfg):
    global _CTX
    _CTX = (coupled.the_house(), cfg)


def _work(args):
    run, design = args
    return predict(run, design, _CTX[0], _CTX[1], None)


def score(runs, preds):
    """preds[name] -> list of (rooms_out, house, mode) aligned with runs."""
    out = {}
    for name, ps in preds.items():
        pr, rl, lr = [], [], []
        hp, hr = [], []
        for run, (ro, house, _) in zip(runs, ps):
            hp.append(house); hr.append(run["house"])
            for rid, v in run["real"].items():
                if rid in ro:
                    pr.append(ro[rid]["rms"]); rl.append(v["rms"])
        pr, rl = np.array(pr), np.array(rl)
        hp, hr = np.array(hp), np.array(hr)
        out[name] = {"room_rmse": float(np.sqrt(((pr - rl) ** 2).mean())), "room_bias": float((pr - rl).mean()),
                     "room_corr": float(np.corrcoef(pr, rl)[0, 1]), "house_rmse": float(np.sqrt(((hp - hr) ** 2).mean())),
                     "house_bias": float((hp - hr).mean()), "house_corr": float(np.corrcoef(hp, hr)[0, 1]),
                     "ratio": float(np.mean(rl) / np.mean(pr))}
    return out


def score_pairs(runs, preds):
    """Paired runs: the same plant with scheduled weights (tag base) and with random multipliers (tag mix). How well does the
    design predict the CHANGE in each room's error, and in the house error? preds aligned with runs."""
    idx = {(r["seed"], r["i"], r["tag"]): (r, p) for r, p in zip(runs, preds)}
    dr, dp, hr, hp, sg = [], [], [], [], []
    for (seed, i, tag), (rb, pb) in idx.items():
        if tag != "base" or (seed, i, "mix") not in idx:
            continue
        rm, pm = idx[(seed, i, "mix")]
        for rid, v in rb["real"].items():
            if rid in pb[0] and rid in pm[0] and rid in rm["real"]:
                dr.append(rm["real"][rid]["rms"] - v["rms"]); dp.append(pm[0][rid]["rms"] - pb[0][rid]["rms"])
        hr.append(rm["house"] - rb["house"]); hp.append(pm[1] - pb[1])
    dr, dp, hr, hp = map(np.array, (dr, dp, hr, hp))
    big = np.abs(dr) > 0.25
    return {"n_pairs": len(hr), "delta_room_corr": float(np.corrcoef(dr, dp)[0, 1]), "delta_room_rmse": float(np.sqrt(((dr - dp) ** 2).mean())),
            "delta_room_sd": float(dr.std()), "sign_agree_big": float((np.sign(dr[big]) == np.sign(dp[big])).mean()) if big.any() else float("nan"),
            "delta_house_corr": float(np.corrcoef(hr, hp)[0, 1]), "delta_house_rmse": float(np.sqrt(((hr - hp) ** 2).mean())),
            "delta_house_sd": float(hr.std())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(HERE, "..", "reviews", "estimator", "runs.jsonl"))
    ap.add_argument("--designs", default="all")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=9)
    a = ap.parse_args()
    runs = [json.loads(l) for l in open(a.runs) if l.strip()]
    if a.limit:
        runs = runs[:a.limit]
    cfgp = os.path.expanduser("~/.local/share/room-climate-watch/ha/.storage/room_climate")
    cfg = json.load(open(cfgp)); cfg = cfg.get("data", cfg)
    nominal = coupled.the_house()
    names = list(DESIGNS) if a.designs == "all" else a.designs.split(",")
    preds = {}
    from multiprocessing import Pool
    with Pool(a.workers, initializer=_init, initargs=(cfg,)) as pool:
        for n in names:
            preds[n] = pool.map(_work, [(r, DESIGNS[n]) for r in runs])
    sc = score(runs, preds)
    if any("tag" in r and r["tag"] for r in runs):
        print("\npaired runs (same plant, scheduled weights vs random multipliers): change in error")
        for n in names:
            v = score_pairs(runs, preds[n])
            print(f"  {n:10s} pairs {v['n_pairs']}  room delta corr {v['delta_room_corr']:.2f} rmse {v['delta_room_rmse']:.2f} (real sd {v['delta_room_sd']:.2f}) "
                  f"sign right on big moves {v['sign_agree_big']:.0%} | house delta corr {v['delta_house_corr']:.2f} rmse {v['delta_house_rmse']:.2f} (real sd {v['delta_house_sd']:.2f})")
    print(f"{len(runs)} draws; real house error mean {np.mean([r['house'] for r in runs]):.2f}")
    print(f"{'design':10s} {'room RMSE':>9s} {'bias':>7s} {'corr':>6s} | {'house RMSE':>10s} {'bias':>7s} {'corr':>6s} | real/pred")
    for n, v in sc.items():
        print(f"{n:10s} {v['room_rmse']:9.2f} {v['room_bias']:+7.2f} {v['room_corr']:6.2f} | {v['house_rmse']:10.2f} {v['house_bias']:+7.2f} {v['house_corr']:6.2f} | {v['ratio']:.2f}")


if __name__ == "__main__":
    main()
