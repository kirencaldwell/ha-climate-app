"""How well can the house track its targets, and who pays when one room is favoured? A fast, linear stand-in for the planner.

The thermal model (model.py) is linear in the temperatures and in what each unit delivers. Give each unit a continuous effort
0..1 per half hour (an inverter that modulates, or duty cycling) and the room temperatures over the next hours are
    T = T_free + Phi a
where T_free is what the house does with the units off (weather, sun, neighbours, mass, the planner's learned drift) and Phi how
each unit's effort in each half hour moves each room later. The planner's own comfort cost is a dead band around each target
(narrower for heavier rooms, a warm miss counting `warm_weight` times a cold one), so the best plan minimises
    sum_t sum_rooms  w (cold excess)^2 + warm_weight w (hot excess)^2   (+ a small smoothness and effort cost)
over a in [0, 1]. That is a bounded piecewise-quadratic program: solved here by a few rounds of re-weighted least squares, each a
bounded coordinate descent over a few dozen variables. The answer is the tracking error the model says the best plan can deliver
for those weights; moving one weight shows what the others lose. Checked against the real planner in simulation
(tools/est_collect.py, tools/est_lab.py): it ranks and sizes the changes well (change in a room's error: correlation 0.8, right
sign on 91-97% of the big moves); the absolute level is a physics bound, so it is calibrated against the real house (calibrate()).

Left out: on/off cycling and minimum output (tested: it changes little), the start-up leak pulse, door and register positions.
Pure Python (no numpy in Home Assistant).
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Callable, Optional

try:
    from . import core
except ImportError:  # offline
    import core  # type: ignore

SUB_MIN = 5           # internal Euler step (stable: the fastest mass state is ~2.7 per hour)
SAMPLE_MIN = 15       # errors are scored this often


class Problem:
    """The model's response over a window, built once and reused for every mix of weights."""

    def __init__(self, model, rooms: list, units: list, start: datetime, hours: float, temps0: dict,
                 outdoor: Callable[[datetime], float], sun: Callable[[datetime], dict], mode: str = "heat",
                 offsets: Optional[dict] = None, effect_scale: Optional[dict] = None, use_mass: bool = True,
                 block_min: Optional[int] = None):
        self.rooms = [r for r in rooms if r in model.rooms and temps0.get(r) is not None]
        self.units, self.mode, self.start, self.hours = list(units), mode, start, hours
        self.block_min = block_min or (30 if hours <= 10 else 60)    # a unit's effort is constant for this long
        n, k = len(self.rooms), len(self.units)
        self.n, self.k = n, k
        ix = {r: i for i, r in enumerate(self.rooms)}
        rm = [model.rooms[r] for r in self.rooms]
        self.loss = [r.loss for r in rm]
        self.mk = [r.mass_k if use_mass else 0.0 for r in rm]
        self.mtau = [max(r.mass_tau_h, 0.05) if (use_mass and r.mass_k) else 1.0 for r in rm]
        self.coup = [[(ix[j], c) for j, c in r.coupling.items() if j in ix and c] for r in rm]
        es = effect_scale or {}
        self.gain = [[(r.heat.get(u, 0.0) if mode == "heat" else -r.cool.get(u, 0.0)) * (es.get(self.rooms[i], {}) or {}).get(u, 1.0)
                      for u in self.units] for i, r in enumerate(rm)]
        self.bias = [r.bias + (offsets or {}).get(self.rooms[i], 0.0) for i, r in enumerate(rm)]
        self.dt = SUB_MIN / 60.0
        nsub = int(round(hours * 60 / SUB_MIN))
        self.nsub = nsub
        per_block = self.block_min // SUB_MIN
        per_sample = SAMPLE_MIN // SUB_MIN
        self.nblocks = max(1, math.ceil(nsub / per_block))
        self.sample_at = list(range(per_sample, nsub + 1, per_sample))
        self.times = [start + timedelta(minutes=SUB_MIN * s) for s in self.sample_at]
        self.drive = []
        for s in range(nsub):
            t = start + timedelta(minutes=SUB_MIN * s)
            o, sv = outdoor(t), sun(t) or {}
            row = []
            for i, r in enumerate(rm):
                d = self.bias[i] + r.solar * sv.get("h", 0.0) + sum(c * sv.get(w, 0.0) for w, c in r.sun_dir.items())
                if o is not None:
                    d += self.loss[i] * o
                row.append(d)
            self.drive.append(row)
        self.T0 = [temps0[r] for r in self.rooms]
        self.free = self._run(self.T0, list(self.T0), use_drive=True, effort=None)
        zero = [0.0] * n
        self.phi = []          # phi[v][sample] -> per-room response; v = b*k + u
        for b in range(self.nblocks):
            for u in range(k):
                self.phi.append(self._run(zero, list(zero), use_drive=False, effort=(b, u)))

    def _run(self, T0, M0, use_drive, effort):
        n, dt = self.n, self.dt
        T, M = list(T0), list(M0)
        out, per_block = [], self.block_min // SUB_MIN
        want = set(self.sample_at)
        loss, mk, mtau, coup, gain, drive = self.loss, self.mk, self.mtau, self.coup, self.gain, self.drive
        for s in range(self.nsub):
            eu = effort[1] if (effort is not None and s // per_block == effort[0]) else None
            dT = [0.0] * n
            for i in range(n):
                d = drive[s][i] if use_drive else 0.0
                ti = T[i]
                d -= loss[i] * ti
                for j, c in coup[i]:
                    d += c * (T[j] - ti)
                if mk[i]:
                    d += mk[i] * (M[i] - ti)
                if eu is not None:
                    d += gain[i][eu]
                dT[i] = d
            for i in range(n):
                if mk[i]:
                    M[i] += dt * (T[i] - M[i]) / mtau[i]
                T[i] += dt * dT[i]
            if (s + 1) in want:
                out.append(list(T))
        return out

    def temps(self, a, si, i):
        nb = min(self.nblocks, int(((si + 1) * SAMPLE_MIN) // self.block_min) + 1)
        return self.free[si][i] + sum(self.phi[v][si][i] * a[v] for v in range(nb * self.k))


class Estimator:
    """A problem with the targets and scheduled weights of its window, ready to be solved for any mix of room importance."""

    def __init__(self, p: Problem, weights: Callable[[datetime, str], float], targets: Callable[[datetime, str], float],
                 controlled: list, settings: Optional[core.Settings] = None, smooth: float = 0.15, effort_cost: float = 0.02):
        self.p, self.st = p, settings or core.Settings()
        self.smooth, self.effort_cost = smooth, effort_cost
        self.ci = [p.rooms.index(r) for r in controlled if r in p.rooms]
        S = len(p.times)
        self.W = {i: [weights(t, p.rooms[i]) for t in p.times] for i in self.ci}      # raw weights (the room's schedule)
        self.TG = {i: [targets(t, p.rooms[i]) for t in p.times] for i in self.ci}
        self.m = p.nblocks * p.k
        self.last = None

    def _rows(self, mult):
        """Per (room, sample): (error weight, target - band below, target + band above) for this mix of importance."""
        st, rows = self.st, {}
        for i in self.ci:
            mu = (mult or {}).get(self.p.rooms[i], 1.0)
            r = []
            for si in range(len(self.p.times)):
                w = self.W[i][si] * mu
                bl, ab = core.room_band(w, st)
                r.append((core.error_weight(w, st.allowable_ref_f), self.TG[i][si] - bl, self.TG[i][si] + ab))
            rows[i] = r
        return rows

    def solve(self, mult: Optional[dict] = None, rounds: int = 8, sweeps: int = 60, warm: Optional[list] = None) -> dict:
        p, m, k = self.p, self.m, self.p.k
        rows = self._rows(mult)
        warm_w = self.st.warm_weight
        a = list(warm) if warm else [0.0] * m
        for rnd in range(rounds):
            H = [[0.0] * m for _ in range(m)]
            g = [0.0] * m
            changed = 0
            for i in self.ci:
                for si in range(len(p.times)):
                    w, lo, hi = rows[i][si]
                    T = p.temps(a, si, i)
                    if T < lo:
                        tgt, wt = lo, w
                    elif T > hi:
                        tgt, wt = hi, warm_w * w
                    else:
                        continue
                    nb = min(p.nblocks, int(((si + 1) * SAMPLE_MIN) // p.block_min) + 1)
                    nv = nb * k
                    col = [p.phi[v][si][i] for v in range(nv)]
                    res = tgt - p.free[si][i]
                    for v in range(nv):
                        cv = col[v]
                        if cv == 0.0:
                            continue
                        wc = wt * cv
                        g[v] += wc * res
                        Hv = H[v]
                        for v2 in range(v, nv):
                            Hv[v2] += wc * col[v2]
            for v in range(m):                         # mirror the upper triangle
                for v2 in range(v):
                    H[v][v2] = H[v2][v]
            for u in range(k):
                for b in range(p.nblocks):
                    v = b * k + u
                    H[v][v] += self.effort_cost
                    if b + 1 < p.nblocks:
                        v2 = v + k
                        H[v][v] += self.smooth; H[v2][v2] += self.smooth
                        H[v][v2] -= self.smooth; H[v2][v] -= self.smooth
            for v in range(m):
                H[v][v] += 1e-6
            new = list(a)
            for _ in range(sweeps):
                moved = 0.0
                for v in range(m):
                    Hv = H[v]
                    r = g[v] - sum(Hv[j] * new[j] for j in range(m) if j != v)
                    nv_ = min(1.0, max(0.0, r / Hv[v]))
                    moved = max(moved, abs(nv_ - new[v]))
                    new[v] = nv_
                if moved < 1e-4:
                    break
            move = max(abs(x - y) for x, y in zip(new, a))
            best, best_j = a, self.objective(a, rows)        # step towards the new answer only as far as it really lowers the cost
            for alpha in (1.0, 0.5, 0.25, 0.1):
                cand = [x + alpha * (y - x) for x, y in zip(a, new)]
                jc = self.objective(cand, rows)
                if jc < best_j - 1e-9:
                    best, best_j = cand, jc
                    break
            a = best
            if move < 5e-3:
                break
        self.last = a
        return self._score(a, mult)

    def objective(self, a, rows) -> float:
        """The cost being minimised (the planner's dead-band comfort cost, plus the small smoothness and effort terms)."""
        p, k, warm_w = self.p, self.p.k, self.st.warm_weight
        j = 0.0
        for i in self.ci:
            for si in range(len(p.times)):
                w, lo, hi = rows[i][si]
                T = p.temps(a, si, i)
                if T < lo:
                    j += 0.5 * w * (lo - T) ** 2         # the same scale as the quadratic program (it minimises 1/2 a'Ha - g'a)
                elif T > hi:
                    j += 0.5 * warm_w * w * (T - hi) ** 2
        for u in range(k):
            for b in range(p.nblocks):
                v = b * k + u
                j += 0.5 * self.effort_cost * a[v] ** 2
                if b + 1 < p.nblocks:
                    j += 0.5 * self.smooth * (a[v + k] - a[v]) ** 2
        return j

    def _score(self, a, mult) -> dict:
        p, st = self.p, self.st
        series = {p.rooms[i]: [] for i in self.ci}
        for i in self.ci:
            for si in range(len(p.times)):
                w = self.W[i][si] * (mult or {}).get(p.rooms[i], 1.0)
                series[p.rooms[i]].append((si, p.temps(a, si, i) - self.TG[i][si], self.W[i][si], w))
        rooms = {}
        num = den = 0.0
        for rid, es in series.items():
            vals = [e for _, e, _, _ in es]
            ws = [w0 for _, _, w0, _ in es]            # the scheduled weight (the yardstick), not the slider-scaled one
            wbar = sum(ws) / len(ws)
            rooms[rid] = {"rms": round(math.sqrt(sum(e * e for e in vals) / len(vals)), 2), "bias": round(sum(vals) / len(vals), 2),
                          "worst": round(max(vals, key=abs), 2), "weight": round(wbar, 2),
                          "allowed": round(1 / math.sqrt(max(wbar, 1e-9)), 2)}
            num += sum(w0 * e * e for _, e, w0, _ in es)
            den += sum(ws)
        effort = {u: round(sum(a[b * p.k + ui] for b in range(p.nblocks)) / p.nblocks, 2) for ui, u in enumerate(p.units)}
        return {"rooms": rooms, "house_error": round(math.sqrt(num / den), 2) if den else None, "effort": effort, "mode": p.mode,
                "series": {rid: [(si, e, w0) for si, e, w0, _ in es] for rid, es in series.items()}}


def best_mode(model, rooms, units, start, hours, temps0, outdoor, sun, weights, targets, controlled, settings=None, **kw):
    """Heat or cool, whichever lets the house track better. Returns (estimator, scheduled-weights result)."""
    out = None
    for mode in ("heat", "cool"):
        e = Estimator(Problem(model, rooms, units, start, hours, temps0, outdoor, sun, mode=mode, **kw), weights, targets, controlled, settings)
        r = e.solve()
        # cool must beat heat clearly: when neither mode does much (units off either way) the choice is arbitrary
        if out is None or (r["house_error"] is not None and r["house_error"] < 0.97 * out[1]["house_error"]):
            out = (e, r)
    return out


def blocks_of(res: dict, p: Problem, cuts: list) -> list:
    """Per-block summary of a solution. `cuts`: hours from the window start where a new block begins (e.g. a schedule change)."""
    edges = [0.0] + sorted(c for c in cuts if 0 < c < p.hours) + [p.hours]
    out = []
    for lo, hi in zip(edges, edges[1:]):
        rooms, num, den = {}, 0.0, 0.0
        for rid, es in res["series"].items():
            sel = [(e, w) for si, e, w in es if lo < (p.sample_at[si] * SUB_MIN) / 60.0 <= hi]
            if not sel:
                continue
            vals = [e for e, _ in sel]
            wbar = sum(w for _, w in sel) / len(sel)
            rooms[rid] = {"rms": round(math.sqrt(sum(e * e for e in vals) / len(vals)), 2), "bias": round(sum(vals) / len(vals), 2),
                          "weight": round(wbar, 2), "allowed": round(1 / math.sqrt(max(wbar, 1e-9)), 2)}
            num += sum(w * e * e for e, w in sel)
            den += sum(w for _, w in sel)
        if rooms:
            out.append({"from_h": round(lo, 2), "to_h": round(hi, 2), "rooms": rooms,
                        "house_error": round(math.sqrt(num / den), 2) if den else None})
    return out


def calibrate(pairs: list) -> dict:
    """Fit how much worse the real house is than the physics bound: per room, real^2 ~ a * predicted^2 + f (a, f >= 0), and a
    house-wide scale on the house error. `pairs`: [(room, predicted rms, real rms)] and the house list [(pred, real)] as
    {"rooms": [...], "house": [...]}. Rooms with fewer than 8 windows borrow the pooled fit."""
    def fit(pts):
        if len(pts) < 8:
            return None
        sxx = sum(p ** 4 for p, _ in pts); sx = sum(p ** 2 for p, _ in pts); n = len(pts)
        sxy = sum(p * p * q * q for p, q in pts); sy = sum(q * q for _, q in pts)
        den = n * sxx - sx * sx
        a = (n * sxy - sx * sy) / den if abs(den) > 1e-9 else 1.0
        a = max(0.0, a)
        f = max(0.0, (sy - a * sx) / n)
        return {"a": round(a, 3), "f": round(f, 3), "n": n}
    by = {}
    for rid, p, q in pairs["rooms"]:
        by.setdefault(rid, []).append((p, q))
    pooled = fit([x for v in by.values() for x in v]) or {"a": 1.0, "f": 0.0, "n": 0}
    rooms = {rid: (fit(v) or pooled) for rid, v in by.items()}
    h = pairs.get("house") or []
    k = (sum(p * q for p, q in h) / sum(p * p for p, _ in h)) if h and sum(p * p for p, _ in h) > 0 else 1.0
    return {"rooms": rooms, "pooled": pooled, "house_scale": round(k, 3), "windows": len(h)}


def calibrated(res: dict, cal: Optional[dict]) -> dict:
    """The solution's per-room and house errors with the real-house calibration applied (the physics bound stays under 'bound')."""
    if not cal:
        out = dict(res)
        out["rooms"] = {rid: dict(v, bound=v["rms"]) for rid, v in res["rooms"].items()}
        return out
    out = dict(res)
    rooms = {}
    for rid, v in res["rooms"].items():
        c = cal["rooms"].get(rid) or cal.get("pooled") or {"a": 1.0, "f": 0.0}
        rooms[rid] = dict(v, bound=v["rms"], rms=round(math.sqrt(c["a"] * v["rms"] ** 2 + c["f"]), 2))
    out["rooms"] = rooms
    if res.get("house_error") is not None:
        out["bound_house"] = res["house_error"]
        out["house_error"] = round(res["house_error"] * cal.get("house_scale", 1.0), 2)
    return out
