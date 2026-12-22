"""What the house might really be, kept up to date from the readings: one particle filter per room.

The fitted model is one guess. The fit also says how unsure it is (fit.path_cov, widened by a factor measured on held-out
days: tools/uncertainty_lab.py), and some of what moves a room changes with time and isn't measured (how far a door
is open, people). Each room keeps N particles; a particle is

  - one plausible set of that room's parameters (drawn as model.sample draws them), with its own mass state, and
  - a Kalman filter on a disturbance d (extra F/h) that wanders as an Ornstein-Uhlenbeck process around a mean for the
    time of day (later: for the door's state): d' = mu + a (d - mu) + w, a = exp(-h / tau). Linear and Gaussian given
    the parameters, so the filter is exact for it (a Rao-Blackwellised particle filter).

Every step (5 min), each particle predicts the room from the readings with the units as they really ran; the miss
updates its Kalman filter and its weight (the miss's likelihood). Particles that keep missing lose weight; when the
weights get uneven (effective count < N/2) the particles are redrawn by weight and their parameters jittered a little
toward the weighted mean (Liu-West), so the filter can follow a house that changes rather than settle on one answer.

Rooms are filtered separately: they are coupled through their neighbours' readings and the units' outputs, which are
measured, so given those each room's filter needs only its own parameters (about 20 numbers, where one filter over
the whole house would need about 160).

`scenarios(k)` draws k whole houses, one particle per room by weight, with each room's disturbance drawn from its
particle's filter: what the planner scores a plan against (the expected cost over them).

Pure Python, no Home Assistant imports.
"""
from __future__ import annotations

import copy
import math
import random
from datetime import datetime

try:
    from . import model as hm
except ImportError:  # offline
    import model as hm  # type: ignore

STEP_H = 5 / 60


def regime(t: datetime) -> str:
    return "night" if (t.hour >= 22 or t.hour < 7) else "day"


class Dist:
    """A room's disturbance process: time constant tau (h), stationary spread sigma (F/h), per-step reading miss r (F),
    mean by regime (F/h)."""

    def __init__(self, tau=0.5, sigma=1.0, r=0.1, mu=None):
        self.tau, self.sigma, self.r = tau, sigma, r
        self.mu = dict(mu or {"day": 0.0, "night": 0.0})

    def to_dict(self):
        return {"tau": self.tau, "sigma": self.sigma, "r": self.r, "mu": self.mu}

    @classmethod
    def from_dict(cls, d):
        return cls(d.get("tau", 0.5), d.get("sigma", 1.0), d.get("r", 0.1), d.get("mu"))


class RoomFilter:
    def __init__(self, m: hm.HouseModel, rid: str, n: int = 24, inflate: float = 1.0, dist: Dist = None,
                 rng: random.Random = None, shrink: float = 0.98, temper: float = 1.0):
        self.rid, self.n = rid, n
        # How much one step's miss counts toward a particle's weight (0..1). Successive 5-minute misses are strongly
        # correlated (the same door, the same people), so counting each as independent evidence makes the filter sure
        # of one answer within hours; the right share is measured like the fit's widening (tools/uncertainty_lab.py).
        self.temper = temper
        self.rng = rng or random.Random(0)
        self.dist = dist or Dist()
        self.shrink = shrink  # Liu-West: jittered parameters keep this share of their own value's offset from the mean
        self.parts = []
        for i in range(n):
            s = m if i == 0 else hm.sample(m, self.rng, inflate, rooms={rid})  # particle 0: the fit itself
            r = copy.deepcopy(s.rooms[rid])
            self.parts.append({"room": r, "mass": None, "d": self.dist.mu["day"], "P": self.dist.sigma ** 2,
                               "lw": -math.log(n)})
        self.units = m.units
        self.nominal = m.rooms[rid]
        self.steps = 0
        self.resamples = 0

    # ---- one step ----
    def update(self, t: datetime, temps: dict, new_temp, outdoor, sun, outputs: dict, leaks: dict, pulse: dict = None,
               dt_h: float = STEP_H):
        """Advance every particle by dt_h from the readings `temps` (all rooms, at the step's start) to this room's
        reading `new_temp` at its end (None: no reading; the particles still advance, unweighted). `outputs`, `leaks`:
        the units' effective outputs and leak drives over the step (what model.step computes for the units as they
        really ran), `pulse`: the start-up pulse shape (model.step's)."""
        t0 = temps.get(self.rid)
        if t0 is None:
            return
        d = self.dist
        a = math.exp(-dt_h / d.tau)
        mu = d.mu.get(regime(t), 0.0)
        R = 2 * (d.r / dt_h) ** 2
        for p in self.parts:
            mini = hm.HouseModel(rooms={self.rid: p["room"]}, units=self.units)
            if p["mass"] is None:
                p["mass"] = t0
            rate = hm.derivative(mini, temps, outdoor, sun, outputs, leaks, masses={self.rid: p["mass"]},
                                 pulse=pulse).get(self.rid, 0.0)
            # disturbance: predict
            p["d"] = mu + a * (p["d"] - mu)
            p["P"] = a * a * p["P"] + d.sigma ** 2 * (1 - a * a)
            if new_temp is not None:
                y = (new_temp - t0) / dt_h - rate  # the miss rate the disturbance should explain
                S = p["P"] + R
                e = y - p["d"]
                p["lw"] += -0.5 * self.temper * (math.log(2 * math.pi * S) + e * e / S)
                K = p["P"] / S
                p["d"] += K * e
                p["P"] *= (1 - K)
            r = p["room"]
            if r.mass_k and r.mass_tau_h > 0:
                p["mass"] = hm.mass_step(r, p["mass"], t0, dt_h)
        self._normalise()
        self.steps += 1
        if self.ess() < self.n / 2:
            self._resample()

    def _normalise(self):
        mx = max(p["lw"] for p in self.parts)
        tot = sum(math.exp(p["lw"] - mx) for p in self.parts)
        for p in self.parts:
            p["lw"] = p["lw"] - mx - math.log(tot)

    def weights(self):
        return [math.exp(p["lw"]) for p in self.parts]

    def ess(self) -> float:
        w = self.weights()
        return 1.0 / sum(x * x for x in w)

    def _resample(self):
        """Systematic resampling by weight, then Liu-West jitter of each room parameter (log space for those >= 0)."""
        w = self.weights()
        n = self.n
        u0 = self.rng.random() / n
        cum, i, picks = w[0], 0, []
        for k in range(n):
            u = u0 + k / n
            while u > cum and i < n - 1:
                i += 1
                cum += w[i]
            picks.append(i)
        old = self.parts
        new = [copy.deepcopy(old[i]) for i in picks]
        # jitter: each parameter pulled toward the weighted mean and given back the spread that pull removed
        names = _param_names(self.nominal)
        h2 = 1 - self.shrink ** 2
        for nm in names:
            vals = [_get(p["room"], nm) for p in old]
            pos = nm != "bias"
            xs = [math.log(v) if pos else v for v in vals if (v > 1e-9 or not pos)]
            if len(xs) < 2:
                continue
            ws = [wi for v, wi in zip(vals, w) if (v > 1e-9 or not pos)]
            tw = sum(ws) or 1.0
            mean = sum(x * wi for x, wi in zip(xs, ws)) / tw
            var = sum(wi * (x - mean) ** 2 for x, wi in zip(xs, ws)) / tw
            for p in new:
                v = _get(p["room"], nm)
                if pos and v <= 1e-9:
                    continue
                x = math.log(v) if pos else v
                x = self.shrink * x + (1 - self.shrink) * mean + math.sqrt(h2 * var) * self.rng.gauss(0, 1)
                _set(p["room"], nm, math.exp(x) if pos else x)
        for p in new:
            p["lw"] = -math.log(n)
        self.parts = new
        self.resamples += 1

    # ---- what the planner reads ----
    def draw(self):
        """One particle by weight: (room model, disturbance drawn from its filter, mass)."""
        w = self.weights()
        x, c = self.rng.random(), 0.0
        for p, wi in zip(self.parts, w):
            c += wi
            if x <= c:
                break
        return p["room"], p["d"] + math.sqrt(max(p["P"], 0.0)) * self.rng.gauss(0, 1), p["mass"]

    def summary(self) -> dict:
        """Weighted mean and spread of the disturbance and of the room's own unit effect (for the debug views)."""
        w = self.weights()
        dm = sum(wi * p["d"] for wi, p in zip(w, self.parts))
        dv = sum(wi * (p["P"] + (p["d"] - dm) ** 2) for wi, p in zip(w, self.parts))
        out = {"d": round(dm, 3), "d_sd": round(math.sqrt(max(dv, 0)), 3), "ess": round(self.ess(), 1),
               "resamples": self.resamples}
        heats = {}
        for u in self.nominal.heat:
            vals = [p["room"].heat.get(u, 0.0) for p in self.parts]
            mu_ = sum(wi * v for wi, v in zip(w, vals))
            heats[u] = (round(mu_, 2), round(math.sqrt(max(sum(wi * (v - mu_) ** 2 for wi, v in zip(w, vals)), 0)), 2))
        out["heat"] = heats
        return out


def _param_names(r: hm.RoomModel) -> list:
    names = ["loss", "solar", "bias", "mass", "pulse"]
    names += [f"c:{j}" for j in r.coupling] + [f"sun:{k}" for k in r.sun_dir]
    names += [f"h:{u}" for u in r.heat] + [f"k:{u}" for u in r.cool] + [f"l:{u}" for u in r.leak]
    return names


def _get(r: hm.RoomModel, name: str) -> float:
    if name in ("loss", "solar", "bias"):
        return getattr(r, name)
    if name == "mass":
        return r.mass_k
    if name == "pulse":
        return r.leak_pulse
    kind, key = name.split(":", 1)
    return {"c": r.coupling, "sun": r.sun_dir, "h": r.heat, "k": r.cool, "l": r.leak}[kind].get(key, 0.0)


def _set(r: hm.RoomModel, name: str, v: float):
    hm._set_param(r, name, v)


class HouseFilter:
    """One RoomFilter per room with an uncertainty; drives them from the minute readings."""

    def __init__(self, m: hm.HouseModel, n: int = 24, inflate=1.0, dists: dict = None, seed: int = 0,
                 temper: float = 1.0):
        self.m = m
        rng = random.Random(seed)
        unc = (m.meta or {}).get("uncertainty") or {}
        self.rooms = {rid: RoomFilter(m, rid, n, inflate.get(rid, 1.0) if isinstance(inflate, dict) else inflate,
                                      (dists or {}).get(rid), random.Random(rng.random()), temper=temper)
                      for rid in m.rooms if rid in unc}
        self.lagged, self.comp = {}, {"h": 0.0}

    def update(self, t: datetime, temps: dict, new_temps: dict, outdoor, sun, modes: dict, setpoints: dict,
               running: dict, fans: dict = None, dt_h: float = STEP_H):
        """One step from `temps` (readings at t) to `new_temps` (readings dt_h later), the units as they really were
        (`running` known: model.unit_output's hold)."""
        outputs, run2 = {}, {}
        for uid, u in self.m.units.items():
            y, run2[uid] = hm.unit_output(u, modes.get(uid, "off"), setpoints.get(uid), hm.unit_reading(self.m, uid, temps),
                                          running.get(uid, False), hold=True)
            y *= hm.fan_factor(u, (fans or {}).get(uid))
            z = hm.lag(u, self.lagged.get(uid, y), y, dt_h)
            outputs[uid] = (self.lagged.get(uid, y) + z) / 2
            self.lagged[uid] = z
        leaks = hm.leak_inputs(modes, run2, outputs, self.m.units)
        on = any(abs(y) > 1e-9 for y in outputs.values())
        pulse = None
        if on:
            h_mid = self.comp.get("h", 0.0) + dt_h / 2
            pulse = {rid: math.exp(-h_mid / r.leak_pulse_tau_h) for rid, r in self.m.rooms.items()
                     if r.leak_pulse and r.leak_pulse_tau_h > 0}
        self.comp["h"] = self.comp.get("h", 0.0) + dt_h if on else 0.0
        for rid, f in self.rooms.items():
            # particles carry their own pulse sizes; the shape is shared
            f.update(t, temps, new_temps.get(rid), outdoor, sun, outputs, leaks, pulse, dt_h)

    def scenarios(self, k: int, rng: random.Random = None):
        """k plausible houses for the planner: [(HouseModel, offsets {room: F/h}, masses {room: F})]."""
        rng = rng or random.Random(0)
        out = []
        for _ in range(k):
            s = copy.copy(self.m)
            s.rooms = dict(self.m.rooms)
            offs, masses = {}, {}
            for rid, f in self.rooms.items():
                r, d, mass = f.draw()
                s.rooms[rid] = r
                offs[rid] = d
                if mass is not None:
                    masses[rid] = mass
            out.append((s, offs, masses))
        return out

    def summary(self) -> dict:
        return {rid: f.summary() for rid, f in self.rooms.items()}


class ScenarioSource:
    """What the planner scores plans against (live and in simulation): k houses drawn once from the fit's widened
    uncertainty (fixed between fits, so plans don't jitter from redrawing), each with every room's disturbance drawn
    from a Kalman filter on the fitted model's misses (a HouseFilter of one particle: the fit itself). Fed every minute
    with the readings and the units as they really are; it filters every `every_min`."""

    def __init__(self, m: hm.HouseModel, k: int = 12, inflate=1000.0, dists: dict = None, seed: int = 0,
                 every_min: int = 5):
        rng = random.Random(seed)
        self.m, self.k = m, k
        self.houses = [hm.sample(m, rng, inflate) for _ in range(k)]
        self.filt = HouseFilter(m, n=1, dists=dists, seed=seed)
        self.rng = random.Random(seed + 1)
        self.every = every_min
        self.prev = None  # (time, temps, modes, setpoints, running, fans, outdoor, sun)

    def observe(self, now: datetime, temps: dict, modes: dict, setpoints: dict, running: dict, fans: dict, outdoor, sun):
        if self.prev is None:
            self.prev = (now, dict(temps), dict(modes), dict(setpoints), dict(running), dict(fans or {}), outdoor, sun)
            return
        t0 = self.prev[0]
        dt_h = (now - t0).total_seconds() / 3600
        if dt_h * 60 < self.every - 1e-6:
            return
        if dt_h <= 0.5:   # a longer gap (a restart): start afresh rather than explain it as a disturbance
            _, tp, md, sp, rn, fn, out, sn = self.prev
            self.filt.update(t0, tp, temps, out, sn, md, sp, rn, fn, dt_h)
        self.prev = (now, dict(temps), dict(modes), dict(setpoints), dict(running), dict(fans or {}), outdoor, sun)

    def scenarios(self):
        out = []
        for h in self.houses:
            offs, masses = {}, {}
            for rid, f in self.filt.rooms.items():
                p = f.parts[0]
                offs[rid] = p["d"] + math.sqrt(max(p["P"], 0.0)) * self.rng.gauss(0, 1)
                if p["mass"] is not None:
                    masses[rid] = p["mass"]
            out.append((h, offs, masses))
        return out

    def summary(self) -> dict:
        return {rid: {"d": round(f.parts[0]["d"], 2), "d_sd": round(math.sqrt(max(f.parts[0]["P"], 0)), 2)}
                for rid, f in self.filt.rooms.items()}


# ---- fitting the disturbance processes (nightly, with the model) ----
DIST_TAUS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
DIST_SIGMAS = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
DIST_RS = (0.05, 0.1, 0.2, 0.4)


def _kf_ll(y, gaps, tau, sig, r, mus, dt_h=STEP_H):
    """Log likelihood of the miss rates y (None: no reading) under the disturbance process, and the filtered d."""
    a1 = math.exp(-dt_h / tau)
    R = 2 * (r / dt_h) ** 2
    d, P, ll, D = mus[0], sig * sig, 0.0, []
    for yk, g, mu in zip(y, gaps, mus):
        ag = a1 ** g
        d = mu + ag * (d - mu)
        P = ag * ag * P + sig * sig * (1 - ag * ag)
        if yk is not None:
            S = P + R
            e = yk - d
            ll += -0.5 * (math.log(2 * math.pi * S) + e * e / S)
            K = P / S
            d += K * e
            P *= 1 - K
        D.append(d)
    return ll, D


def fit_dists(m: hm.HouseModel, rows: list, days: float = 7.0, step_min: int = 5) -> dict:
    """Each room's disturbance process from the last `days` of the minute log: every `step_min` the fitted model steps
    from the readings with the units as they really ran; the misses' time constant, spread and noise by maximum
    likelihood (a small grid), the day / night means from the filtered disturbance. -> room id -> Dist.to_dict()."""
    if not rows:
        return {}
    t_end = datetime.fromisoformat(rows[-1]["t"])
    pick = [r for r in rows if (t_end - datetime.fromisoformat(r["t"])).total_seconds() <= days * 86400]
    by_t = {}
    for r in pick:
        by_t[datetime.fromisoformat(r["t"]).replace(second=0, microsecond=0)] = r
    times = sorted(by_t)
    if len(times) < 120:
        return {}
    rooms = list(m.rooms)
    ys = {rid: [] for rid in rooms}
    gaps, regs = [], []
    masses, lag, comp = {}, {}, {"h": 0.0}
    prev_k = None
    t = times[0]
    k = 0
    while k < len(times):
        t = times[k]
        row = by_t[t]
        nxt = by_t.get(t + timedelta_min(step_min))
        units = row.get("units") or {}
        temps = {rid: (row.get("rooms", {}).get(rid) or {}).get("temp") for rid in rooms}
        have = [v for v in temps.values() if v is not None]
        out = row.get("outdoor")
        if nxt is None or out is None or not have or not units:
            k += 1
            masses, lag, comp = {}, {}, {"h": 0.0}
            continue
        modes = {u: (units.get(u) or {}).get("state") or "off" for u in m.units}
        sps = {u: (units.get(u) or {}).get("sp") for u in m.units}
        run = {u: (units.get(u) or {}).get("action") in ("heating", "cooling") for u in m.units}
        fans = {u: (units.get(u) or {}).get("fan") for u in m.units}
        sn = row.get("sun") or {}
        sun = (hm.sun_from_irradiance(sn.get("elev"), sn.get("az"), sn.get("ghi"), sn.get("dni"), sn.get("dhi"))
               if sn.get("ghi") is not None else hm.as_sun(0.0))
        filled = {rid: (v if v is not None else sum(have) / len(have)) for rid, v in temps.items()}  # a dead sensor
        new, _, _ = hm.step(m, filled, float(out), sun, modes, sps, run, step_min / 60, lag, hold=True, fans=fans,
                            masses=masses, comp=comp)
        for rid in rooms:
            b = (nxt.get("rooms", {}).get(rid) or {}).get("temp")
            ys[rid].append(None if (b is None or temps[rid] is None) else (b - new[rid]) / (step_min / 60))
        gaps.append(1 if prev_k is None else max(1, round((t - prev_k).total_seconds() / 60 / step_min)))
        regs.append(regime(t))
        prev_k = t
        k_next = k
        while k_next < len(times) and times[k_next] < t + timedelta_min(step_min):
            k_next += 1
        k = k_next
    out_d = {}
    for rid in rooms:
        y = ys[rid]
        if sum(v is not None for v in y) < 100:
            continue
        mu = {"day": 0.0, "night": 0.0}
        best = None
        for _ in range(2):
            mus = [mu[g] for g in regs]
            best = max((_kf_ll(y, gaps, tau, s, r, mus, step_min / 60)[0], tau, s, r)
                       for tau in DIST_TAUS for s in DIST_SIGMAS for r in DIST_RS)
            _, D = _kf_ll(y, gaps, best[1], best[2], best[3], mus, step_min / 60)
            for g in ("day", "night"):
                vals = [d for d, gg in zip(D, regs) if gg == g]
                mu[g] = sum(vals) / len(vals) if vals else 0.0
        out_d[rid] = Dist(best[1], best[2], best[3], {g: round(v, 3) for g, v in mu.items()}).to_dict()
    return out_d


def timedelta_min(n):
    from datetime import timedelta
    return timedelta(minutes=n)
