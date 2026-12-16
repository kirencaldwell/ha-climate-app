"""Shadow observer for the learned house model: slow, cause-structured corrections, scored live, never used in plans.

The learned model's biases are slow (12-12..12-15 offline: the Primary predicted 0.6-0.8 F too warm at 2 h, Bedroom 3 too
cold whenever another unit ran). This learns, per room, a correction on what the model itself says each unit contributes:

    residual over 15 min (reading - prediction) = sum_u a_u * c_u + d

c_u = the model's predicted change from unit u over that step (the commands really sent, minus the same with unit u fully off:
its running and its leak while idle); a_u = gain correction - 1; d = an unexplained drift per 15 min. Recursive ridge with
exponential forgetting (time constant TAU_MIN), pulled to "no correction" (RIDGE) and clipped to bounds: with no data it says
nothing, and it can't run away.

Why only shadow (the owner's call, 12-15): offline it helped on 12-12..12-15 (2 h error 0.77 -> 0.73 F) but hurt on
11-15..11-18 (1.00 -> 1.10: it latched on to a Bedroom 3 drift). So it scores itself live: every 30 min a 2 h forecast with and
without the correction, compared with what the rooms did. `verdict` says whether it would help; it changes no plan.
Pure Python.
"""
from __future__ import annotations

import math
from collections import deque
from datetime import datetime, timedelta

TAU_MIN = 2880.0          # forgetting: 48 h (24 h and 48 h did best offline; fast ones made things worse)
RIDGE = 0.5               # pull to "no correction" (in 15-min-contribution units, F^2; the offline test's value)
A_LO, A_HI = -0.5, 1.0    # gain correction bounds: a unit's effect x0.5 .. x2
D_LIM = 0.1               # drift bound, F per 15 min (0.4 F/h)
MIN_OBS = 96              # one day of 15-min observations before it corrects anything
FORECAST_EVERY = timedelta(minutes=30)
SCORE_KEEP = timedelta(days=3)
MIN_SCORES = 48           # forecast-room pairs before a verdict


def _solve(A, b):
    """Gaussian elimination with partial pivoting (A is small and ridge-regularised, so well conditioned)."""
    n = len(b)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        if abs(M[c][c]) < 1e-12:
            return [0.0] * n
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            for q in range(c, n + 1):
                M[r][q] -= f * M[c][q]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (M[r][n] - sum(M[r][q] * x[q] for q in range(r + 1, n))) / M[r][r]
    return x


class LearnedObserver:
    def __init__(self):
        self.rooms: list = []
        self.units: list = []
        self.A: dict = {}          # room -> (nu+1)x(nu+1) information matrix (forgetting applied)
        self.b: dict = {}          # room -> nu+1 vector
        self.n: dict = {}          # room -> observations seen (not forgotten: for MIN_OBS)
        self.pending: deque = deque()     # one-step predictions waiting for their reading: {"t", "base", "causes"}
        self.forecasts: deque = deque()   # 2 h forecasts waiting: {"t", "end", "raw", "corr"} (end values per room)
        self.scores: deque = deque()      # (t, room, raw err, corrected err)
        self.next_forecast = None
        self.error = None

    def _reset(self, rooms, units):
        self.rooms, self.units = list(rooms), list(units)
        k = len(units) + 1
        self.A = {r: [[RIDGE if i == j else 0.0 for j in range(k)] for i in range(k)] for r in rooms}
        self.b = {r: [0.0] * k for r in rooms}
        self.n = {r: 0 for r in rooms}
        self.pending.clear(); self.forecasts.clear()

    def theta(self, room) -> list:
        """[a_u per unit..., d] for a room; zeros until MIN_OBS."""
        if room not in self.A or self.n.get(room, 0) < MIN_OBS:
            return [0.0] * (len(self.units) + 1)
        v = _solve(self.A[room], self.b[room])
        nu = len(self.units)
        return [min(A_HI, max(A_LO, x)) for x in v[:nu]] + [min(D_LIM, max(-D_LIM, v[nu]))]

    def _update(self, room, x, r):
        f = math.exp(-15.0 / TAU_MIN)
        A, b = self.A[room], self.b[room]
        k = len(x)
        for i in range(k):
            b[i] = f * b[i] + x[i] * r
            for j in range(k):
                A[i][j] = f * (A[i][j] - (RIDGE if i == j else 0.0)) + x[i] * x[j] + (RIDGE if i == j else 0.0)
        self.n[room] = self.n.get(room, 0) + 1

    def tick(self, now: datetime, lm, ls: dict, plan_for, readings: dict):
        """Every planner cycle. lm: learned.LearnedHouse; ls: mpc learned_state now; plan_for(t, blocks) -> the learned plan
        (per 15-min block, per unit (mode index, setpoint, fan)) of the commands REALLY sent from t, None while not yet known;
        readings: room -> F now."""
        try:
            if lm.rooms != self.rooms or lm.units != self.units:
                self._reset(lm.rooms, lm.units)
            nr, nu = len(self.rooms), len(self.units)
            # 1. one-step observations whose 15 min are over: the residual against what the commands really did
            while self.pending and now - self.pending[0]["t"] >= timedelta(minutes=15):
                p = self.pending.popleft()
                if now - p["t"] > timedelta(minutes=25):
                    continue                                   # a gap (restart, outage): skip, don't learn from a stale pair
                pl = plan_for(p["t"], 1)
                if pl is None:
                    continue
                base = self._roll(lm, p["ls"], pl, 1)[0]
                offs = [self._roll(lm, p["ls"], self._off(pl, j), 1)[0] for j in range(nu)]
                for k, room in enumerate(self.rooms):
                    y = readings.get(room)
                    if y is None or base[k] != base[k]:
                        continue
                    x = [base[k] - offs[j][k] for j in range(nu)] + [1.0]
                    if any(v != v for v in x):
                        continue
                    self._update(room, x, y - base[k])
            self.pending.append({"t": now, "ls": ls})
            # 2. 2 h forecasts whose end has come: raw vs corrected, against the readings
            while self.forecasts and now >= self.forecasts[0]["end"]:
                f = self.forecasts.popleft()
                if now - f["end"] > timedelta(minutes=10):
                    continue
                pl = plan_for(f["t"], lm.nb)
                if pl is None:
                    continue
                base = self._roll(lm, f["ls"], pl, lm.nb)
                offs = [self._roll(lm, f["ls"], self._off(pl, j), lm.nb) for j in range(nu)]
                last = lm.nb - 1
                for k, room in enumerate(self.rooms):
                    y = readings.get(room)
                    if y is None or base[last][k] != base[last][k]:
                        continue
                    th = f["theta"][room]
                    corr = base[last][k] + sum(th[j] * (base[last][k] - offs[j][last][k]) for j in range(nu)) + th[nu] * lm.nb
                    self.scores.append((now, room, base[last][k] - y, corr - y))
            while self.scores and now - self.scores[0][0] > SCORE_KEEP:
                self.scores.popleft()
            if self.next_forecast is None or now >= self.next_forecast:
                self.next_forecast = now + FORECAST_EVERY
                self.forecasts.append({"t": now, "end": now + timedelta(minutes=15 * lm.nb), "ls": ls,
                                       "theta": {r: self.theta(r) for r in self.rooms}})
            self.error = None
        except Exception as e:  # noqa: BLE001 - a shadow must never break the planner
            self.error = f"{type(e).__name__}: {e}"

    @staticmethod
    def _off(plan, j):
        return [[(4, None, c[2]) if q == j else c for q, c in enumerate(row)] for row in plan]

    @staticmethod
    def _roll(lm, ls, plan, steps):
        return lm.rollout(ls["T0"], ls["T15"], ls["T30"], ls["past_runs"], ls["since"], ls["running"], ls["minute"],
                          plan, ls["outdoor"], ls["sun"], steps=steps, wx=ls.get("wx"))

    def verdict(self) -> dict:
        raw = [r for _, _, r, _ in self.scores]; cor = [c for _, _, _, c in self.scores]
        rm = lambda v: math.sqrt(sum(x * x for x in v) / len(v)) if v else None
        out = {"pairs": len(raw), "rmse_raw": rm(raw), "rmse_corrected": rm(cor), "verdict": "not enough yet"}
        if len(raw) >= MIN_SCORES and out["rmse_raw"]:
            ratio = out["rmse_corrected"] / out["rmse_raw"]
            out["ratio"] = round(ratio, 3)
            out["verdict"] = "would help" if ratio <= 0.95 else ("would hurt" if ratio >= 1.0 else "about the same")
        return out

    def debug(self) -> dict:
        per = {}
        for room in self.rooms:
            th = self.theta(room)
            rs = [(r, c) for _, rr, r, c in self.scores if rr == room]
            per[room] = {"obs": self.n.get(room, 0), "gain": {u: round(1 + th[j], 2) for j, u in enumerate(self.units)},
                         "drift_f_per_h": round(th[-1] * 4, 2),
                         "rmse_raw": round(math.sqrt(sum(r * r for r, _ in rs) / len(rs)), 2) if rs else None,
                         "rmse_corrected": round(math.sqrt(sum(c * c for _, c in rs) / len(rs)), 2) if rs else None}
        return {"mode": "shadow", "error": self.error, **self.verdict(), "rooms": per}

    def to_state(self) -> dict:
        return {"rooms": self.rooms, "units": self.units, "A": self.A, "b": self.b, "n": self.n,
                "scores": [(t.isoformat(), r, a, c) for t, r, a, c in self.scores]}

    def load_state(self, d: dict):
        if not d:
            return
        try:
            self.rooms, self.units = list(d["rooms"]), list(d["units"])
            self.A, self.b, self.n = d["A"], d["b"], d["n"]
            self.scores = deque((datetime.fromisoformat(t), r, a, c) for t, r, a, c in d.get("scores", []))
        except (KeyError, TypeError, ValueError):
            self._reset(self.rooms, self.units)
