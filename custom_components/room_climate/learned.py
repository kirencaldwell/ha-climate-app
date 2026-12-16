"""The learned house model in pure Python (the Green has no numpy): what the MPC asks "if the units get these commands,
what will every room's temperature be?". Trained on the mini PC (tools/learned_house.py), exported to JSON
(tools/learned_export.py); the features here must match that file's unit_x / room_x exactly.

Two parts, in 15-minute blocks:
- one model per unit: from the command (mode, setpoint, fan) and the unit's state, the fraction of the block it runs;
- one model per horizon (15, 30, ... min): every temperature's change from now, given each unit's heating and cooling
  run fraction in every block up to that horizon.

A file with "linear" is the hybrid design: per temperature a signed linear response (heating can only warm, in proportion to run
time and to how hard the unit was asked to work) plus trees for the rest, and no clock anywhere (with it, the model had learned the
schedule's routine: that rooms stop cooling at 6 am by themselves). Files without it are read as before. A hybrid file with "leak"
also reads the shared-compressor leak: a unit left in heat (cool) but idle still warms (cools) its room while another unit runs.
"""
from __future__ import annotations

import math

GAP_MAX = 6.0  # as in tools/learned_house.py
MODES = ("heat", "cool", "dry", "fan_only", "off")
STEP = 15


class Trees:
    """A boosted-tree ensemble as flat lists: per tree (feature, threshold, left, right, value, missing goes left),
    feature -1 for a leaf. A missing input (NaN) goes the way training sent missing values, as scikit-learn does."""

    def __init__(self, d: dict):
        self.base = d["base"]
        self.trees = [(t["f"], t["t"], t["l"], t["r"], t["v"], t.get("m") or [0] * len(t["f"])) for t in d["trees"]]

    def predict(self, x: list) -> float:
        s = self.base
        for f, th, le, ri, v, mi in self.trees:
            n = 0
            while f[n] >= 0:
                xv = x[f[n]]
                if xv <= th[n]:
                    n = le[n]
                elif xv != xv:                     # NaN
                    n = le[n] if mi[n] else ri[n]
                else:
                    n = ri[n]
            s += v[n]
        return s


class LearnedHouse:
    def __init__(self, d: dict):
        self.rooms, self.units = d["rooms"], d["units"]
        self.names = self.rooms + ["unit:" + u for u in self.units]
        self.nb = d["blocks"]
        self.unit_models = [Trees(m) for m in d["unit_models"]]
        self.linear = [[(list(zip(k["i"], k["c"])), k["b"]) for k in h] for h in d["linear"]] if d.get("linear") else None
        self.room_models = [Trees(m) for m in (d["room_trees"] if self.linear else d["room_models"])]
        self.meta = d.get("meta", {})
        self.leak = bool(d.get("leak")) and self.linear is not None
        # "wx": the 6 h history window and the plan's weather (tools/learned_house.wx_feats); rollout then needs `wx`
        w = d.get("wx") if self.linear is not None else None
        self.wx = None if not w else {"lags": [int(g) for g in w["lags"]], "hours": int(w["hours"]), "sun": list(w["sun"])}

    @staticmethod
    def _unit_x(mode, sp, fan_auto, reading, tr15, run15, run60, since, running_now, out, hs, hc):
        oh = [1.0 if mode == k else 0.0 for k in range(len(MODES))]
        gap = (sp - reading) if sp is not None else 0.0
        sgap = gap if mode == 0 else (-gap if mode in (1, 2) else 0.0)
        return oh + [sgap, gap, reading, tr15, run15, run60, min(since, 240) / 60, running_now, fan_auto, out, hs, hc]

    def _room_x(self, T, tr15, tr30, blocks, out, sun, hs, hc, k):
        nT = len(T)
        nb = [T[q] - T[k] for q in range(nT)]
        nb = [0.0 if d != d else d for d in nb]  # a missing reading: 0, as training saw it (nan_to_num)
        return ([1.0 if q == k else 0.0 for q in range(nT)] + [T[k], tr15[k], tr30[k], out - T[k], sun]
                + nb + blocks + [hs, hc])

    def wx_x(self, wx: dict, T0: list, k: int, s: int) -> list:
        """The wx inputs for temperature k at horizon block s, exactly as tools/learned_house.wx_feats builds them from the log.
        wx: {"lags": {"15": temps then, ...}, "hours": [per past hour, newest first: {"heat", "cool", "power" (W), "freq" (Hz)
        per unit, "out", "sun": [h, e, s, w]}], "plan": [per 15-min block: {"out", "sun": [h, e, s, w]}]}. Missing: 0, as
        training saw NaN (nan_to_num)."""
        nb, nT, nu, ns = self.nb, len(T0), len(self.units), len(self.wx["sun"])
        z = lambda v: 0.0 if v is None or v != v else float(v)
        t0 = T0[k]
        a = []
        for q in range(nb):
            if q <= s:
                b = wx["plan"][q]
                a += [z(None if b.get("out") is None else b["out"] - t0)] + [z(v) for v in (b.get("sun") or [None] * ns)]
            else:
                a += [0.0] * (1 + ns)
        lag = wx["lags"]
        a += [z(None if lag[str(g)][k] is None else t0 - lag[str(g)][k]) for g in self.wx["lags"]]
        for g in ("60", "180"):
            a += [z(None if (T0[q] != T0[q] or lag[g][q] is None) else T0[q] - lag[g][q]) for q in range(nT)]
        for h in wx["hours"][:self.wx["hours"]]:
            a += [z(v) for v in h["heat"]] + [z(v) for v in h["cool"]] + [z(None if v is None else v / 1000.0) for v in h["power"]] \
                + [z(None if v is None else v / 100.0) for v in h["freq"]] + [z(None if h.get("out") is None else h["out"] - t0)] \
                + [z(v) for v in (h.get("sun") or [None] * ns)]
        return [z(v) for v in a]

    def rollout(self, T0: list, T15: list, T30: list, past_runs: list, since: list, running: list, minute_of_day: float,
                plan: list, outdoor: list, sun: list, steps: int = None, runs: list = None, wx: dict = None) -> list:
        """Every temperature (self.names order) at the end of each block.
        T0/T15/T30: temperatures now, 15 and 30 min ago (no None: fill missing rooms before calling).
        past_runs: the last 4 blocks' run fraction per unit, oldest first. since: minutes since each unit started or
        stopped; running: 1/0 now. plan: per block, per unit (mode index, setpoint or None, fan_auto 1/0).
        outdoor, sun: per block (F, W/m2), forecast means over each block. A missing temperature is NaN (its own
        prediction stays NaN). `runs`, if given, gets each block's run fraction per unit (+ heating, - cooling)."""
        nr, nu, NB = len(self.rooms), len(self.units), self.nb
        steps = min(steps or NB, NB, len(plan))
        tr15 = [a - b for a, b in zip(T0, T15)]; tr30 = [a - b for a, b in zip(T0, T30)]
        heat = [[0.0] * NB for _ in range(nu)]; cool = [[0.0] * NB for _ in range(nu)]
        hist = [list(r) for r in past_runs]
        since = list(since); running = list(running)
        ang = 2 * math.pi * minute_of_day / 1440
        hs0, hc0 = math.sin(ang), math.cos(ang)
        gheat = [[0.0] * NB for _ in range(nu)]; gcool = [[0.0] * NB for _ in range(nu)]
        lheat = [[0.0] * NB for _ in range(nu)]; lcool = [[0.0] * NB for _ in range(nu)]   # leak drive (leak_block in tools/learned_house.py)
        preds = []
        for s in range(steps):
            T = T0 if s == 0 else preds[-1]
            Tp = T15 if s == 0 else (T0 if s == 1 else preds[-2])
            a2 = 2 * math.pi * ((minute_of_day + s * STEP) % 1440) / 1440
            hs, hc = (math.sin(a2), math.cos(a2)) if self.linear is None else (0.0, 0.0)
            this = [0.0] * nu
            for j in range(nu):
                mode, sp, fan = plan[s][j]
                if mode is None or mode < 0 or mode not in (0, 1, 2):
                    continue
                rd = T[nr + j]
                x = self._unit_x(mode, sp, fan, rd, rd - Tp[nr + j], hist[-1][j], sum(h[j] for h in hist[-4:]) / 4,
                                 since[j], running[j], outdoor[s], hs, hc)
                y = min(1.0, max(0.0, self.unit_models[j].predict(x)))
                (heat if mode == 0 else cool)[j][s] = y
                this[j] = y
                g = 0.0 if sp is None or rd != rd else (sp - rd if mode == 0 else rd - sp)
                (gheat if mode == 0 else gcool)[j][s] = y * min(GAP_MAX, max(0.0, g))
            hist.append(this)
            if runs is not None:
                runs.append([heat[j][s] - cool[j][s] for j in range(nu)])
            for j in range(nu):
                on = this[j] > 0.5
                since[j] = 0.0 if on != (running[j] > 0.5) else min(since[j] + STEP, 240)
                running[j] = 1.0 if on else 0.0
            if self.leak:
                sh = sum(heat[j][s] for j in range(nu)); sc = sum(cool[j][s] for j in range(nu))
                for j in range(nu):
                    md = plan[s][j][0]
                    if md == 0:
                        lheat[j][s] = (1.0 - heat[j][s]) * min(1.0, sh - heat[j][s])
                    elif md in (1, 2):
                        lcool[j][s] = (1.0 - cool[j][s]) * min(1.0, sc - cool[j][s])
            blocks = [v for row in heat for v in row] + [v for row in cool for v in row]
            o = sum(outdoor[:s + 1]) / (s + 1); sn = sum(sun[:s + 1]) / (s + 1)
            m = self.room_models[s]
            if self.linear is not None:
                blocks += [v for row in gheat for v in row] + [v for row in gcool for v in row]
                if self.leak:
                    blocks += [v for row in lheat for v in row] + [v for row in lcool for v in row]
                row = []
                for k, (co, b) in enumerate(self.linear[s]):
                    if T0[k] != T0[k]:
                        row.append(T0[k]); continue
                    x = self._room_x(T0, tr15, tr30, blocks, o, sn, 0.0, 0.0, k)[:-2]
                    if self.wx is not None:
                        if wx is None:
                            raise ValueError("this learned model needs the history window and the plan's weather (wx)")
                        x = x + self.wx_x(wx, T0, k, s)
                    row.append(T0[k] + b + sum(c * x[q] for q, c in co) + m.predict(x))
                preds.append(row)
                continue
            preds.append([T0[k] + m.predict(self._room_x(T0, tr15, tr30, blocks, o, sn, hs0, hc0, k)) if T0[k] == T0[k] else T0[k]
                          for k in range(len(T0))])
        return preds
