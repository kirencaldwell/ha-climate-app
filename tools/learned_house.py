"""Learned house model for the MPC: two learned parts chained in 15-minute steps, no physics.

1. Unit model, one per unit: from the command (mode, setpoint, fan) and the unit's state (its own temperature reading,
   how much it ran lately, minutes since it started or stopped), the fraction of the next 15 minutes it runs
   (heating or cooling, by the mode).
2. Room model, one for all rooms and the units' readings: from every temperature now and its trend, the outdoor
   temperature, the sun, the hour and each unit's run fraction over the next 15 minutes, each temperature's change.

A plan (commands per unit per 15-minute block) is rolled out by alternating the two: that is the predictor the MPC asks.
Scored here out of sample (the last --test-days days, never trained on): roll out 2 h from every half hour using the
commands that were really sent, and compare with what the rooms did, next to "nothing changes".

Run (mini PC): ~/room-climate-watch/venv/bin/python tools/learned_house.py --data ~/.local/share/room-climate-watch/ha/room_climate_data
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
from datetime import datetime, timedelta

import numpy as np

STEP = 15                 # minutes per model step
HORIZON = 120             # rollout length scored
MODES = ("heat", "cool", "dry", "fan_only", "off")
# --wx: the history window (the 6 h before the forecast starts) and the weather over the plan, per 15-min block.
# Only inputs the Green also has live: outdoor and the sun (overhead h and on each wall e/s/w, W/m2 / 1000) from the forecast.
HIST_LAGS = (15, 30, 60, 90, 120, 180, 240, 300, 360)   # minutes back: each temperature's own change since then
HIST_HOURS = 6                                          # hourly means of runs, unit power/compressor speed, outdoor, sun
SUNK = ("h", "e", "s", "w")
# the units' diagnostic sensors in the log ("extra"), by unit, for logs from before rows carried them per unit
UNIT_EXTRA = {"air_handler": "living_room_air_handler", "minisplit_1": "master_bedroom_master_bedroom_serin", "minisplit_2": "bedroom"}


def load_days(path, since=None, until=None):
    """Day -> rows of the minute log; `since` / `until` ("YYYY-MM-DD", inclusive) load only those days (memory: the
    whole log as arrays is ~2 GB a process)."""
    days = {}
    for f in sorted(glob.glob(os.path.join(path, "*.jsonl*"))):
        day = os.path.basename(f).split(".")[0]
        if (since and day < since) or (until and day > until):
            continue
        opener = gzip.open if f.endswith(".gz") else open
        rows = []
        try:
            for l in opener(f, "rt"):
                if l.strip():
                    try:
                        rows.append(json.loads(l))
                    except ValueError:  # a half-written line (the day's log was copied while being written)
                        pass
        except (OSError, EOFError):
            continue
        if len(rows) > len(days.get(day, [])):
            days[day] = rows
    return days


def ffill(a, limit):
    """Carry the last value forward over gaps up to `limit` minutes (per column); longer gaps stay NaN."""
    a = a.copy(); n = len(a)
    cols = a.reshape(n, -1)
    for j in range(cols.shape[1]):
        s = cols[:, j]; m = np.isnan(s)
        idx = np.where(~m, np.arange(n), 0); np.maximum.accumulate(idx, out=idx)
        f = s[idx]; f[(np.arange(n) - idx > limit) | (m & (idx == 0))] = np.nan
        cols[:, j] = f
    return cols.reshape(a.shape)


class Log:
    """The minute log as arrays: temperatures (rooms, then each unit's own reading), commands, run flags, weather."""

    def __init__(self, days):
        recs = [r for d in sorted(days) for r in days[d]]
        self.t0 = datetime.fromisoformat(recs[0]["t"])
        self.rooms = sorted({k for r in recs for k, v in r["rooms"].items() if v.get("temp") is not None})
        self.units = sorted({k for r in recs for k in (r.get("units") or {})})
        self.names = self.rooms + [f"unit:{u}" for u in self.units]
        n = int((datetime.fromisoformat(recs[-1]["t"]) - self.t0).total_seconds() // 60) + 1
        nr, nu = len(self.rooms), len(self.units)
        self.n = n
        self.T = np.full((n, nr + nu), np.nan)
        self.mode = np.full((n, nu), -1)          # index into MODES; -1 unknown
        self.sp = np.full((n, nu), np.nan)
        self.fan_auto = np.ones((n, nu))
        self.run = np.full((n, nu), np.nan)       # 1 while heating/cooling, 0 idle/off
        self.out = np.full(n, np.nan); self.sun = np.full(n, np.nan)
        self.sunv = [None] * n                    # (elev, az, ghi, dni, dhi) for the physics comparison
        self.S = np.full((n, 4), np.nan)          # the sun as the Green's sun_at gives it: h, e, s, w (wx)
        self.P = np.full((n, nu), np.nan); self.F = np.full((n, nu), np.nan)   # unit input power (W), compressor frequency (Hz)
        self.X = np.zeros((n, nu))                # the exploration nudge in force (F; core.dither_offset), 0 when none
        for r in recs:
            i = int((datetime.fromisoformat(r["t"]) - self.t0).total_seconds() // 60)
            if not 0 <= i < n:
                continue
            for j, k in enumerate(self.rooms):
                v = (r["rooms"].get(k) or {}).get("temp")
                if v is not None:
                    self.T[i, j] = v
            for j, k in enumerate(self.units):
                u = (r.get("units") or {}).get(k) or {}
                if u.get("temp") is not None:
                    self.T[i, nr + j] = u["temp"]
                st = u.get("state")
                self.mode[i, j] = MODES.index(st) if st in MODES else -1
                if u.get("sp") is not None:
                    self.sp[i, j] = u["sp"]
                self.fan_auto[i, j] = 1.0 if (u.get("fan") in (None, "auto")) else 0.0
                a = u.get("action")
                if a is not None:
                    self.run[i, j] = 1.0 if a in ("heating", "cooling", "drying") else 0.0
            if r.get("outdoor") is not None:
                self.out[i] = r["outdoor"]
            sn = r.get("sun") or {}
            self.sun[i] = sn.get("ghi") or 0.0
            self.sunv[i] = (sn.get("elev"), sn.get("az"), sn.get("ghi") or 0.0, sn.get("dni") or 0.0, sn.get("dhi") or 0.0)
            self.S[i] = sun_hesw(sn, (r.get("weather") or {}).get("cloud"))
            for j, k in enumerate(self.units):
                self.X[i, j] = float((r.get("explore") or {}).get(k, 0.0) or 0.0)
            ex = r.get("extra") or {}
            for j, k in enumerate(self.units):
                u = (r.get("units") or {}).get(k) or {}
                pw, fq = u.get("power"), u.get("freq")
                if pw is None and k in UNIT_EXTRA:
                    pw, fq = ex.get(f"sensor.{UNIT_EXTRA[k]}_input_power"), ex.get(f"sensor.{UNIT_EXTRA[k]}_compressor_frequency")
                if isinstance(pw, (int, float)):
                    self.P[i, j] = pw
                if isinstance(fq, (int, float)):
                    self.F[i, j] = fq
        self.T = ffill(self.T, 20)
        self.sp = ffill(self.sp, 60); self.run = ffill(self.run, 5)
        self.out = ffill(self.out, 180); self.sun = ffill(self.sun, 30)
        self.S = ffill(self.S, 30); self.P = ffill(self.P, 15); self.F = ffill(self.F, 15)
        m = self.mode.astype(float); m[m < 0] = np.nan; m = ffill(m, 10); self.mode = np.where(np.isnan(m), -1, m).astype(int)
        # running split by what it does: heating, or cooling/drying (the room models need the sign)
        self.runH = np.where(self.mode == 0, self.run, 0.0); self.runC = np.where((self.mode == 1) | (self.mode == 2), self.run, 0.0)
        # minutes since each unit last changed between running and not (capped), from the run flags
        self.since = np.zeros((n, nu))
        for j in range(nu):
            c = 0.0; prev = None
            for i in range(n):
                v = self.run[i, j]
                c = 0.0 if (prev is not None and v != prev and not np.isnan(v)) else min(c + 1, 240)
                if not np.isnan(v):
                    prev = v
                self.since[i, j] = c

    def hour(self, i):
        mins = (self.t0.hour * 60 + self.t0.minute + i) % 1440
        return np.sin(2 * np.pi * mins / 1440), np.cos(2 * np.pi * mins / 1440)


# ---------- features (shared by training and rollout, so the rollout sees exactly what training saw) ----------

def unit_x(j, mode, sp, fan_auto, reading, tr15, run15, run60, since, running_now, out, hs, hc):
    oh = [1.0 if mode == k else 0.0 for k in range(len(MODES))]
    gap = (sp - reading) if not np.isnan(sp) else 0.0
    sgap = gap if mode == 0 else (-gap if mode in (1, 2) else 0.0)   # positive = the unit has work to do in its mode
    return oh + [sgap, gap, reading, tr15, run15, run60, min(since, 240) / 60, running_now, fan_auto, out, hs, hc]


NB = HORIZON // STEP     # blocks in a plan


def room_x(T, tr15, tr30, blocks, out, sun, hs, hc, k, nT):
    """Row for temperature k (a room or a unit's reading) `h` minutes ahead (one model per h): its state now, everyone
    else relative, and each unit's run fraction in every 15-minute block up to h (zeros after)."""
    nb = np.nan_to_num(T - T[k], nan=0.0)
    oh = np.zeros(nT); oh[k] = 1.0
    return np.concatenate([oh, [T[k], tr15[k], tr30[k], out - T[k], sun], nb, blocks.ravel(), [hs, hc]])


GAP_MAX = 6.0   # F: asking for more than this doesn't make a unit work harder


def unit_gap(heat, sp, reading):
    """How hard a unit is asked to work in its mode (F, 0..GAP_MAX): setpoint against its own reading at the block's start."""
    d = np.nan_to_num(np.asarray(sp, float) - np.asarray(reading, float), nan=0.0)
    return np.clip(d if heat else -d, 0.0, GAP_MAX)


def sun_hesw(sn, cloud=None):
    """The sun as the Green's planner sees it (model.sun_from_irradiance with the HRRR estimate, else model.sun_vector from the
    cloud cover): overhead h and the east/south/west walls, W/m2 / 1000."""
    import math
    el, az = sn.get("elev"), sn.get("az")
    if el is None or az is None:
        return [np.nan] * 4
    if sn.get("ghi") is not None:
        h = max(0.0, sn["ghi"] / 1000.0); walls = [0.0, 0.0, 0.0]
        if el > 0:
            beam = (sn.get("dni") or 0.0) * math.cos(math.radians(el)) / 1000.0; sky = 0.5 * (sn.get("dhi") or 0.0) / 1000.0
            walls = [max(0.0, beam * math.cos(math.radians(az - b))) + sky for b in (90.0, 180.0, 270.0)]
        return [h] + walls
    import sys as _s
    _s.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "custom_components", "room_climate"))
    import model as _hm
    v = _hm.sun_vector(el, az, cloud)
    return [v.get(q, 0.0) for q in SUNK]


def wx_len(nT, nu):
    return NB * (1 + len(SUNK)) + len(HIST_LAGS) + 2 * nT + HIST_HOURS * (4 * nu + 1 + len(SUNK))


def wx_feats(L, i, k, hb):
    """The --wx inputs for temperature k, forecast from minute i, horizon block hb (shared by training and rollout; the Green
    builds the same from its live buffers, learned.LearnedHouse.wx_x). Plan window, per 15-min block up to hb (zeros after):
    outdoor minus temperature k, then the sun h/e/s/w (the forecast's, on the Green). History window (the 6 h before i):
    temperature k's change since each of HIST_LAGS, every temperature's change over 1 h and 3 h, then per past hour (newest
    first): each unit's heating and cooling run fraction, input power (kW) and compressor speed (Hz / 100), outdoor minus
    temperature k, and the sun h/e/s/w."""
    T = L.T; a = []
    for s_ in range(NB):
        if s_ <= hb:
            w = slice(i + s_ * STEP + 1, i + (s_ + 1) * STEP + 1)
            a += [np.nanmean(L.out[w]) - T[i, k]] + list(np.nanmean(L.S[w], axis=0))
        else:
            a += [0.0] * (1 + len(SUNK))
    a += [T[i, k] - T[i - g, k] for g in HIST_LAGS]
    a += list(T[i] - T[i - 60]) + list(T[i] - T[i - 180])
    for q in range(HIST_HOURS):
        w = slice(i - 60 * (q + 1) + 1, i - 60 * q + 1)
        a += list(np.nanmean(L.runH[w], axis=0)) + list(np.nanmean(L.runC[w], axis=0)) + list(np.nanmean(L.P[w], axis=0) / 1000.0) \
            + list(np.nanmean(L.F[w], axis=0) / 100.0) + [np.nanmean(L.out[w]) - T[i, k]] + list(np.nanmean(L.S[w], axis=0))
    return np.array(a, float)


def wx_state(L, i):
    """What the Green hands learned.LearnedHouse.rollout as `wx` at minute i (the parity test builds it from the log; mpc from
    its live buffers): temperatures at each lag, the hourly history and the plan window's outdoor and sun per block."""
    nan = lambda v: None if v != v else float(v)
    hours = []
    for q in range(HIST_HOURS):
        w = slice(i - 60 * (q + 1) + 1, i - 60 * q + 1)
        hours.append({"heat": [nan(v) for v in np.nanmean(L.runH[w], axis=0)], "cool": [nan(v) for v in np.nanmean(L.runC[w], axis=0)],
                      "power": [nan(v) for v in np.nanmean(L.P[w], axis=0)], "freq": [nan(v) for v in np.nanmean(L.F[w], axis=0)],
                      "out": nan(np.nanmean(L.out[w])), "sun": [nan(v) for v in np.nanmean(L.S[w], axis=0)]})
    plan = []
    for s_ in range(NB):
        w = slice(i + s_ * STEP + 1, i + (s_ + 1) * STEP + 1)
        plan.append({"out": nan(np.nanmean(L.out[w])), "sun": [nan(v) for v in np.nanmean(L.S[w], axis=0)]})
    return {"lags": {str(g): [nan(v) for v in L.T[i - g]] for g in sorted(set(HIST_LAGS) | {60, 180})}, "hours": hours, "plan": plan}


def align(L, rooms, units):
    """A view of the log in a model's room and unit order (as the Green builds it): a room the log lacks is NaN, a unit's
    reading the log lacks is the rooms' mean. Unit-indexed arrays must already match (same units, same order)."""
    import copy
    if list(units) != list(L.units):
        raise ValueError(f"units differ: model {units}, log {L.units}")
    if list(rooms) == list(L.rooms):
        return L
    A = copy.copy(L)
    nr = len(L.rooms)
    T = np.full((L.n, len(rooms) + len(units)), np.nan)
    for k, r in enumerate(rooms):
        if r in L.rooms:
            T[:, k] = L.T[:, L.rooms.index(r)]
    with np.errstate(all="ignore"):
        mean = np.nanmean(L.T[:, :nr], axis=1)
    for j in range(len(units)):
        col = L.T[:, nr + j]
        T[:, len(rooms) + j] = np.where(np.isnan(col), mean, col)
    A.T, A.rooms = T, list(rooms)
    return A


def green_inputs(L, i, plan=None, steps=NB):
    """Everything learned.LearnedHouse.rollout takes at minute i, built from the log exactly as training sees it (the
    parity test checks the two agree): (args, kwargs). plan: per block, per unit (mode index, setpoint, fan auto); default
    the commands really sent (each block's as it stood 2 min in)."""
    nu = len(L.units)
    if plan is None:
        plan = [[(int(L.mode[i + s_ * STEP + 2, j]), None if L.sp[i + s_ * STEP + 2, j] != L.sp[i + s_ * STEP + 2, j]
                  else float(L.sp[i + s_ * STEP + 2, j]), float(L.fan_auto[i + s_ * STEP, j])) for j in range(nu)] for s_ in range(steps)]
    T0 = [float(v) for v in L.T[i]]
    fill = lambda row: [float(v) if v == v else T0[k] for k, v in enumerate(row)]
    past = [[float(v) for v in np.nan_to_num(np.nanmean(L.run[i - 59 + 15 * q:i - 44 + 15 * q], axis=0))] for q in range(4)]
    out = [float(np.nanmean(L.out[i + STEP * q + 1:i + STEP * q + STEP + 1])) for q in range(NB)]
    sun = [float(np.nanmean(L.sun[i + STEP * q + 1:i + STEP * q + STEP + 1])) for q in range(NB)]
    t = L.t0 + timedelta(minutes=i)
    args = (T0, fill(L.T[i - 15]), fill(L.T[i - 30]), past, [float(v) for v in L.since[i]], [float(v) for v in np.nan_to_num(L.run[i])],
            t.hour * 60 + t.minute, plan, out, sun)
    return args, {"steps": steps, "wx": wx_state(L, i)}


def room_x2(T, tr15, tr30, blocks, gaps, out, sun, k, nT, leak=None, wx=None):
    """room_x without the clock (it learned the schedule's routine: "the room stops cooling at 6 am", heater or not), plus each
    block's run fraction times how hard the unit was asked to work: on/off alone hides a factor 2-3 in output. With `leak`,
    also each unit's leak drive per block (see leak_block)."""
    parts = [room_x(T, tr15, tr30, blocks, out, sun, 0.0, 0.0, k, nT)[:-2], gaps.ravel()]
    return np.concatenate(parts + ([leak.ravel()] if leak is not None else []) + ([wx] if wx is not None else []))


def leak_block(modes, heat, cool):
    """The shared-compressor leak, per unit for one block: a unit left in heat (cool) but not running still gets refrigerant
    while another unit on the same outdoor unit runs, and warms (cools) its room. Drive = (in that mode) x (the part of the
    block it is idle) x (how much the others run in that mode, capped at 1). Switched fully off (mode off), no leak.
    modes: mode index per unit (-1 unknown); heat, cool: run fraction per unit. -> (2, nu)."""
    nu = len(modes); out = np.zeros((2, nu)); sh, sc = float(np.sum(heat)), float(np.sum(cool))
    for j in range(nu):
        if modes[j] == 0:
            out[0, j] = (1.0 - heat[j]) * min(1.0, sh - heat[j])
        elif modes[j] in (1, 2):
            out[1, j] = (1.0 - cool[j]) * min(1.0, sc - cool[j])
    return out


def linear_fit(A, y, lo, hi, w, ridge=3.0):
    """Weighted ridge with signed coefficients -> (coefficients, intercept)."""
    from scipy.optimize import lsq_linear
    W = w / w.sum(); mu = W @ A; ym = W @ y; sd = np.sqrt(W @ (A - mu) ** 2); use = sd > 1e-6
    q = np.sqrt(W * len(y)); B = (A[:, use] - mu[use]) / sd[use]; n = int(use.sum())
    M = np.vstack([B * q[:, None], np.sqrt(ridge * len(y) / 1000) * np.eye(n)])
    c = np.zeros(A.shape[1])
    c[use] = lsq_linear(M, np.concatenate([(y - ym) * q, np.zeros(n)]), bounds=(lo[use], hi[use])).x / sd[use]
    return c, float(ym - mu @ c)


def unit_rows(L, i, j):
    s = slice(i + 1, i + STEP + 1)
    if L.mode[i, j] < 0 or np.isnan(L.run[s, j]).any() or np.isnan(L.T[i, len(L.rooms) + j]):
        return None
    rd = L.T[i, len(L.rooms) + j]; tr = rd - L.T[i - 15, len(L.rooms) + j]
    if np.isnan(tr):
        return None
    hs, hc = L.hour(i)
    x = unit_x(j, L.mode[i, j], L.sp[i, j], L.fan_auto[i, j], rd, tr, np.nanmean(L.run[i - 14:i + 1, j]),
               np.nanmean(L.run[i - 59:i + 1, j]), L.since[i, j], L.run[i, j], L.out[i], hs, hc)
    return x, float(np.mean(L.run[s, j]))


def room_rows(L, i, hb, gaps=False, leak=False, wx=False):
    """Training rows for horizon (hb + 1) * STEP minutes from minute i."""
    nT = L.T.shape[1]; h = (hb + 1) * STEP
    if np.isnan(L.out[i:i + h + 1]).any() or np.isnan(L.run[i + 1:i + h + 1]).any():
        return []
    T, f = L.T[i], L.T[i + h]
    tr15, tr30 = T - L.T[i - 15], T - L.T[i - 30]
    blocks = np.zeros((2, len(L.units), NB))
    for s_ in range(hb + 1):
        w = slice(i + s_ * STEP + 1, i + (s_ + 1) * STEP + 1)
        blocks[0, :, s_] = L.runH[w].mean(axis=0); blocks[1, :, s_] = L.runC[w].mean(axis=0)
    if gaps:
        g = np.zeros((2, len(L.units), NB)); nr = len(L.rooms)
        for s_ in range(hb + 1):
            t = i + s_ * STEP
            g[0, :, s_] = blocks[0, :, s_] * unit_gap(True, L.sp[t + 2], L.T[t, nr:])   # + 2: a command just sent shows a minute later
            g[1, :, s_] = blocks[1, :, s_] * unit_gap(False, L.sp[t + 2], L.T[t, nr:])
    lk = None
    if leak:
        lk = np.zeros((2, len(L.units), NB))
        for s_ in range(hb + 1):
            lk[:, :, s_] = leak_block(L.mode[i + s_ * STEP + 2], blocks[0, :, s_], blocks[1, :, s_])
    hs, hc = L.hour(i); rows = []
    o, sn = L.out[i + 1:i + h + 1].mean(), L.sun[i + 1:i + h + 1].mean()
    for k in range(nT):
        if np.isnan(T[k]) or np.isnan(f[k]) or np.isnan(tr30[k]):
            continue
        x = room_x2(T, tr15, tr30, blocks, g, o, sn, k, nT, lk, wx_feats(L, i, k, hb) if wx else None) if gaps else room_x(T, tr15, tr30, blocks, o, sn, hs, hc, k, nT)
        rows.append((x, f[k] - T[k], k))
    return rows


def fit(model_factory, X, Y):
    return model_factory().fit(np.array(X), np.array(Y))


def rollout(L, i, unit_models, room_models, steps, oracle=False, plan=None, linear=None, leak=False, wx=False):
    """`linear` (per horizon: coefficients per temperature, intercepts): the hybrid design, see train_rooms. Predict every temperature at the end of each of `steps` 15-minute blocks from minute i. Commands: the ones really
    sent, or `plan` (mode, setpoint) per block and unit. The unit models give each block's run fraction from the
    temperatures predicted at its start; the room models predict each horizon directly from all the blocks so far."""
    nr, nu = len(L.rooms), len(L.units); nT = nr + nu
    T0 = L.T[i]; tr15, tr30 = T0 - L.T[i - 15], T0 - L.T[i - 30]
    hs0, hc0 = L.hour(i)
    blocks = np.zeros((2, nu, NB))         # [heating, cooling] run fraction per unit and block
    gaps = np.zeros((2, nu, NB))           # the same times how hard each was asked to work (hybrid design)
    lk = np.zeros((2, nu, NB)) if leak else None   # the shared-compressor leak drive (leak_block)
    past = [np.nanmean(L.run[i - 59 + 15 * q:i - 44 + 15 * q], axis=0) for q in range(4)]   # the 4 blocks before i
    since = L.since[i].copy(); running = L.run[i].copy()
    preds = []; prev = L.T[i - 15]
    for s_ in range(steps):
        t = i + s_ * STEP
        T = T0 if s_ == 0 else preds[-1]
        Tprev = prev if s_ == 0 else (T0 if s_ == 1 else preds[-2])
        hs, hc = L.hour(t) if linear is None else (0.0, 0.0)
        hist = past + [blocks[0, :, q] + blocks[1, :, q] for q in range(s_)]
        for j in range(nu):
            w = slice(t + 1, t + STEP + 1)
            if oracle:                            # the run fractions that really happened (tests the room models alone)
                blocks[0, j, s_] = float(np.nanmean(L.runH[w, j])); blocks[1, j, s_] = float(np.nanmean(L.runC[w, j])); continue
            mode, sp = (plan[s_][j] if plan is not None else (L.mode[t, j], L.sp[t, j]))
            if mode < 0 or mode not in (0, 1, 2):
                continue
            rd = T[nr + j]
            x = unit_x(j, mode, sp, L.fan_auto[t, j], rd, rd - Tprev[nr + j], hist[-1][j], np.mean([b_[j] for b_ in hist[-4:]]),
                       since[j], running[j], float(np.nanmean(L.out[t + 1:t + STEP + 1])), hs, hc)   # the block's mean, as a forecast gives it
            blocks[0 if mode == 0 else 1, j, s_] = float(np.clip(unit_models[j].predict(np.array([x]))[0], 0.0, 1.0))
        for j in range(nu):
            sp = plan[s_][j][1] if plan is not None else L.sp[t + 2, j]
            gaps[0, j, s_] = blocks[0, j, s_] * unit_gap(True, sp, T[nr + j]); gaps[1, j, s_] = blocks[1, j, s_] * unit_gap(False, sp, T[nr + j])
        if leak:
            md = [plan[s_][j][0] for j in range(nu)] if plan is not None else L.mode[t + 2]
            lk[:, :, s_] = leak_block(md, blocks[0, :, s_], blocks[1, :, s_])
        for j in range(nu):                       # crude: count a start/stop when the run fraction crosses one half
            on = blocks[0, j, s_] + blocks[1, j, s_] > 0.5
            since[j] = 0.0 if on != (running[j] > 0.5) else min(since[j] + STEP, 240)
            running[j] = 1.0 if on else 0.0
        h = (s_ + 1) * STEP
        o, sn = np.nanmean(L.out[i + 1:i + h + 1]), np.nanmean(L.sun[i + 1:i + h + 1])
        if linear is not None:
            X = np.nan_to_num(np.array([room_x2(T0, tr15, tr30, blocks, gaps, o, sn, k, nT, lk, wx_feats(L, i, k, s_) if wx else None)
                                        for k in range(nT)]), nan=0.0)
            C, b = linear[s_]
            preds.append(T0 + (X * C).sum(1) + b + room_models[s_].predict(X)); continue
        X = [room_x(T0, tr15, tr30, blocks, o, sn, hs0, hc0, k, nT) for k in range(nT)]
        preds.append(T0 + room_models[s_].predict(np.nan_to_num(np.array(X), nan=0.0)))
    return preds


def starts_of(L, j, lo, hi, gap=60):
    """Minutes in [lo, hi) where unit j starts heating after at least 30 min off and then runs most of the next hour, no unit cooling."""
    out = []
    for i in range(max(lo, 60), min(hi, L.n - HORIZON - 1)):
        if L.runH[i + 1, j] == 1 and np.nansum(L.runH[i - 30:i + 1, j]) == 0 and np.nanmean(L.runH[i + 1:i + 61, j]) >= 0.6 \
                and np.nansum(L.runC[i - 60:i + 61]) == 0 and (not out or i - out[-1] > gap):
            out.append(i)
    return out


def start_check(L, predict, lo, hi):
    """"Does it know the heaters work?": per unit, over its real heating starts in [lo, hi): the change an hour later of the
    room it warms most, real and as predicted (with the run fractions that really happened). -> unit: {room, starts, real, learned}."""
    nr = len(L.rooms); out = {}
    for j, u in enumerate(L.units):
        st = [i for i in starts_of(L, j, lo, hi) if not np.isnan(L.out[i:i + HORIZON]).any() and not np.isnan(L.run[i:i + 61]).any()]
        if not st:
            continue
        real = np.array([L.T[i + 60, :nr] - L.T[i, :nr] for i in st]); pred = np.array([predict(i)[60 // STEP - 1][:nr] - L.T[i, :nr] for i in st])
        ok = (~np.isnan(real)).mean(0) > 0.8
        if not ok.any():
            continue
        k = int(np.argmax([np.nanmean(real[:, q]) if ok[q] else -9.0 for q in range(nr)]))   # the room it warms most
        m = ~np.isnan(real[:, k])
        out[u] = {"room": L.rooms[k], "starts": int(m.sum()), "real": float(real[m, k].mean()), "learned": float(pred[m, k].mean())}
    return out


def train_rooms(L, cut, gbr, half, leak=False, wx=False):
    """The hybrid room models, one per horizon: per temperature a signed linear response (heating only warms, cooling only cools; in
    proportion to run time and to how hard the unit works), then trees for what that leaves. Recent days weigh more (half
    as much every `half` days back): units, vents and furniture change. -> (trees, [(coefficients, intercepts)])."""
    nT, nu = L.T.shape[1], len(L.units); b0 = nT + 5 + nT; n2 = nu * NB
    sign = np.array([0] * b0 + [1] * n2 + [-1] * n2 + [1] * n2 + [-1] * n2 + ([1] * n2 + [-1] * n2 if leak else []) + ([0] * wx_len(nT, nu) if wx else []))
    lo, hi = np.where(sign > 0, 0.0, -np.inf), np.where(sign < 0, 0.0, np.inf)
    trees, linear = [], []
    for hb in range(NB):
        X, Y, K, I = [], [], [], []
        for i in range(360 if wx else 60, cut - (hb + 1) * STEP - 1, 10):
            for x, y, k in room_rows(L, i, hb, gaps=True, leak=leak, wx=wx):
                X.append(x); Y.append(y); K.append(k); I.append(i)
        X = np.nan_to_num(np.array(X), nan=0.0); Y = np.array(Y); K = np.array(K); w = 0.5 ** ((cut - np.array(I)) / 1440 / half)
        C, b, base = np.zeros((nT, X.shape[1])), np.zeros(nT), np.zeros(len(Y))
        for k in range(nT):
            m = K == k
            if m.sum() > 500:
                C[k], b[k] = linear_fit(X[m], Y[m], lo, hi, w[m]); base[m] = X[m] @ C[k] + b[k]
        trees.append(gbr(list(sign)).fit(X, Y - base, sample_weight=w)); linear.append((C, b))
    print(f"hybrid room models trained ({len(Y)} rows at the longest horizon)")
    return trees, linear


def physics_rollout(L, i, hm, m, steps):
    """The physics model (model.py, as fitted on the Green) rolled out from minute i with the commands really sent,
    5-minute steps, no observer corrections: every room's temperature at the end of each 15-minute block."""
    nr = len(L.rooms)
    temps = {r: (float(L.T[i, k]) if not np.isnan(L.T[i, k]) else float(np.nanmean(L.T[i, :nr]))) for k, r in enumerate(L.rooms)}
    temps = {r: temps.get(r, float(np.nanmean(L.T[i, :nr]))) for r in m.rooms}
    masses = dict(temps); lag = {}
    running = {u: bool(L.run[i, j] > 0.5) for j, u in enumerate(L.units)}
    comp = {"h": 0.0}
    out = []
    for s_ in range(steps):
        t = i + s_ * STEP
        modes = {u: (MODES[L.mode[t, j]] if L.mode[t, j] >= 0 else "off") for j, u in enumerate(L.units)}
        sps = {u: (None if np.isnan(L.sp[t, j]) else float(L.sp[t, j])) for j, u in enumerate(L.units)}
        fans = {u: (None if L.fan_auto[t, j] else "high") for j, u in enumerate(L.units)}
        ts = [t + 5 * q for q in range(3)]
        sun = []
        for q in ts:
            v = L.sunv[q] or L.sunv[t]
            sun.append(hm.sun_from_irradiance(*v) if v and v[0] is not None else hm.as_sun(0.0))
        tr, _, running = hm.rollout(m, temps, modes, sps, running, [float(L.out[q]) for q in ts], sun, 5 / 60, 1, lag,
                                    None, fans=fans, masses=masses, comp=comp)
        temps = tr[-1]
        out.append(np.array([temps.get(r, np.nan) for r in L.rooms]))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--test-days", type=int, default=7)
    ap.add_argument("--save", help="write the trained models (pickle) here")
    ap.add_argument("--report", help="write the scores (JSON) here")
    ap.add_argument("--physics", help="room_climate_model.json: score the physics model on the same windows")
    ap.add_argument("--trees", type=int, default=300, help="boosting iterations per model (fewer = faster on the Green)")
    ap.add_argument("--lr", type=float, default=0.06)
    ap.add_argument("--design", choices=("hybrid", "clock"), default="hybrid", help="clock: the first design (trees only, with the hour)")
    ap.add_argument("--half", type=float, default=14.0, help="hybrid: a day this many days back weighs half")
    ap.add_argument("--leak", action="store_true", help="hybrid: add the shared-compressor leak (a unit idling in its mode while another runs)")
    ap.add_argument("--wx", action="store_true", help="hybrid: add the 6 h history window and the plan's weather (wx_feats)")
    ap.add_argument("--cut-at", help="train on the log before this local time (ISO) instead of all but the last --test-days")
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    a = ap.parse_args()
    from sklearn.ensemble import HistGradientBoostingRegressor
    gbr = lambda cst=None: HistGradientBoostingRegressor(max_iter=a.trees, learning_rate=a.lr, max_leaf_nodes=15, l2_regularization=1.0,
                                                         min_samples_leaf=40, random_state=0, monotonic_cst=cst)
    L = Log(load_days(a.data))
    nr, nu = len(L.rooms), len(L.units); nT = nr + nu
    cut = L.n - a.test_days * 1440
    if a.cut_at:
        c_ = datetime.fromisoformat(a.cut_at)
        cut = int(((c_.replace(tzinfo=L.t0.tzinfo) if c_.tzinfo is None else c_) - L.t0).total_seconds() // 60)
    hybrid = a.design == "hybrid"
    print(f"{L.n // 1440} days, temperatures {L.names}, design {a.design}")

    # 1. unit models
    unit_models = []
    for j, u in enumerate(L.units):
        tr, te = [], []
        for i in range(60, L.n - STEP - 1, 5):
            r = unit_rows(L, i, j)
            if r:
                if hybrid:
                    r[0][-2:] = [0.0, 0.0]       # no clock
                (tr if i < cut - STEP else te if i >= cut else []).append(r + (i,))
        cst = [0] * len(tr[0][0]); cst[len(MODES)] = 1   # more work to do in its mode -> never runs less
        w = 0.5 ** ((cut - np.array([i for *_, i in tr])) / 1440 / a.half) if hybrid else None
        m = gbr(cst).fit(np.array([r[0] for r in tr]), np.array([r[1] for r in tr]), sample_weight=w)
        unit_models.append(m)
        if not te:
            continue
        yt = np.array([r[1] for r in te]); pt = np.clip(m.predict(np.array([r[0] for r in te])), 0, 1)
        naive = np.array([r[0][len(MODES) + 4] for r in te])          # "it keeps running as much as in the last 15 min"
        print(f"unit {u:12s} run fraction over 15 min: RMSE learned {np.sqrt(np.mean((yt - pt) ** 2)):.3f}  "
              f"vs same-as-last-15-min {np.sqrt(np.mean((yt - naive) ** 2)):.3f}  (mean run {yt.mean():.2f}, n={len(yt)})")

    # 2. room models, one per horizon
    room_models, linear = train_rooms(L, cut, gbr, a.half, a.leak, a.wx) if hybrid else ([], None)
    for hb in range(0 if hybrid else NB):
        Xtr, Ytr = [], []
        for i in range(60, cut - (hb + 1) * STEP, 10):
            for x, y, k in room_rows(L, i, hb):
                Xtr.append(x); Ytr.append(y)
        nf = len(Xtr[0]); cst = [0] * nf
        b0 = nT + 5 + nT                          # where the blocks start in room_x
        for q in range(nu * NB):
            cst[b0 + q] = 1                       # heating never cools any room
            cst[b0 + nu * NB + q] = -1            # cooling never warms any room
        room_models.append(fit(lambda: gbr(cst), np.nan_to_num(np.array(Xtr), nan=0.0), Ytr))
    if not hybrid:
        print(f"room models trained ({len(Ytr)} rows at the longest horizon)")

    # 3. score: roll out 2 h from every half hour of the test days with the commands really sent
    steps = HORIZON // STEP
    err = {h: [] for h in (30, 60, 120)}; base = {h: [] for h in (30, 60, 120)}; per = {}; orc = {h: [] for h in (30, 60, 120)}
    phy = {h: [] for h in (30, 60, 120)}; hm = pm = None
    if a.physics:
        import sys
        sys.path.insert(0, os.path.join(a.repo, "custom_components", "room_climate"))
        import model as hm  # noqa
        pm = hm.HouseModel.from_dict(json.load(open(a.physics)))
    for i in range(cut + 60, L.n - HORIZON - 1, 30):
        if np.isnan(L.T[i]).all() or np.isnan(L.out[i:i + HORIZON]).any() or (L.mode[i:i + HORIZON] < 0).any():
            continue
        traj = rollout(L, i, unit_models, room_models, steps, linear=linear, leak=a.leak, wx=a.wx)
        tro = rollout(L, i, unit_models, room_models, steps, oracle=True, linear=linear, leak=a.leak, wx=a.wx)
        trp = physics_rollout(L, i, hm, pm, steps) if pm else None
        for h in (30, 60, 120):
            p, y = traj[h // STEP - 1], L.T[i + h]
            po = tro[h // STEP - 1]
            orc[h].extend([po[k] - y[k] for k in range(nr) if not np.isnan(y[k]) and not np.isnan(L.T[i, k])])
            if trp:
                pp = trp[h // STEP - 1]
                for k in range(nr):
                    if not np.isnan(y[k]) and not np.isnan(L.T[i, k]):
                        phy[h].append(pp[k] - y[k]); per.setdefault((L.rooms[k], h, "p"), []).append(pp[k] - y[k])
            for k in range(nr):                   # score the rooms (the units' readings are only inputs)
                if np.isnan(y[k]) or np.isnan(L.T[i, k]):
                    continue
                err[h].append(p[k] - y[k]); base[h].append(L.T[i, k] - y[k])
                per.setdefault((L.rooms[k], h), []).append((p[k] - y[k], L.T[i, k] - y[k]))
    rm = lambda v: float(np.sqrt(np.mean(np.square(v)))) if v else float("nan")
    starts = start_check(L, lambda i: rollout(L, i, unit_models, room_models, 60 // STEP, oracle=True, linear=linear, leak=a.leak, wx=a.wx), cut, L.n) if a.test_days else {}
    for u, v in starts.items():
        print(f"heating starts, {u}: {v['room']} an hour later really {v['real']:+.2f}, predicted {v['learned']:+.2f} F ({v['starts']} starts)")
    if a.report:
        json.dump({"design": a.design, "leak": bool(a.leak), "starts": starts,
                   "at": datetime.now().astimezone().isoformat(timespec="seconds"), "test_days": a.test_days,
                   "rmse_F": {str(h): {"learned": rm(err[h]), "nothing": rm(base[h]), "physics": rm(phy[h]) if phy[h] else None,
                                       "n": len(err[h])} for h in (30, 60, 120)}}, open(a.report, "w"), indent=1)
    print("\nrollout from the real commands (F RMSE, rooms):")
    for h in (30, 60, 120):
        print(f"  {h:3d} min  learned {rm(err[h]):.3f}   with the real run fractions {rm(orc[h]):.3f}   physics {rm(phy[h]):.3f}   nothing changes {rm(base[h]):.3f}   n={len(err[h])}")
    print("  per room at 60 / 120 min (learned / physics / nothing):")
    for r in L.rooms:
        a6 = per.get((r, 60), []); a12 = per.get((r, 120), [])
        if a6:
            print(f"    {r:16s} {rm([x for x, _ in a6]):.2f} / {rm(per.get((r, 60, 'p'), [])):.2f} / {rm([y for _, y in a6]):.2f}   |   "
                  f"{rm([x for x, _ in a12]):.2f} / {rm(per.get((r, 120, 'p'), [])):.2f} / {rm([y for _, y in a12]):.2f}")

    # 4. what-if check: from the same start, all units off vs one unit heating at a high setpoint for the 2 h
    print("\nwhat-if, 2 h, heat mode, one unit asked to heat (setpoint +4 F over its reading) vs every unit off, mean over test starts:")
    starts = [i for i in range(cut + 60, L.n - HORIZON - 1, 180)   # a room with no sensor any more (bedroom 1) must not empty this
              if not np.isnan(L.T[i, nr:]).any() and (~np.isnan(L.T[i, :nr])).sum() >= nr - 1 and not np.isnan(L.out[i:i + HORIZON]).any()][:40]
    if not starts:
        print("  (no test period)")
    saved = (L.mode.copy(), L.sp.copy())
    try:
        def scenario(i, j_on):
            for t in range(i, i + HORIZON + 1):
                for j in range(nu):
                    L.mode[t, j] = MODES.index("heat") if j == j_on else MODES.index("off")
                    L.sp[t, j] = L.T[i, nr + j] + 4.0
            return rollout(L, i, unit_models, room_models, steps, linear=linear, leak=a.leak, wx=a.wx)[-1]
        off = np.array([scenario(i, -1) for i in starts]) if starts else None
        for j, u in enumerate(L.units if starts else []):
            on = np.array([scenario(i, j) for i in starts])
            d = np.nanmean(on - off, axis=0)
            print(f"  {u:12s} " + "  ".join(f"{L.rooms[k]} {d[k]:+.2f}" for k in range(nr)))
        # the leak: the air handler heating, each other unit left in heat far below its reading (idle) vs switched off
        ah = L.units.index("air_handler") if "air_handler" in L.units else -1
        for j, u in enumerate(L.units if starts and ah >= 0 else []):
            if j == ah:
                continue
            res = []
            for idle in (True, False):
                outs = []
                for i in starts:
                    for t in range(i, i + HORIZON + 1):
                        for q in range(nu):
                            if q == ah:
                                L.mode[t, q], L.sp[t, q] = MODES.index("heat"), L.T[i, nr + q] + 4.0
                            elif q == j and idle:
                                L.mode[t, q], L.sp[t, q] = MODES.index("heat"), L.T[i, nr + q] - 6.0
                            else:
                                L.mode[t, q], L.sp[t, q] = MODES.index("off"), np.nan
                    outs.append(rollout(L, i, unit_models, room_models, steps, linear=linear, leak=a.leak, wx=a.wx)[-1])
                res.append(np.array(outs))
            d = np.nanmean(res[0] - res[1], axis=0)
            print(f"  leak, air handler heating, {u} idle in heat vs off: " + "  ".join(f"{L.rooms[k]} {d[k]:+.2f}" for k in range(nr)))
    finally:
        L.mode, L.sp = saved

    if a.save:
        import pickle
        with open(a.save, "wb") as f:
            pickle.dump({"rooms": L.rooms, "units": L.units, "unit_models": unit_models, "room_models": room_models, "linear": linear, "leak": bool(a.leak), "wx": bool(a.wx),
                         "meta": {"trained_until": (L.t0 + timedelta(minutes=min(cut, L.n))).isoformat()}}, f)
        print("saved", a.save)


if __name__ == "__main__":
    main()
