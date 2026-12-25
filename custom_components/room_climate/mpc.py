"""The model-based controller in "would do" mode, next to today's controller, plus live tracking of how well the
model predicts. Pure Python (no Home Assistant imports): the integration feeds it every tick and runs the heavy parts
(planning, predicting) in an executor job.

Two things run on their own clocks:
- plan (every 5 min): optimizer.plan picks the mode and setpoints the model-based controller would use, with the same
  safety rules as today's controller (start from off only after the confirmation time, setpoints through
  core.stabilize). Nothing is sent; the decision is shown in the card and written to the minute log.
- track (every 10 min): start a prediction from the current readings and advance it minute by minute with what the
  units, the weather and the sun *actually* do, scoring it against the readings 30/60/120 min later, next to the
  "nothing changes" baseline. Replaying the real inputs (rather than assuming today's settings hold) keeps controller
  decisions out of the score: it measures the physics only. Cheap enough to run every tick.
"""
from __future__ import annotations

import time
from collections import deque
from datetime import datetime, timedelta

try:
    from . import core
    from . import joint
    from . import learned_observer
    from . import mlmodel
    from . import model as hm
    from . import observer
    from . import particles
    from . import openings
    from . import optimizer
except ImportError:  # offline
    import core  # type: ignore
    import joint  # type: ignore
    import learned_observer  # type: ignore
    import mlmodel  # type: ignore
    import model as hm  # type: ignore
    import observer  # type: ignore
    import particles  # type: ignore
    import openings  # type: ignore
    import optimizer  # type: ignore

HORIZONS_MIN = (30, 60, 120)
CUSUM_K = 0.5      # F: drift allowance per 2 h forecast before the learned model's monitor accumulates
CUSUM_H = 5.0      # F: accumulated drift that trips a rollback (e.g. ten forecasts 1 F further off than the gate measured)
WX_KEEP = timedelta(minutes=375)   # the learned model's history window (6 h) plus slack
SUNK = ("h", "e", "s", "w")
LMODES = ("heat", "cool", "dry", "fan_only", "off")   # learned.MODES
READY_TOL_F = 0.2   # F a room's score may trail 'nothing changes' by and still count as beating it (noise: sensors
#                     read to 0.1 F, and a room that hardly moves is hard to beat); absolute, so it can't excuse a room that moves


def along(now: datetime, current, points):
    """f(t): a forecast as a function of time. Starts at `current` (the observation now), then follows `points`
    ([(datetime, value)], e.g. hourly forecast values) by straight lines between them, holding the last one. Points at
    or before `now` are ignored, so a forecast hour that's already started doesn't override what's observed. With no
    future points (no forecast), it's `current` throughout. None values are skipped."""
    pts = sorted((t, v) for t, v in (points or []) if v is not None and t > now)
    if current is None and pts:
        current = pts[0][1]
    knots = [(now, current)] + pts

    def f(t):
        if current is None:
            return None
        if t <= knots[0][0] or len(knots) == 1:
            return knots[0][1]
        for (ta, va), (tb, vb) in zip(knots, knots[1:]):
            if t <= tb:
                frac = (t - ta).total_seconds() / max(1.0, (tb - ta).total_seconds())
                return va + (vb - va) * frac
        return knots[-1][1]
    return f


def as_h(sun) -> float:
    """The overhead sun index (0..1) of a sun vector (or a bare 0..1 value)."""
    return float(hm.as_sun(sun).get("h", 0.0)) if sun is not None else 0.0


def _seq(x, times):
    """Weather over the plan: a function of time (a forecast) or a constant (current conditions held)."""
    return [x(t) for t in times] if callable(x) else [x] * len(times)


class ShadowPlanner:
    def __init__(self, ps: optimizer.PlanSettings = None, plan_every_s: int = 300, track_every_s: int = 600,
                 keep_h: int = 24, confirm_plans: int = 1, correct: bool = False):
        self.model: hm.HouseModel = None
        self.ps = ps or optimizer.PlanSettings()
        self.plan_every, self.track_every = timedelta(seconds=plan_every_s), timedelta(seconds=track_every_s)
        self.keep = timedelta(hours=keep_h)
        self.points_keep = max(self.keep, timedelta(hours=72))  # the room chart's longest view
        self.house = core.HouseState()
        self.sent: dict = {}  # unit id -> (Command, when): what it would have sent
        self.decision: dict = {}  # unit id -> {"mode", "setpoint"}
        self.plan: optimizer.Plan = None
        self.plan_at: datetime = None
        self.plan_ms: float = None
        self.error: str = None
        self.next_plan: datetime = None
        self.projection: dict = None  # {"at", "temps": {room: [[iso, F]]}}: 2 h ahead if the units keep their settings
        self.next_track: datetime = None
        self.records: deque = deque()  # open predictions: {"t0", "t", "start", "temps", "running", "done"}
        self.errors: deque = deque()  # (t_eval, room, horizon_min, model_err, nochange_err)
        self.points: deque = deque()  # (t_eval, room, horizon_min, predicted F): for charts
        self.readings: dict = {}  # room -> deque[(t, F)]
        self.inlets: dict = {}  # unit id -> deque[(t, F)]: the unit's own (inlet) sensor, for the ML features
        # The learned house model (learned.py), when loaded: the joint planner predicts with it (setting model_predictor).
        self.learned = None
        self.learned_error: str = None   # why the last plan fell back to physics (None: it used the learned model, or none is loaded)
        self.learned_used: bool = False  # whether the last joint plan was made with the learned model
        self.runlog: dict = {}           # unit id -> deque[(t, 1/0)]: running, one per minute, last 75 min (its inputs)
        # The learned model's history window (learned.py wx): one entry a minute for WX_KEEP, per unit the command (mode
        # index, setpoint, fan auto), heating/cooling 1/0, input power (W) and compressor speed (Hz); outdoor; the sun h/e/s/w.
        self.wxlog: deque = deque()
        self.residual = None           # residual.Residual: the learned residual on the thermal model, when its file is loaded
        self.residual_on = False       # settings.residual_mode == "on" (the planner's physics rollouts get its drift)
        self.residual_now: dict = {}   # room -> F/h it adds now (shown whatever the mode)
        self.learned_prev = None       # the model before the current one: what a rollback goes back to
        self.monitor: dict = {}        # room -> [CUSUM up, CUSUM down] on the current model's 2 h errors (lobs scores)
        self.monitor_seen = None       # time of the last score the monitor has taken in
        self.rollbacks: list = []      # what the monitor did: [{"at", "room", "from", "to", "why"}], newest last
        self.lobs = learned_observer.LearnedObserver()   # the learned model's observer, in shadow (scores itself, never plans)
        self.run_changed: dict = {}      # unit id -> when it last started or stopped
        self.lagged: dict = {}  # unit id -> effective output now (model.step), followed from what the units really do
        self.masses: dict = {}  # room id -> its mass temperature now (rooms with a mass state), followed from readings
        self.comp: dict = {"h": 0.0}  # hours the shared compressor has been running (any unit running): for the start-up pulse
        self.targets: dict = {}  # unit id -> target last planned (with the outer loop)
        # Feedback on the model (observer.py): learned corrections the plans use. `correct` False: plans use the raw model.
        # Off by default (held back for now): plans use the model as fitted and switch modes as soon as another wins.
        self.correct = correct
        self.observer = observer.Observer(offsets_on=correct, effect_on=correct)
        self.confirm_plans = confirm_plans  # plans in a row that must prefer the other mode before the house switches
        self._switch_votes = 0
        # The ML correction (mlmodel.py): feature rows logged as predictions complete (out-of-sample: made by whatever
        # model was live), the daily-trained corrector, and its scores next to the physics model's.
        self.ml_rows: list = []  # [iso time, room, horizon, real change, features], until drained to the log
        self.corrector = None
        # The joint run/fan planner (joint.py), shadow only: what it would do if it ran the house, every 15 min, with its own
        # hypothetical house mode. Slow (pure-Python search), so it backs off if a plan takes too long.
        self.joint = joint.JointPlanner()
        # Planning over plausible houses (Settings.scenarios > 0): built from the model's fitted uncertainty and
        # disturbance (meta "uncertainty", "disturbance") when the setting is first on and after every new model; fed
        # every tick; None while off.
        self.scen = None
        self.scen_key = None
        self.scen_error = None
        self.joint_every = timedelta(minutes=15)
        self.next_joint: datetime = None
        self.jhouse = core.HouseState()
        self.jplan = None
        self.jplan_at: datetime = None
        self.jplan_ms: float = None
        self.auto_hvac = False
        self.jerror: str = None
        self.openings: list = []  # registers and doors as the owner reported them (set_openings)
        self.open_now = None
        self.open_conf = None
        self.room_unit: dict = {}
        self.opening_advice: dict = None  # advise_openings' last answer, and when
        self.opening_advice_at: datetime = None
        self.live_reason: str = None  # the joint planner's reason, while it is the one deciding (model_planner "joint")
        self.jflips: deque = deque()  # when the joint planner would have switched heat <-> cool
        self.jlast_mode: str = None
        self.ml_errors: deque = deque()  # (t_eval, room, horizon_min, corrected err, physics err)

    # --- registers and doors ---
    def set_openings(self, items: list, room_unit: dict, now=None, conf=None):
        """The registers and doors as the owner reported them (the integration calls this every tick), which unit serves each room,
        and how far to trust the reported states (`conf` = (floor, fresh, tau_h); openings.confidence): the model works with the
        expected opening, not the reported one."""
        self.openings, self.room_unit, self.open_now, self.open_conf = items or [], room_unit or {}, now, conf

    def corrections(self) -> dict:
        """The observer's corrections with the registers' effect folded into `effect_scale` (room -> {unit: multiplier})."""
        c = dict(self.observer.corrections())
        if self.residual_on and self.residual_now:
            off = dict(c.get("offsets") or {})
            for r, v in self.residual_now.items():
                off[r] = off.get(r, 0.0) + v
            c["offsets"] = off
        if not getattr(self, "openings", None) or self.model is None:
            return c
        mult = openings.register_multipliers(self.openings, self.room_unit, self.model.rooms, now=getattr(self, "open_now", None),
                                             conf=getattr(self, "open_conf", None))
        if mult:
            eff = {r: dict(v) for r, v in (c.get("effect_scale") or {}).items()}
            for rid, mval in mult.items():
                unit = self.room_unit.get(rid)
                eff.setdefault(rid, {})[unit] = eff.get(rid, {}).get(unit, 1.0) * mval
            c["effect_scale"] = eff
        return c

    def advise_openings(self, now, rooms, units, temps, actual, outdoor, sun_at, settings, ignore, fixed, min_gain: float = 0.03):
        """Which register positions would make the joint plan's next two hours cheapest: with the plan's run / fan / sleep
        pattern held, try each register's other positions (coordinate descent, two passes) and keep a change that cuts the cost by
        `min_gain`. {opening id: {"rec", "why", "match", "src": "model"}} for the registers, and None if there is nothing to advise on."""
        regs = [o for o in getattr(self, "openings", []) if o.get("kind") == "register" and o.get("room")
                and self.room_unit.get(o["room"]) and o["room"] in (self.model.rooms if self.model else {})]
        p = self.jplan
        if not regs or p is None or not p.pattern:
            return None
        mode, pattern = self.jhouse.mode, p.pattern
        if mode not in ("heat", "cool") or p.mode == "off":
            # Nothing is planned to run, so the registers would not matter: judge them for the plan "the units serving these
            # rooms run for the next hour and a half" in whichever mode is cheaper, which is what they matter for when heat is needed.
            costs = {md: v["cost"] for md, v in (p.by_mode or {}).items() if md in ("heat", "cool")}
            if not costs:
                return None
            mode = min(costs, key=costs.get)
            serving = {self.room_unit[o["room"]] for o in regs}
            pattern = {u: (["run1"] * 4 + ["off"] * 2) if u in serving else ["off"] * 6 for u in p.pattern}
        running = {u: bool(a.get("running")) for u, a in actual.items()}
        state = {o["id"]: (o.get("state") if o.get("state") in openings.REGISTER_GAIN else "open") for o in regs}

        def cost(st):
            mult = openings.register_multipliers(regs, self.room_unit, self.model.rooms, {k: v for k, v in st.items() if v != state[k]},
                                                 now=self.open_now or now, conf=self.open_conf)
            obs = self.observer.corrections()
            eff = {r: dict(v) for r, v in (obs.get("effect_scale") or {}).items()}
            for rid, mval in mult.items():
                eff.setdefault(rid, {})[self.room_unit[rid]] = eff.get(rid, {}).get(self.room_unit[rid], 1.0) * mval
            kw = {**obs, "effect_scale": eff}
            return self.joint.plan(self.model, rooms, units, temps, now, self.jhouse, running, outdoor, sun_at, settings,
                                   ignore=set(ignore), fixed=fixed, lagged=dict(self.lagged),
                                   fans={u: a.get("fan") for u, a in actual.items()}, masses=dict(self.masses),
                                   comp=dict(self.comp), fixed_pattern=pattern, fixed_mode=mode, **kw).cost
        now_cost = base = cost(state)
        if base <= 0:
            return None
        best = dict(state)
        for _ in range(2):
            changed = False
            for o in regs:
                for alt in openings.REGISTER_GAIN:
                    if alt == best[o["id"]]:
                        continue
                    trial = {**best, o["id"]: alt}
                    c = cost(trial)
                    if c < now_cost * (1 - min_gain):
                        best, now_cost, changed = trial, c, True
            if not changed:
                break
        out = {}
        for o in regs:
            rec = best[o["id"]]
            name = o.get("name", o["id"])
            if rec == state[o["id"]]:
                out[o["id"]] = {"rec": rec, "why": f"{name}: no change helps the next 2 h plan", "match": True, "src": "model"}
            else:
                sure = openings.confidence(o, self.open_now, self.open_conf or (0.5, 0.95, 24.0))
                out[o["id"]] = {"rec": rec, "match": False, "src": "model",
                                "why": f"model: {name} → {rec}; the next 2 h plan's cost {base:.0f} → {now_cost:.0f} ({100 * (1 - now_cost / base):.0f}% less)"
                                       + (f" (its reported state is only ~{100 * sure:.0f}% sure: check it)" if sure < 0.7 else "")}
        return out

    def set_learned(self, lm, keep_prev: bool = True):
        """A new learned model (or None: physics): the monitor and the observer's scores start afresh for it."""
        if keep_prev and self.learned is not None and lm is not self.learned:
            self.learned_prev = self.learned
        self.learned = lm
        self.monitor, self.monitor_seen = {}, None
        self.lobs.scores.clear(); self.lobs.forecasts.clear(); self.lobs.pending.clear()

    def _monitor(self, now: datetime, settings):
        """CUSUM per room on the learned model's 2 h forecast errors (the shadow observer scores raw forecasts every 30 min),
        measured against the bias the nightly gate found. A sustained drift swaps the model for the previous one, or for
        the thermal model when that was already tried."""
        lm = self.learned
        if lm is None:
            return
        gate = (getattr(lm, "meta", None) or {}).get("gate") or {}
        expect = gate.get("bias_120") or {}
        tripped = None
        for t, room, raw, _ in self.lobs.scores:
            if self.monitor_seen is not None and t <= self.monitor_seen:
                continue
            e = raw - float(expect.get(room, 0.0))
            up, dn = self.monitor.get(room, [0.0, 0.0])
            up, dn = max(0.0, up + e - CUSUM_K), max(0.0, dn - e - CUSUM_K)
            self.monitor[room] = [up, dn]
            if tripped is None and max(up, dn) > CUSUM_H:
                tripped = (room, "too warm" if up > dn else "too cold", round(max(up, dn), 2))
        if self.lobs.scores:
            self.monitor_seen = max(t for t, *_ in self.lobs.scores)
        if tripped is None or not getattr(settings, "learned_rollback", True):
            return
        room, how, s = tripped
        frm = (getattr(lm, "meta", None) or {}).get("exported")
        back = self.learned_prev if self.learned_prev is not None and self.learned_prev is not lm else None
        self.rollbacks = (self.rollbacks + [{"at": now.isoformat(), "room": room, "why": f"{room} predicted {how} (CUSUM {s} F)",
                                             "from": frm, "to": (getattr(back, "meta", None) or {}).get("exported") if back else "physics"}])[-10:]
        self.learned_prev = None
        self.set_learned(back, keep_prev=False)

    def _wx_entry_at(self, t: datetime):
        """The history entry at or just after t (within 3 min), None if the log doesn't reach it."""
        for e in self.wxlog:
            if e["t"] >= t:
                return e if (e["t"] - t).total_seconds() <= 180 else None
        return None

    def learned_plan_from(self, t: datetime, blocks: int):
        """The learned plan of the commands really sent from t: per 15-min block, per unit (mode index, setpoint, fan auto), each
        block's command as it stood 2 min in (as training reads it). None until the last block has started."""
        lm = self.learned
        if lm is None:
            return None
        rows = []
        for b in range(blocks):
            e = self._wx_entry_at(t + timedelta(minutes=15 * b + 2))
            if e is None:
                return None
            rows.append([(e[u][0], e[u][1], e[u][2]) if u in e else (4, None, 1.0) for u in lm.units])
        return rows

    def _learned_wx(self, now: datetime, T0: list, outdoor, sun_at) -> dict:
        """The learned model's wx inputs now (learned.LearnedHouse.wx_x): temperatures at each lag, the hourly history, the plan
        window's outdoor and sun per 15-min block."""
        lm = self.learned
        nr = len(lm.rooms)

        def back(d, minutes):  # the reading at (or just before) minutes ago; None if the buffer doesn't reach back that far
            if not d:
                return None
            target = now - timedelta(minutes=minutes)
            val = None
            for t, v in d:
                if t > target:
                    break
                val = v if target - t <= timedelta(minutes=10) else None
            return val
        lags = {}
        spec = lm.wx or {"lags": [], "hours": 0}   # a model without the history window still gets the plan's weather
        for g in sorted(set(spec["lags"]) | ({60, 180} if lm.wx else set())):
            row = [back(self.readings.get(r), g) for r in lm.rooms] + [back(self.inlets.get(u), g) for u in lm.units]
            lags[str(g)] = [None if v is None else float(v) for v in row]
        hours = []
        for q in range(spec["hours"]):
            lo, hi = now - timedelta(minutes=60 * (q + 1)), now - timedelta(minutes=60 * q)
            es = [e for e in self.wxlog if lo < e["t"] <= hi]
            mean = lambda xs: (sum(xs) / len(xs)) if xs else None
            h = {k: [] for k in ("heat", "cool", "power", "freq")}
            for u in lm.units:
                us = [e[u] for e in es if u in e]
                h["heat"].append(mean([x[3] for x in us])); h["cool"].append(mean([x[4] for x in us]))
                h["power"].append(mean([x[5] for x in us if x[5] is not None]))
                h["freq"].append(mean([x[6] for x in us if x[6] is not None]))
            h["out"] = mean([e["out"] for e in es if e["out"] is not None])
            h["sun"] = [mean([e["sun"][k] for e in es]) for k in range(len(SUNK))]
            hours.append(h)
        plan = []
        for b in range(lm.nb):
            pts = [now + timedelta(minutes=15 * b + m) for m in (2.5, 7.5, 12.5)]
            outs = [outdoor(t) if callable(outdoor) else outdoor for t in pts]
            outs = [float(o) for o in outs if o is not None]
            suns = [sun_at(t) if sun_at is not None else {} for t in pts]
            plan.append({"out": sum(outs) / len(outs) if outs else None,
                         "sun": [sum(float(sv.get(k, 0.0)) for sv in suns) / len(suns) for k in SUNK]})
        return {"lags": lags, "hours": hours, "plan": plan}

    def learned_state(self, now: datetime, temps: dict, actual: dict, outdoor=None, sun_at=None) -> dict:
        """The learned model's inputs now: every temperature now, 15 and 30 min ago (rooms, then the units' own readings, in
        its order), each unit's run fraction in the last four 15-min blocks, minutes since it last started or stopped, and
        whether it runs. A missing room is NaN; a missing past reading is the current one (no trend)."""
        lm = self.learned

        def at(d, minutes):
            if not d:
                return None
            target = now - timedelta(minutes=minutes)
            val = None
            for t, v in d:
                if t > target:
                    break
                val = v
            return val if val is not None else d[0][1]
        nan = float("nan")
        T0, T15, T30 = [], [], []
        for r in lm.rooms:
            v = temps.get(r)
            d = self.readings.get(r)
            T0.append(nan if v is None else float(v))
            T15.append(T0[-1] if v is None or at(d, 15) is None else float(at(d, 15)))
            T30.append(T0[-1] if v is None or at(d, 30) is None else float(at(d, 30)))
        room_mean = [x for x in T0 if x == x]
        room_mean = sum(room_mean) / len(room_mean) if room_mean else 65.0
        for u in lm.units:
            a = actual.get(u) or {}
            d = self.inlets.get(u)
            v = a.get("temp")
            v = float(v) if v is not None else room_mean
            T0.append(v)
            T15.append(float(at(d, 15)) if at(d, 15) is not None else v)
            T30.append(float(at(d, 30)) if at(d, 30) is not None else v)
        past = []
        for q in range(4):  # the blocks ending 45, 30, 15 and 0 min ago
            lo, hi = now - timedelta(minutes=60 - 15 * q), now - timedelta(minutes=45 - 15 * q)
            row = []
            for u in lm.units:
                xs = [v for t, v in self.runlog.get(u, ()) if lo < t <= hi]
                row.append(sum(xs) / len(xs) if xs else (1.0 if (actual.get(u) or {}).get("running") else 0.0))
            past.append(row)
        since = []
        for u in lm.units:
            ch = self.run_changed.get(u)
            since.append(240.0 if ch is None else min(240.0, (now - ch).total_seconds() / 60))
        running = [1.0 if (actual.get(u) or {}).get("running") else 0.0 for u in lm.units]
        st = {"T0": T0, "T15": T15, "T30": T30, "past_runs": past, "since": since, "running": running,
              "minute": now.hour * 60 + now.minute + now.second / 60}
        if outdoor is not None or sun_at is not None:
            wx = self._learned_wx(now, T0, outdoor, sun_at)
            st["outdoor"] = [p["out"] if p["out"] is not None else room_mean for p in wx["plan"]]
            st["sun"] = [1000.0 * p["sun"][0] for p in wx["plan"]]
            if lm.wx is not None:
                st["wx"] = wx
        elif lm.wx is not None:
            raise ValueError("this learned model needs the weather and the history window")
        return st

    def set_correct(self, on: bool):
        """Switch the observer's feedback on or off (a setting, so it can be tried and reverted without a restart)."""
        if bool(on) == self.correct:
            return
        self.correct = bool(on)
        self.observer.offsets_on = self.observer.effect_on = self.correct

    def set_model(self, m: hm.HouseModel):
        """Use a (re)fitted model. Accuracy history is kept: a nightly refit changes the model a little, has passed its
        own held-out check, and wiping the scores would knock any unit under model control back out every night."""
        self.model = m
        self.next_plan = None
        self.scen, self.scen_key = None, None

    # --- every tick (cheap) ---
    def observe(self, now: datetime, temps: dict, actual: dict = None, outdoor=None, sun: float = 0.0):
        """Remember readings (one per minute per room); start, advance and score predictions. actual: unit id ->
        {"mode", "setpoint" (F), "running"} as the units really are now."""
        for rid, v in temps.items():
            d = self.readings.setdefault(rid, deque())
            if not d or (now - d[-1][0]).total_seconds() >= 55:
                d.append((now, v))
            while d and now - d[0][0] > self.keep:
                d.popleft()
        for uid, a in (actual or {}).items():
            if a.get("temp") is not None:
                d = self.inlets.setdefault(uid, deque())
                if not d or (now - d[-1][0]).total_seconds() >= 55:
                    d.append((now, a["temp"]))
                while d and now - d[0][0] > WX_KEEP:   # the learned model's history window reads the units' own readings too
                    d.popleft()
        for uid, a in (actual or {}).items():
            on = 1.0 if a.get("running") else 0.0
            d = self.runlog.setdefault(uid, deque())
            if d and d[-1][1] != on:
                self.run_changed[uid] = now
            if not d or (now - d[-1][0]).total_seconds() >= 55:
                d.append((now, on))
            while d and now - d[0][0] > timedelta(minutes=75):
                d.popleft()
        if actual is not None and (not self.wxlog or (now - self.wxlog[-1]["t"]).total_seconds() >= 55):
            sv = sun if isinstance(sun, dict) else {"h": float(sun or 0.0)}
            e = {"t": now, "out": outdoor if isinstance(outdoor, (int, float)) else None, "sun": [sv.get(k, 0.0) for k in SUNK]}
            for uid, a in actual.items():
                md = a.get("mode")
                run = bool(a.get("running"))
                e[uid] = (LMODES.index(md) if md in LMODES else -1, a.get("setpoint"), 0.0 if a.get("fan") not in (None, "auto") else 1.0,
                          1.0 if run and md == "heat" else 0.0, 1.0 if run and md in ("cool", "dry") else 0.0, a.get("power"), a.get("freq"))
            self.wxlog.append(e)
            while self.wxlog and now - self.wxlog[0]["t"] > WX_KEEP:
                self.wxlog.popleft()
        if self.model is None or actual is None:
            return
        try:
            self._follow_mass(now, temps)
            self._follow_lag(now, temps, actual)
            self._follow_comp(now, actual)
            self._advance(now, temps, actual, outdoor, sun)
            if self.correct:
                self.observer.update(self.model, now, temps, actual, outdoor, sun, self.lagged, self.masses, self.comp)
            if self.scen is not None:
                try:
                    self.scen.observe(now, temps, {u: a.get("mode") or "off" for u, a in actual.items()},
                                      {u: a.get("setpoint") for u, a in actual.items()},
                                      {u: bool(a.get("running")) for u, a in actual.items()},
                                      {u: a.get("fan") for u, a in actual.items()},
                                      outdoor if isinstance(outdoor, (int, float)) else None, sun)
                except Exception as e:  # noqa: BLE001 - the scenarios are optional: say why, plan without them
                    self.scen_error = f"observe: {type(e).__name__}: {e}"
            if self.next_track is None or now >= self.next_track:
                self.next_track = now + self.track_every
                start = {r: temps[r] for r in self.model.rooms if temps.get(r) is not None}
                if start:
                    self.records.append({"t0": now, "t": now, "start": start, "temps": dict(start), "done": set(),
                                         "running": {u: bool(a.get("running")) for u, a in actual.items()},
                                         "lagged": dict(self.lagged), "masses": dict(self.masses),
                                         "comp": dict(self.comp), "ctx": self._ml_context(now, start, outdoor, sun),
                                         "acc": {"y": {}, "on": 0.0, "heat": 0.0, "o": 0.0, "s": 0.0, "min": 0.0}})
        except Exception as e:  # never let the model take the integration down; show it instead
            self.error = f"{type(e).__name__}: {e}"
        while self.records and now - self.records[0]["t0"] > timedelta(minutes=max(HORIZONS_MIN) + 10):
            self.records.popleft()
        while self.errors and now - self.errors[0][0] > self.keep:
            self.errors.popleft()
        while self.ml_errors and now - self.ml_errors[0][0] > self.keep:
            self.ml_errors.popleft()

    def _follow_mass(self, now, temps):
        """Each room's mass temperature now, driven by its readings (model.mass_step): the model's second state, which
        can't be measured, follows from the room's history. Starts at the reading; after a restart it takes a few of
        its time constants to settle (until then a room's mass sits nearer its air than it really is)."""
        last = getattr(self, "_mass_at", None)
        dt_h = 0.0 if last is None else max(0.0, min(0.5, (now - last).total_seconds() / 3600))
        self._mass_at = now
        for rid, r in self.model.rooms.items():
            if not r.mass_k:
                self.masses.pop(rid, None)
                continue
            t = temps.get(rid)
            if t is not None:
                self.masses[rid] = hm.mass_step(r, self.masses.get(rid), t, dt_h)

    def _ml_context(self, now, start, outdoor, sun):
        """What the ML features need at the origin of a prediction: each room's readings 10 and 30 min ago, its two
        strongest-coupled neighbours' difference from it, the outdoor temperature, the sun, the time of day, how long the
        compressor has run."""
        def back(rid, minutes):
            d = self.readings.get(rid)
            if not d:
                return None
            target = now - timedelta(minutes=minutes)
            val = None
            for t, v in d:
                if t > target:
                    break
                val = v
            return val
        rooms = {}
        for rid, T0 in start.items():
            t10, t30 = back(rid, 10), back(rid, 30)
            if t10 is None or t30 is None:
                continue
            nb = [start[j] - T0 for j in mlmodel.neighbours(self.model, rid) if j in start]
            own = mlmodel.own_unit(self.model, rid)
            d = self.inlets.get(own) if own else None
            u0 = d[-1][1] if d else None
            u10 = None
            for t, v in (d or ()):
                if t > now - timedelta(minutes=10):
                    break
                u10 = v
            gap = (u0 - T0) if u0 is not None else 0.0
            d10 = (u0 - u10) if (u0 is not None and u10 is not None) else 0.0
            rm = (openings.register_multipliers(self.openings, self.room_unit, self.model.rooms, now=self.open_now, conf=self.open_conf)
                  .get(rid, 1.0) if self.openings else 1.0)
            rooms[rid] = (t10, t30, (nb + [0.0, 0.0])[:2], gap, d10, rm,
                          openings.door_level(self.openings, rid, self.open_now, self.open_conf))
        return {"rooms": rooms, "out0": outdoor if outdoor is not None else None, "sun0": as_h(sun),
                "hour": now.hour + now.minute / 60, "t_on0": self.comp.get("h", 0.0) * 60}

    def _ml_log(self, rec, rid, h, pred, real, now):
        """A prediction just completed: log its features and the real change, and score the ML-corrected prediction."""
        ctx, acc = rec.get("ctx"), rec.get("acc")
        if not ctx or not acc or rid not in ctx["rooms"] or acc["min"] <= 0 or ctx["out0"] is None:
            return
        T0 = rec["start"][rid]
        t10, t30, nb, gap, d10, rmult, dlvl = ctx["rooms"][rid]
        own = mlmodel.own_unit(self.model, rid)
        ym = {u: v / acc["min"] for u, v in acc["y"].items()}
        f = mlmodel.make_features(pred - T0, T0, ctx["out0"], acc["o"] / acc["min"], t10, t30, nb[0], nb[1],
                                  ym.get(own, 0.0) if own else 0.0, sum(v for u, v in ym.items() if u != own),
                                  acc["on"] / acc["min"], ctx["t_on0"], acc["heat"] / acc["min"], acc["s"] / acc["min"],
                                  ctx["sun0"], ctx["hour"], gap, d10, rmult, dlvl)
        f = [round(x, 4) for x in f]
        self.ml_rows.append([now.isoformat(), rid, h, round(real - T0, 4), f])
        if self.corrector is not None:
            corr = pred + self.corrector.correct(rid, h, f)
            self.ml_errors.append((now, rid, h, corr - real, pred - real))
        if len(self.ml_rows) > 50000:  # nobody is draining them: keep the newest
            del self.ml_rows[:10000]

    def drain_ml_rows(self) -> list:
        out, self.ml_rows = self.ml_rows, []
        return out

    def set_corrector(self, c):
        self.corrector = c

    def _follow_comp(self, now, actual):
        """How long the shared compressor has been running: any unit running counts."""
        last = getattr(self, "_comp_at", None)
        dt_h = 0.0 if last is None else max(0.0, min(0.5, (now - last).total_seconds() / 3600))
        self._comp_at = now
        self.comp["h"] = self.comp.get("h", 0.0) + dt_h if any(a.get("running") for a in actual.values()) else 0.0
        # hours since each unit last ran (for an after-run leak, model.RoomModel.leak_after); unknown until it has run
        prev = self.comp.get("since") or {}
        self.comp["since"] = {u: (0.0 if a.get("running") else (None if prev.get(u) is None else prev[u] + dt_h))
                              for u, a in actual.items()}

    def _follow_lag(self, now, temps, actual):
        """Each unit's effective output now: its estimated output (running or not, and how hard from its setpoint gap)
        through its learned lag, so a plan made just after a unit stops knows the room will coast on."""
        last = getattr(self, "_lag_at", None)
        dt_h = 0.0 if last is None else max(0.0, min(0.5, (now - last).total_seconds() / 3600))
        self._lag_at = now
        for uid, u in self.model.units.items():
            a = actual.get(uid) or {}
            mode = a.get("mode")
            y = 0.0
            if a.get("running") and mode in ("heat", "cool"):
                rd, sp = hm.unit_reading(self.model, uid, temps), a.get("setpoint")
                y = 1.0
                if rd is not None and sp is not None:
                    err = (sp - rd) if mode == "heat" else (rd - sp)
                    y = max(u.ymin, min(1.0, u.k0 + u.k1 * err))
                y = (y if mode == "heat" else -y) * hm.fan_factor(u, a.get("fan"))
            self.lagged[uid] = hm.lag(u, self.lagged.get(uid, y), y, dt_h)

    def _advance(self, now, temps, actual, outdoor, sun):
        modes = {u: (a.get("mode") if a.get("mode") in ("heat", "cool") else "off") for u, a in actual.items()}
        sps = {u: a.get("setpoint") for u, a in actual.items()}
        # Whether each compressor ran is replayed too, not re-simulated: with units that cycle, a hair of temperature
        # error would otherwise shift every simulated start and stop and swamp the score.
        ran = {u: bool(a.get("running")) for u, a in actual.items()}
        fans = {u: a.get("fan") for u, a in actual.items()}
        for rec in self.records:
            if len(rec["done"]) == len(HORIZONS_MIN):
                continue
            dt = (now - rec["t"]).total_seconds() / 3600
            n = max(1, int(dt * 60 / 2 + 0.999))  # steps of at most 2 min (ticks can be sparse)
            acc = rec.get("acc")
            for _ in range(n if dt > 0 else 0):
                rec["temps"], rec["running"], y = hm.step(self.model, rec["temps"], outdoor, sun, modes, sps,
                                                          ran, dt / n, rec.setdefault("lagged", {}), hold=True,
                                                          fans=fans, masses=rec.setdefault("masses", {}),
                                                          comp=rec.setdefault("comp", {"h": 0.0}))
                if acc is not None:  # what the ML features need: the units' outputs, the compressor, the sun over the horizon
                    mn = dt * 60 / n
                    for u, v in y.items():
                        acc["y"][u] = acc["y"].get(u, 0.0) + v * mn
                    acc["on"] += mn if any(ran.values()) else 0.0
                    acc["heat"] += mn if any(md == "heat" for md in modes.values()) else 0.0
                    acc["o"] += (outdoor if outdoor is not None else 0.0) * mn
                    acc["s"] += as_h(sun) * mn
                    acc["min"] += mn
            rec["t"] = now
            age = (now - rec["t0"]).total_seconds() / 60
            for h in HORIZONS_MIN:
                if h in rec["done"] or age < h:
                    continue
                rec["done"].add(h)
                for rid, pred in rec["temps"].items():
                    real = temps.get(rid)
                    if real is None or rid not in rec["start"]:
                        continue
                    self.errors.append((now, rid, h, pred - real, rec["start"][rid] - real))
                    self.points.append((now, rid, h, round(pred, 2)))
                    self._ml_log(rec, rid, h, pred, real, now)
        while self.points and now - self.points[0][0] > self.points_keep:
            self.points.popleft()

    def due(self, now: datetime) -> bool:
        return self.model is not None and (self.next_plan is None or now >= self.next_plan)

    # --- heavy part (executor) ---
    def run(self, now: datetime, rooms: list, units: list, temps: dict, actual: dict, outdoor, sun_at,
            settings: core.Settings, ignore=(), fixed=None, drives=None):
        """Plan, if due. actual: unit id -> {"mode", "setpoint" (F), "running"}; outdoor: F now, or outdoor(datetime) ->
        F from a forecast; sun_at(datetime) -> sun vector (model.sun_vector) or 0..1; fixed: unit id -> (mode, setpoint) for units on their own
        thermostats (planned around, not for); drives: unit id -> core.DriveState, the outer loops as they are now."""
        if self.model is None or not (self.next_plan is None or now >= self.next_plan):
            return
        self.next_plan = now + self.plan_every
        core.apply_fan_priors(self.model, settings)
        core.apply_leak_scale(self.model, settings)
        mode_r = getattr(settings, "residual_mode", "shadow")
        self.residual_on = mode_r == "on" and self.residual is not None
        if self.residual is not None and mode_r != "off":
            try:
                self.residual_now = self.residual.offsets(now, temps, self.readings, outdoor, sun_at)
            except Exception:  # noqa: BLE001 - never stop a plan for it
                self.residual_now = {}
        else:
            self.residual_now = {}
        try:
            self._plan(now, rooms, units, temps, actual, outdoor, sun_at, settings, ignore, fixed or {}, drives or {},
                       decide=settings.model_planner != "joint")
            self._project(now, temps, actual, outdoor, sun_at)
            self.error = None
        except Exception as e:  # never let the model take the integration down; show it instead
            self.error = f"{type(e).__name__}: {e}"
        live = settings.model_planner == "joint"
        if (settings.joint_shadow or live) and (live or self.next_joint is None or now >= self.next_joint):
            slow = self.jplan_ms is not None and self.jplan_ms > 120_000  # a plan over 2 min: try less often
            self.next_joint = now + (self.plan_every if live else self.joint_every) * (4 if slow else 1)
            try:
                self._joint_plan(now, rooms, units, temps, actual, outdoor, sun_at, settings, ignore, fixed or {}, live)
                self.jerror = None
            except Exception as e:
                self.jerror = f"{type(e).__name__}: {e}"
        if self.learned is not None:   # the learned model's observer, in shadow: it learns and scores itself, plans never see it
            try:
                ls = self.learned_state(now, temps, actual, outdoor, sun_at)
                self.lobs.tick(now, self.learned, ls, self.learned_plan_from, {r: temps.get(r) for r in self.learned.rooms})
                self._monitor(now, settings)
            except Exception as e:  # noqa: BLE001
                self.lobs.error = f"{type(e).__name__}: {e}"

    def _scenarios(self, settings):
        """The plausible houses to plan over (Settings.scenarios), or None: off, or the model has no fitted uncertainty
        yet (a model from before v0.48 plans as before until the next nightly fit)."""
        k = int(getattr(settings, "scenarios", 0) or 0)
        unc = (self.model.meta or {}).get("uncertainty") if self.model is not None else None
        if k <= 0 or not unc:
            self.scen, self.scen_key = None, None
            return None
        key = (k, float(settings.scenario_inflate))
        if self.scen is None or self.scen_key != key:
            try:
                dists = {r: particles.Dist.from_dict(v) for r, v in ((self.model.meta or {}).get("disturbance") or {}).items()}
                self.scen = particles.ScenarioSource(self.model, k=k, inflate=key[1], dists=dists)
                self.scen_key, self.scen_error = key, None
            except Exception as e:  # noqa: BLE001
                self.scen, self.scen_key, self.scen_error = None, None, f"build: {type(e).__name__}: {e}"
                return None
        try:
            return self.scen.scenarios()
        except Exception as e:  # noqa: BLE001
            self.scen_error = f"draw: {type(e).__name__}: {e}"
            return None

    def _joint_plan(self, now, rooms, units, temps, actual, outdoor, sun_at, settings, ignore, fixed, live=False):
        """What the joint planner would do now, with its own house mode. Shadow: never sent anywhere. `live`
        (model_planner "joint"): it becomes the model's decision for the units under model control."""
        t0 = time.perf_counter()
        js = self.joint.js  # the cycling costs are settings, so they can be tuned without a deploy
        js.unit_start_cost, js.compressor_start_cost = settings.joint_unit_start_cost, settings.joint_compressor_start_cost
        js.hold_class_cost, js.hold_detail_cost = settings.joint_hold_class_cost, settings.joint_hold_detail_cost
        js.wake_start_prob = getattr(settings, "joint_wake_start_prob", 0.0)
        js.energy_cost = getattr(settings, "joint_energy_cost", js.energy_cost)
        js.block_min = core.block_minutes(getattr(settings, "joint_block_min", ""), joint.JointSettings.block_min)
        js.sp_levels = core.float_list(getattr(settings, "joint_sp_levels", ""), joint.JointSettings.sp_levels)
        js.setpoint_actuator = settings.setpoint_actuator
        js.tail_min = getattr(settings, "joint_tail_min", 0)
        js.tail_policy = getattr(settings, "joint_tail_policy", "target")
        js.commit_cost = getattr(settings, "joint_commit_cost", 0.0)
        self.auto_hvac = settings.auto_hvac
        running = {u: bool(a.get("running")) for u, a in actual.items()}
        kw = dict(ignore=set(ignore), fixed=fixed, lagged=dict(self.lagged), fans={u: a.get("fan") for u, a in actual.items()},
                  masses=dict(self.masses), comp=dict(self.comp), **self.corrections())
        p, self.learned_used = None, False
        if getattr(settings, "model_predictor", "learned") == "learned" and self.learned is not None:
            prev = self.joint.prev
            try:
                lst = self.learned_state(now, temps, actual, outdoor, sun_at)
                p = self.joint.plan(self.model, rooms, units, temps, now, self.jhouse, running, outdoor, sun_at, settings,
                                    learned=(self.learned, lst), unit_temps={u: a.get("temp") for u, a in actual.items()}, **kw)
                self.learned_used, self.learned_error = True, None
            except Exception as e:  # noqa: BLE001 - the physics model plans instead; say why
                self.learned_error = f"{type(e).__name__}: {e}"
                self.joint.prev = prev
        elif self.learned is None:
            self.learned_error = None
        if p is None:
            scen = self._scenarios(settings)
            js.risk_weight = settings.scenario_risk if scen else 0.0
            p = self.joint.plan(self.model, rooms, units, temps, now, self.jhouse, running, outdoor, sun_at, settings,
                                **({"scenarios": scen} if scen else {}), **kw)
        mode = self.jhouse.mode
        from_off = mode not in ("heat", "cool")
        forced = next((f[0] for f in fixed.values() if f[0] in ("heat", "cool")), None)
        if from_off and forced:
            # A unit on its own thermostat already sets the shared mode, and the planner had no "off" to compare
            # with (after a restart this raised KeyError 'off' and left every unit uncontrolled).
            self.jhouse = core.HouseState(forced, now)
        elif from_off:
            want = p.mode if p.mode != "off" else "heat"
            off_cost = p.by_mode.get("off", {}).get("cost", p.cost)
            benefit = 0.0 if p.mode == "off" else off_cost - p.cost
            self.jhouse, _ = core.choose_mode(benefit if want == "heat" else 0.0, benefit if want == "cool" else 0.0,
                                              self.jhouse, now, settings)
        elif p.mode != mode:
            self.jhouse = core.HouseState(p.mode, now)
        new = self.jhouse.mode
        if new in ("heat", "cool"):
            if self.jlast_mode in ("heat", "cool") and new != self.jlast_mode:
                self.jflips.append(now)
            self.jlast_mode = new
        while self.jflips and now - self.jflips[0] > self.keep:
            self.jflips.popleft()
        self.jplan, self.jplan_at = p, now
        self.jplan_ms = round((time.perf_counter() - t0) * 1000, 1)
        if live:
            self._joint_decide(p, units, fixed, from_off)
        try:  # which register positions would make this plan cheaper
            adv = self.advise_openings(now, rooms, units, temps, actual, outdoor, sun_at, settings, ignore, fixed)
            if adv is not None:
                self.opening_advice, self.opening_advice_at = adv, now
        except Exception as e:  # noqa: BLE001 - advice must never break planning
            self.jerror = f"advice: {type(e).__name__}: {e}"

    def _joint_decide(self, p, units, fixed, from_off):
        """The joint plan as the model's decision (same shape the integration reads), as sim/joint_ctl.py does it."""
        self.house = self.jhouse
        mode = self.jhouse.mode
        setpoints, fans, sleep = p.setpoints, p.fans, p.sleep
        if mode in ("heat", "cool") and (from_off or p.mode != mode):
            # not (yet) the plan's own mode: its setpoints for the mode the house is in, nothing fancier
            setpoints, fans, sleep = p.by_mode.get(mode, {}).get("setpoints", {}), {}, {}
        self.decision = {}
        for u in units:
            if u.id in fixed:
                self.decision[u.id] = {"mode": "thermostat", "setpoint": None}
            elif mode not in ("heat", "cool"):
                self.decision[u.id] = {"mode": "off", "setpoint": None}
            elif sleep.get(u.id):
                self.decision[u.id] = {"mode": "off", "setpoint": None, "sleep": True}
            else:
                lab = (p.pattern.get(u.id) or ["off"])[0]
                auto = self.auto_hvac and lab.startswith("sp@") and not (from_off or p.mode != mode)
                self.decision[u.id] = {"mode": mode, "setpoint": setpoints.get(u.id), "fan": fans.get(u.id),
                                       "run": lab.startswith(("run", "sp@")), "hvac": "auto" if auto else None}
        self.live_reason = f"joint{' (learned)' if self.learned_used else ''}: {p.reason}"

    def _project(self, now, temps, actual, outdoor, sun_at, horizon_min=120, step_min=10):
        """What the model expects over the next 2 h if every unit keeps its current mode and setpoint."""
        start = {r: temps[r] for r in self.model.rooms if temps.get(r) is not None}
        n = horizon_min // step_min
        times = [now + timedelta(minutes=step_min * (k + 1)) for k in range(n)]
        modes = {u: (a.get("mode") if a.get("mode") in ("heat", "cool") else "off") for u, a in actual.items()}
        traj, _, _ = hm.rollout(self.model, dict(start), modes, {u: a.get("setpoint") for u, a in actual.items()},
                                {u: bool(a.get("running")) for u, a in actual.items()}, _seq(outdoor, times),
                                [sun_at(t) for t in times], step_min / 60, substeps=2, lagged=dict(self.lagged),
                                fans={u: a.get("fan") for u, a in actual.items()}, masses=dict(self.masses),
                                comp=dict(self.comp), **self.corrections())
        self.projection = {"at": now.isoformat(), "temps": {
            r: [[t.isoformat(), round(step[r], 2)] for t, step in zip(times, traj)] for r in start}}

    def _plan(self, now, rooms, units, temps, actual, outdoor, sun_at, settings, ignore, fixed, drives, decide=True):
        """The optimizer's plan. `decide` False (the joint planner is the one deciding): the plan is kept for the readiness check and
        the Model page, but the house mode and the units' decision are left alone: writing them here for a few seconds each plan
        made the integration's ticks command the optimizer's setpoints between the joint planner's (the units short-cycled)."""
        ps = self.ps
        n = int(round(ps.horizon_h * 60 / ps.step_min))
        times = [now + timedelta(minutes=ps.step_min * k) for k in range(n)]
        running = {u: bool(a.get("running")) for u, a in actual.items()}
        if settings.drive:  # what's planned is each unit's target; moving it is what the change cost charges
            now_sp = {u.id: self.targets.get(u.id) for u in units}
        else:
            now_sp = {u.id: (self.sent[u.id][0].setpoint if u.id in self.sent else actual.get(u.id, {}).get("setpoint"))
                      for u in units}
        t0 = time.perf_counter()
        p = optimizer.plan(self.model, rooms, units, temps, now, self.house, now_sp, running, _seq(outdoor, times),
                           [sun_at(t) for t in times], settings, ps, ignore=set(ignore), fixed=fixed,
                           drives=drives if settings.drive else None, lagged=dict(self.lagged),
                           fans={u: a.get("fan") for u, a in actual.items()}, masses=dict(self.masses),
                           comp=dict(self.comp), **self.corrections())
        if not decide:
            self.plan, self.plan_at = p, now
            self.plan_ms = round((time.perf_counter() - t0) * 1000, 1)
            return
        setpoints, first = p.setpoints, p.first
        forced = next((f[0] for f in fixed.values() if f[0] in ("heat", "cool")), None)
        if forced and self.house.mode != forced:
            self.house = core.HouseState(forced, now)  # a unit on its own thermostat sets the shared mode
        elif self.house.mode not in ("heat", "cool"):
            # Starting from off: the "demand" is how much better the best mode is than staying off; same start
            # threshold and confirmation time as today's controller.
            want = p.mode if p.mode != "off" else "heat"
            benefit = 0.0 if p.mode == "off" else p.by_mode.get("off", {}).get("cost", p.cost) - p.cost
            self.house, _ = core.choose_mode(benefit if want == "heat" else 0.0, benefit if want == "cool" else 0.0,
                                             self.house, now, settings)
            setpoints = p.by_mode.get(self.house.mode, {}).get("setpoints", {})
            first = p.by_mode.get(self.house.mode, {}).get("first", {})
        elif p.mode != self.house.mode:
            # Switching heat <-> cool takes the other mode winning several plans in a row (on top of the planner's own
            # margin and dwell): one plan's blip, e.g. a room's jump the model didn't foresee, doesn't flip the house.
            self._switch_votes += 1
            if self._switch_votes >= self.confirm_plans:
                self.house = core.HouseState(p.mode, now)
                self._switch_votes = 0
            elif self.house.mode in p.by_mode:
                setpoints, first = p.by_mode[self.house.mode]["setpoints"], p.by_mode[self.house.mode]["first"]
        else:
            self._switch_votes = 0
        self.decision = {}
        for u in units:
            if u.id in fixed:
                self.decision[u.id] = {"mode": "thermostat", "setpoint": None}
                continue
            sp = setpoints.get(u.id)
            if self.house.mode not in ("heat", "cool"):
                self.decision[u.id] = {"mode": "off", "setpoint": None}
                continue
            if settings.drive:
                # The plan is a target; the integration's outer loop turns it into setpoints. Shown: the setpoint it
                # would send first.
                self.targets[u.id] = sp
                self.decision[u.id] = {"mode": self.house.mode, "target": sp, "setpoint": (first or {}).get(u.id)}
                continue
            cmd = core.Command(self.house.mode, sp, p.reason, True, sp)
            cmd, changed = core.stabilize(cmd, self.sent.get(u.id), now, settings)
            if changed and cmd.setpoint is not None:
                self.sent[u.id] = (cmd, now)
            self.decision[u.id] = {"mode": cmd.mode, "setpoint": cmd.setpoint}
        self.plan, self.plan_at = p, now
        self.plan_ms = round((time.perf_counter() - t0) * 1000, 1)

    def readiness(self, now: datetime, rooms_needed, strict: bool = True, min_n: int = 36, skip_fit: bool = False, skip_rooms=()):
        """(ready to control units?, reasons it isn't). Strict, for handing a unit over: a usable fit, a fresh plan,
        and for every room it scores, 60- and 120-min predictions (at least `min_n` each, about 6 h) beating "nothing
        changes" (to within READY_TOL_F). Not strict, for staying in control: 10% slack on top and fewer scores, so it doesn't
        flap."""
        why = []
        m = self.model
        if m is None:
            return False, ["no model yet"]
        if not (m.meta or {}).get("usable") and not skip_fit:
            why.append("the latest fit doesn't beat 'nothing changes' on held-out data")
        if self.error:
            why.append(f"planner error: {self.error}")
        if self.plan_at is None or now - self.plan_at > timedelta(minutes=15):
            why.append("no fresh plan")
        acc = self.accuracy()
        slack, need = (1.0, min_n) if strict else (1.1, max(1, min_n // 3))
        for rid in sorted(set(rooms_needed) - set(skip_rooms)):
            for h in ("60", "120"):
                v = acc.get(rid, {}).get(h)
                if not v or v["n"] < need:
                    why.append(f"{rid}: {0 if not v else v['n']}/{need} {h}-min predictions scored so far")
                elif v["rmse"] >= v["base_rmse"] * slack + READY_TOL_F:
                    why.append(f"{rid}: {h}-min predictions off by {v['rmse']}°, no better than 'nothing changes' "
                               f"({v['base_rmse']}°)")
        return not why, why

    # --- surviving restarts ---
    def to_state(self) -> dict:
        """The scores, chart points and recent readings, JSON-ready. Predictions still in progress are left out: after
        a restart they'd be advanced across the gap without the real inputs, so scoring them wouldn't be fair."""
        iso = lambda t: t.isoformat()
        return {"version": 1,
                "errors": [[iso(t), r, h, round(e, 3), round(b, 3)] for t, r, h, e, b in self.errors],
                "points": [[iso(t), r, h, v] for t, r, h, v in self.points],
                "readings": {r: [[iso(t), v] for t, v in d] for r, d in self.readings.items()},
                "observer": self.observer.to_state(),
                "learned_observer": self.lobs.to_state(),
                "rollbacks": self.rollbacks,
                "wxlog": [{**e, "t": iso(e["t"])} for e in self.wxlog],
                "inlets": {u: [[iso(t), v] for t, v in d] for u, d in self.inlets.items()},
                "ml_errors": [[iso(t), r, h, round(e, 3), round(p, 3)] for t, r, h, e, p in self.ml_errors]}

    def load_state(self, d: dict, now: datetime):
        """Restore what to_state saved, dropping anything older than the windows it's kept for."""
        if not d or d.get("version") != 1:
            return
        p = datetime.fromisoformat
        keep_since, chart_since = now - self.keep, now - self.points_keep
        self.errors = deque((p(t), r, h, e, b) for t, r, h, e, b in d.get("errors", []) if p(t) >= keep_since)
        self.points = deque((p(t), r, h, v) for t, r, h, v in d.get("points", []) if p(t) >= chart_since)
        self.readings = {r: deque((p(t), v) for t, v in pts if p(t) >= keep_since) for r, pts in d.get("readings", {}).items()}
        self.observer.load_state(d.get("observer"))
        self.lobs.load_state(d.get("learned_observer"))
        self.rollbacks = list(d.get("rollbacks") or [])[-10:]
        wx_since = now - WX_KEEP
        self.wxlog = deque({**e, "t": p(e["t"]), **{k: tuple(v) for k, v in e.items() if isinstance(v, list) and k != "sun"}}
                           for e in d.get("wxlog", []) if p(e["t"]) >= wx_since)
        self.inlets = {u: deque((p(t), v) for t, v in pts if p(t) >= wx_since) for u, pts in d.get("inlets", {}).items()}
        self.ml_errors = deque((p(t), r, h, e, b) for t, r, h, e, b in d.get("ml_errors", []) if p(t) >= keep_since)

    # --- reporting ---
    def joint_fields(self) -> dict:
        p = self.jplan
        if p is None:
            return None
        return {"house": self.jhouse.mode, "cost": round(p.cost, 3), "comfort": p.comfort, "fans": p.fans,
                "run": {u: (v[0] if v else "off") for u, v in p.pattern.items()},
                "next": {u: (v[1] if len(v) > 1 else v[0]) for u, v in p.pattern.items() if v}}

    def log_fields(self) -> dict:
        if self.plan is None:
            return None
        return {"joint": self.joint_fields(), "house": self.house.mode, "units": self.decision, "cost": round(self.plan.cost, 3),
                "comfort": self.plan.comfort, "costs": {k: v["cost"] for k, v in self.plan.by_mode.items()}}

    def accuracy(self) -> dict:
        out = {}
        for _, rid, h, e, b in self.errors:
            out.setdefault(rid, {}).setdefault(str(h), []).append((e, b))
        res = {}
        for rid, by in out.items():
            res[rid] = {}
            for h, pairs in by.items():
                n = len(pairs)
                res[rid][h] = {"n": n, "rmse": round((sum(e * e for e, _ in pairs) / n) ** 0.5, 2),
                               "bias": round(sum(e for e, _ in pairs) / n, 2),
                               "base_rmse": round((sum(b * b for _, b in pairs) / n) ** 0.5, 2)}
        mlp = {}
        for _, rid, h, e, p in self.ml_errors:  # the ML-corrected prediction on the same scale, where there is one
            mlp.setdefault((rid, str(h)), []).append((e, p))
        for (rid, h), pairs in mlp.items():
            if rid in res and h in res[rid]:
                n = len(pairs)
                res[rid][h]["ml_rmse"] = round((sum(e * e for e, _ in pairs) / n) ** 0.5, 2)
                res[rid][h]["ml_n"] = n
        return res

    def history(self, now: datetime, hours: float = 6) -> dict:
        """Per room: readings (every ~5 min); for moments in the past, what the model said 1 h and 2 h before, replaying
        what the units actually did; and the plan's trajectory ahead. [iso time, F] pairs."""
        since = now - timedelta(hours=hours)
        out = {}
        for rid, d in self.readings.items():
            pts, last = [], None
            for t, v in d:
                if t >= since and (last is None or (t - last).total_seconds() >= 290):
                    pts.append([t.isoformat(), v])
                    last = t
            out[rid] = {"actual": pts, "pred60": [], "pred120": []}
        for t, rid, h, v in self.points:
            key = {60: "pred60", 120: "pred120"}.get(h)
            if key and t >= since and rid in out:
                out[rid][key].append([t.isoformat(), v])
        if self.plan is not None:
            for rid, traj in self.plan.predicted.items():
                if rid in out:
                    out[rid]["plan"] = [[(self.plan_at + timedelta(minutes=self.ps.step_min * (k + 1))).isoformat(), v]
                                        for k, v in enumerate(traj)]
        return out

    def debug(self, now: datetime) -> dict:
        p = self.plan
        return {
            "error": self.error,
            "house": self.house.mode,
            "since": self.house.since.isoformat() if self.house.since else None,
            "pending": self.house.pending,
            "plan": None if p is None else {
                "at": self.plan_at.isoformat(), "ms": self.plan_ms, "mode": p.mode, "reason": p.reason,
                "cost": round(p.cost, 3), "by_mode": p.by_mode, "setpoints": p.setpoints, "later": p.later,
                "step_min": self.ps.step_min},
            "decision": self.decision,
            "joint": None if self.jplan is None else {
                "at": self.jplan_at.isoformat(), "ms": self.jplan_ms, "house": self.jhouse.mode, "mode": self.jplan.mode,
                "reason": self.jplan.reason, "cost": round(self.jplan.cost, 3), "pattern": self.jplan.pattern,
                "fans": self.jplan.fans, "flips_24h": len(self.jflips), "error": self.jerror,
                "scenarios": ({"k": self.scen.k, "disturbance": self.scen.summary()} if self.scen is not None else None),
                "scenario_error": self.scen_error},
            "learned": {"loaded": self.learned is not None, "used": self.learned_used, "error": self.learned_error,
                        "meta": getattr(self.learned, "meta", None), "observer": self.lobs.debug(),
                        "previous": (getattr(self.learned_prev, "meta", None) or {}).get("exported"),
                        "residual": {"loaded": self.residual is not None, "used": self.residual_on,
                                     "meta": getattr(self.residual, "meta", None),
                                     "f_per_h": {r: round(v, 3) for r, v in self.residual_now.items()}},
                        "monitor": {r: [round(a, 2), round(b, 2)] for r, (a, b) in self.monitor.items()},
                        "rollbacks": self.rollbacks},
            "observer": self.observer.to_state(),
            "ml": {"corrector": self.corrector is not None, "rows_waiting": len(self.ml_rows),
                   "enabled": {k: v for k, v in (self.corrector.enabled.items() if self.corrector else [])}},
            "projection": self.projection,
            "accuracy": self.accuracy(),
            "history": self.history(now),
            "horizons": list(HORIZONS_MIN),
        }


# --- history for the Model page's charts (pure, so they're testable offline) ---
def compact(row: dict) -> dict:
    """The bits of a minute-log row the charts need: room temps/targets/priorities; per unit its real mode and setpoint,
    what today's controller commanded and what the model would have; both house modes; the model's predicted comfort."""
    mp = row.get("mpc") or {}
    mu = mp.get("units") or {}
    return {"t": row["t"], "h": row.get("house"), "mh": mp.get("house"), "mc": mp.get("comfort"),
            "r": {rid: [v.get("temp"), v.get("target"), v.get("prio")] for rid, v in (row.get("rooms") or {}).items()
                  if v.get("temp") is not None},
            "u": {uid: [v.get("state"), v.get("sp"), v.get("cmd"), v.get("cmd_sp"), (mu.get(uid) or {}).get("mode"),
                        (mu.get(uid) or {}).get("setpoint")] for uid, v in (row.get("units") or {}).items()}}


def comfort_series(samples: list, rooms, settings: core.Settings, ahead_min: int = 120) -> list:
    """[[iso, actual comfort score over the next `ahead_min` (band cost per hour, as an average), the model's predicted
    score for its own plan at that moment]] for compact samples, scoring `rooms` the way the optimizer does."""
    rate = []
    for smp in samples:
        c = 0.0
        for rid in rooms:
            v = smp["r"].get(rid)
            if v and v[0] is not None and v[1] is not None:
                c += optimizer.band_cost(v[0], v[1], v[2] or 3, settings)
        rate.append((datetime.fromisoformat(smp["t"]), c))
    out, j, acc, n = [], 0, 0.0, 0
    for i, (t, _) in enumerate(rate):  # forward-looking average over [t, t + ahead)
        while j < len(rate) and rate[j][0] < t + timedelta(minutes=ahead_min):
            acc, n, j = acc + rate[j][1], n + 1, j + 1
        if rate[j - 1][0] - t >= timedelta(minutes=ahead_min - 10):  # only once the whole window is in the past
            out.append([samples[i]["t"], round(acc / n, 3), samples[i].get("mc")])
        else:
            out.append([samples[i]["t"], None, samples[i].get("mc")])
        acc, n = acc - rate[i][1], n - 1
    return out


def accuracy_by_hour(errors) -> dict:
    """room -> horizon -> [[iso hour, rmse, nothing-changes rmse, n]] from (t, room, horizon, err, base) tuples."""
    groups = {}
    for t, rid, h, e, b in errors:
        hour = t.replace(minute=0, second=0, microsecond=0)
        groups.setdefault((rid, h, hour), []).append((e, b))
    out = {}
    for (rid, h, hour), pairs in sorted(groups.items(), key=lambda kv: kv[0][2]):
        n = len(pairs)
        out.setdefault(rid, {}).setdefault(str(h), []).append(
            [hour.isoformat(), round((sum(e * e for e, _ in pairs) / n) ** 0.5, 3),
             round((sum(b * b for _, b in pairs) / n) ** 0.5, 3), n])
    return out
