"""Joint run/fan planner: choose, for the next two hours, WHEN each unit runs and at what fan speed.

Why this and not setpoint targets. The units are inverters whose output hardly depends on the setpoint gap (fitted k1 is
0.003 for Bedroom 3's minisplit, 0.02 for the Primary's): once the gap is big enough to start them they run at about the
same level, and the setpoint mostly decides when they stop (about 1 F past it). What changes how hard a minisplit works is
its fan. So the real decisions are run / stop per time block, and fan. The setpoint is then derived: the unit's own
reading plus a push big enough to make it start (or stop) and hold for the block. There is no feedback loop on the
setpoint; fast disturbances are handled by replanning (the caller replans every 15 min, and at once when the readings
leave the prediction).

Optimization. Decisions are categorical per unit and block (off, or run at a fan speed), blocks of 15 min for the first
hour then 30 min (2 h in all). The cost is simulated by the thermal model (model.py) with the units' own on/off
hysteresis, lag and the shared-compressor leak, so the units' coupling through the leak and the discontinuities are
inside the cost. Joint search by the cross-entropy method (sample patterns for all units at once, keep the best few,
re-fit the sampling distribution, repeat), seeded with the previous plan shifted in time, then a one-variable polish.
It is stochastic but seeded, so it is repeatable.

Cost = what optimizer.py charges (priority-weighted squared distance outside each room's comfort band over the
horizon, hard floor/ceiling, hot misses count extra, a small pull toward target, the end of the horizon counted double)
+ a charge for every unit start and every compressor start (cycling) + a little for energy and for changing a unit's
pattern + a charge for switching heat <-> cool (with a margin, so a near tie doesn't flip the house).

Prediction. By default the thermal model (model.py) simulates each candidate plan. With `learned` (learned.py: the
learned house model, trained on the log), the candidate's commands per 15-minute block go to that model instead, which
predicts how much each unit runs and every room's temperature; the cost is the same. A learned prediction that is
missing a scored room or moves a room more than LEARNED_MAX_F in the horizon raises, and the caller falls back to physics.

Pure Python.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta

try:
    from . import core
    from . import model as hm
    from . import optimizer
except ImportError:  # offline (sim, tests, tools)
    import core  # type: ignore
    import model as hm  # type: ignore
    import optimizer  # type: ignore


LEARNED_MAX_F = 15.0  # a learned prediction that moves a room further than this in 2 h is not believed
LEARNED_ON = 0.25     # a unit counts as running in a block (for the start costs) from this run fraction


@dataclass
class JointSettings:
    block_min: tuple = (15, 15, 15, 15, 30, 30)
    step_min: int = 5  # model step; the units' on/off decisions are made at this rate
    # How hard a unit is driven is a DECISION, not a rule: a running unit's setpoint sits `gap` F past its reading in the direction
    # it works, and the search picks the gap per unit and block from these levels (the model's output rises with the gap, the
    # cost charges the energy). Nothing says which gap a situation calls for: the cost does.
    # The planner's actuator is each unit's SETPOINT, as an offset from the target of the rooms it serves, with the hvac mode (heat or
    # cool) set by us and the unit holding the setpoint with its own controller: no on/off or fan commands from us, so one start per
    # stretch instead of switching it by hand. (The units' own AUTO mode does not switch between heating and cooling, so the
    # mode is ours to set.) Off: the run / stop / gap options below.
    setpoint_actuator: bool = True
    sp_levels: tuple = (-3.0, -1.5, 0.0, 1.5, 3.0)
    gaps: tuple = (2.0, 4.0, 7.0)
    push_stop: float = 2.0  # F behind the reading: makes a unit stop (mechanical: any value that far behind does it; it idles ~1 F past its setpoint)
    population: int = 60
    elite: int = 8
    iters: int = 5
    smooth: float = 0.6  # weight of the new elite distribution against the old one
    unit_start_cost: float = 0.6  # per indoor-unit start (tuned in simulation: tools/mc_suite.py, 'tune')
    compressor_start_cost: float = 1.6  # per start of the shared compressor (every unit idle -> one running)
    change_cost: float = 0.02  # per block-to-block change of a unit's run/fan pattern
    # What it costs to change what a unit is doing NOW (the first block against the last plan's command for this time): without it
    # near-tied plans flip a unit's command at every replan (the air handler went from ~10 to 44-75 starts a day). Switching between
    # run, off and sleep is dearer than changing the gap or fan of a unit that keeps running.
    hold_class_cost: float = 0.4
    hold_detail_cost: float = 0.08
    energy_cost: float = 0.02  # per hour of full output
    aim_weight: float = 0.1
    terminal_h: float = 0.5
    # After the searched blocks, roll the house on for tail_min with every unit simply holding its rooms' target (a plain
    # thermostat) and count that stretch's comfort and starts too: what a plan leaves behind (a room cold, or warm from a burst
    # about to drain away) then costs it. Without it anything past the horizon is free, so a start planned just before the end
    # keeps looking cheaper than one now and slides at every replan (12-23 21:00-21:50 replay: Davis's Room 2.5-3.4 F cold,
    # priority 10, every plan "start in 30 min"). 0: off.
    tail_min: int = 0
    tail_weight: float = 1.0
    tail_policy: str = "target"
    # A change a plan schedules for its next block becomes DUE then; later plans that keep it keep that due time, and once it is
    # due a plan that still hasn't made it pays this. Replanning every few minutes re-anchors "next block" at each replan, so a
    # near-tie between "now" and "in 15 min" is otherwise put off indefinitely (12-24 22:00-22:30 live: Davis's Room 2.5 F cold at
    # priority 10, every plan "idle now, heat next block"). Dropping the change from the plan drops the commitment. 0: off.
    commit_cost: float = 0.0   # in the tail: "target" (every unit holds its rooms' target) or "last" (the plan's last block held on)
    switch_cost: float = 3.0
    switch_margin: float = 0.15
    wake_start_prob: float = 0.0  # chance that switching a unit from fully off back on starts its compressor in the next minutes
    #                               whatever the room needs (the unit's own start-up); counted as that share of a unit start (and of a
    #                               compressor start when nothing else runs) when the model doesn't already predict the start
    risk_weight: float = 0.0  # with scenarios: weight on how much worse the worst fifth of outcomes is than the average (0: plain expected cost)
    sleep_option: bool = True  # a unit that isn't needed may be switched fully OFF for a block, not just idle in the house mode:
    #                            the 10-27/28 experiment showed an idle-in-heat unit passes the other compressor's heat to its room
    #                            (Bedroom 3 +2 F in an hour of the Primary's run; fully off: +0.5, about the sun)
    max_fans: int = 3  # run options per fan-controlled unit besides "off": auto plus the lowest and a middle fan
    seed: int = 1


@dataclass
class JointPlan:
    """Same fields as optimizer.Plan (so callers can treat them alike) plus the pattern and fans."""
    mode: str
    setpoints: dict
    cost: float
    by_mode: dict = field(default_factory=dict)
    predicted: dict = field(default_factory=dict)  # room id -> [F at each model step]
    reason: str = ""
    later: dict = field(default_factory=dict)
    comfort: float = 0.0
    first: dict = field(default_factory=dict)
    fans: dict = field(default_factory=dict)  # unit id -> fan for the first block (None: leave as is)
    pattern: dict = field(default_factory=dict)  # unit id -> ["off" | "run:<fan>"] per block
    step_min: int = 5
    evals: int = 0
    sleep: dict = field(default_factory=dict)  # unit id -> True when its first block is "fully off" (mode off, no leak)


class JointPlanner:
    def __init__(self, js: JointSettings = None):
        self.js = js or JointSettings()
        self.prev = None  # (time, mode, {unit: [option label per block]}) of the last plan, for warm starts
        self.due = {}  # unit id -> (option label, when it is due): a change the plans have scheduled (JointSettings.commit_cost)

    # -- helpers --
    def _options(self, m, u, fan_units, setpoint=False):
        """Per unit: [(run?, fan, gap)]; the first is "off". With `setpoint`: [(None, "sp", offset from the target)] for each
        level, then "sleep" (fully off): the unit holds target + offset itself in the mode we set."""
        if setpoint:
            return [(None, "sp", dlt) for dlt in self.js.sp_levels] + ([(False, "sleep", None)] if self.js.sleep_option else [])
        fans = [None]
        if u.id in fan_units and u.id in m.units:
            sc = m.units[u.id].fan_scale
            rest = sorted((f for f in sc if f != "auto"), key=lambda f: sc[f])  # weakest first
            pick = [rest[0]] + ([rest[len(rest) // 2]] if len(rest) > 2 else []) if rest else []
            fans = ["auto"] + [f for f in pick if f][:max(0, self.js.max_fans - 1)]
        return ([(False, None, None)] + [(True, f, g) for f in fans for g in self.js.gaps]
                + ([(False, "sleep", None)] if self.js.sleep_option else []))

    def plan(self, m: hm.HouseModel, rooms: list, units: list, temps: dict, now: datetime, house: core.HouseState,
             running: dict, outdoor, sun_at, settings: core.Settings = core.Settings(), ignore=(), fixed=None,
             lagged=None, fans=None, masses=None, offsets=None, leak_scale=None, effect_scale=None,
             unit_temps=None, comp=None, fixed_pattern=None, fixed_mode=None, learned=None, scenarios=None,
             doors=None) -> JointPlan:
        """`fixed_pattern` (unit id -> option labels per block, e.g. a previous plan's `pattern`): evaluate just that pattern in
        `fixed_mode` (default the house's mode) and return its cost, with no search (to compare register / door configurations
        cheaply). A label "run1" means a unit's first run option.
        `learned` = (LearnedHouse, state) predicts instead of the thermal model; state = mpc.Shadow.learned_state().
        `scenarios` = [(HouseModel, offsets, masses)]: plausible houses (particles.HouseFilter.scenarios); each plan's cost is
        its expected cost over them (plus JointSettings.risk_weight x how much worse the worst fifth is), not its cost on
        the one fitted model."""
        js = self.js
        fixed = fixed or {}
        blocks, k = [], 0
        for bm in js.block_min:
            n = max(1, bm // js.step_min)
            blocks.append((k, k + n))
            k += n
        n_steps = k
        dt_h = js.step_min / 60
        times = [now + timedelta(minutes=js.step_min * (i + 1)) for i in range(n_steps)]
        outdoor_seq = [outdoor(t) if callable(outdoor) else outdoor for t in times]
        sun_seq = [hm.as_sun(sun_at(t) if callable(sun_at) else sun_at) for t in times]
        scored = [r for r in rooms if r.unit is not None and r.id in m.rooms and temps.get(r.id) is not None
                  and r.id not in ignore]
        tw = {r.id: [(core.target_temp(r, t), core.room_priority(r, t)) for t in times] for r in scored}
        end_w = [2.0 if (times[-1] - t).total_seconds() < js.terminal_h * 3600 else 1.0 for t in times]
        n_tail = max(0, js.tail_min // js.step_min) if learned is None else 0
        t_times = [times[-1] + timedelta(minutes=js.step_min * (i + 1)) for i in range(n_tail)]
        t_out = [outdoor(t) if callable(outdoor) else outdoor for t in t_times]
        t_sun = [hm.as_sun(sun_at(t) if callable(sun_at) else sun_at) for t in t_times]
        t_tw = {r.id: [(core.target_temp(r, t), core.room_priority(r, t)) for t in t_times] for r in scored}
        known = [u for u in units if u.id in m.units and u.id not in fixed]
        fan_units = {x.strip() for x in settings.fan_units.split(",")}
        def lab_of(o):
            r, f, g = o
            return "sleep" if f == "sleep" else f"sp@{g:+g}" if r is None else "off" if not r else f"run:{f or '-'}@{g:g}"
        opts_run = {u.id: self._options(m, u, fan_units) for u in known}
        opts_auto = {u.id: self._options(m, u, fan_units, setpoint=True) for u in known} if js.setpoint_actuator else opts_run
        lab_run = {uid: [lab_of(o) for o in v] for uid, v in opts_run.items()}
        lab_auto = {uid: [lab_of(o) for o in v] for uid, v in opts_auto.items()}
        opts_for = lambda md: opts_auto if (js.setpoint_actuator and md in ("heat", "cool")) else opts_run
        labels_for = lambda md: lab_auto if (js.setpoint_actuator and md in ("heat", "cool")) else lab_run
        mid_of = lambda ol: next((k for k, (r_, f_, g_) in enumerate(ol) if r_ is None and g_ == 0.0), None) if ol and ol[0][0] is None else \
            next((k for k, (r_, f_, g_) in enumerate(ol) if r_ and g_ == js.gaps[len(js.gaps) // 2]), 0)
        nb = len(blocks)
        cmd_now = {}  # unit id -> option label the last plan has it doing at this time
        cmd_next = {}  # unit id -> what the last plan has it doing in its next block (a change already planned)
        if self.prev is not None:
            t0_, _, pat_ = self.prev
            sh_ = max(0, int(((now - t0_).total_seconds() / 60) // js.block_min[0]))
            cmd_now = {uid: p_[min(sh_, len(p_) - 1)] for uid, p_ in pat_.items() if p_}
            cmd_next = {uid: p_[min(sh_ + 1, len(p_) - 1)] for uid, p_ in pat_.items() if p_}

        def hold(uid, lab):
            # The fee is for changing course, not for carrying out a change the last plan already had coming next: the
            # plans re-run every few minutes, so a change charged now but free one block later would be put off forever
            # (12-23 21:07-21:40: Davis's Room 2.5 F cold, every plan "heat in 15 min").
            fee = 0.0
            d = self.due.get(uid) if js.commit_cost > 0 else None
            if d is not None and now >= d[1] and not honours(lab, d[0]):
                fee += js.commit_cost
            prev = cmd_now.get(uid)
            if prev is None or prev == lab or cmd_next.get(uid) == lab:
                return fee
            cls = lambda x: "run" if x.startswith("run") else "sp" if x.startswith("sp@") else x
            return fee + (js.hold_class_cost if cls(prev) != cls(lab) else js.hold_detail_cost)

        def honours(lab, due_lab):
            """Does option `lab` carry out the due change `due_lab`? The same option, or (setpoint options, a unit that
            was to heat or cool) one that pushes at least as hard in the house mode."""
            if lab == due_lab:
                return True
            if lab.startswith("sp@") and due_lab.startswith("sp@") and house.mode in ("heat", "cool"):
                a, b = float(lab[3:]), float(due_lab[3:])
                return a >= b if house.mode == "heat" else a <= b
            return False
        zone = {u.id: [r for r in scored if r.unit == u.id] for u in known}
        evals = [0]
        cache = {}
        if learned is not None:
            lm, ls = learned
            lmode = {"heat": 0, "cool": 1, "dry": 2, "fan_only": 3, "off": 4}
            lidx = {uid: j for j, uid in enumerate(lm.units)}
            missing = [r.id for r in scored if r.id not in lm.rooms]
            if missing:
                raise ValueError(f"the learned model has no {', '.join(missing)}")
            per15 = [max(1, (b - a) * js.step_min // 15) for a, b in blocks]  # learned 15-min blocks in each planner block
            if sum(per15) > lm.nb:
                raise ValueError(f"the learned model covers {lm.nb * 15} min, the plan {sum(per15) * 15}")
            lout, lsun = [], []
            for (a, b), k15 in zip(blocks, per15):
                n15 = (b - a) // k15
                for q in range(k15):
                    seg = range(a + q * n15, a + (q + 1) * n15)
                    lout.append(sum(outdoor_seq[i] for i in seg) / len(seg))
                    lsun.append(sum(1000.0 * (sun_seq[i] or {}).get("h", 0.0) for i in seg) / len(seg))

        def learned_rollout(block_cmds):
            """block_cmds: per planner block, unit id -> (mode, setpoint, fan). -> (traj per model step, outputs per step)."""
            plan15 = []
            for bi, k15 in enumerate(per15):
                row = []
                for uid in lm.units:
                    md, sp, fan = block_cmds[bi].get(uid, ("off", None, None))
                    row.append((lmode.get(md, 4), sp, 1.0 if fan in (None, "auto") else 0.0))
                plan15 += [row] * k15
            runs = []
            pr = lm.rollout(ls["T0"], ls["T15"], ls["T30"], ls["past_runs"], ls["since"], ls["running"], ls["minute"],
                            plan15, lout, lsun, steps=len(plan15), runs=runs, wx=ls.get("wx"))
            names = lm.names
            ki = {r.id: names.index(r.id) for r in scored}
            for r in scored:
                k = ki[r.id]
                for v in pr:
                    if v[k] != v[k] or abs(v[k] - ls["T0"][k]) > LEARNED_MAX_F:
                        raise ValueError(f"learned prediction for {r.id} not believable ({v[k]})")
            traj, outs = [], []
            for i in range(n_steps):  # every model step, linear between the 15-min block ends
                tm = (i + 1) * js.step_min / 15.0
                q = min(len(pr) - 1, int(tm - 1e-9)); f = tm - q
                lo = ls["T0"] if q == 0 else pr[q - 1]
                hi = pr[q]
                traj.append({r.id: lo[ki[r.id]] + (hi[ki[r.id]] - lo[ki[r.id]]) * min(1.0, f) for r in scored})
                outs.append({uid: runs[q][lidx[uid]] for uid in lm.units if uid in m.units})
            return traj, outs

        def sp_for(u, mode, reading, run, gap=None):
            if reading is None:
                return None
            s = 1.0 if mode == "heat" else -1.0
            v = reading + s * (gap if run else -js.push_stop)
            return core.to_grid(max(u.min_setpoint, min(u.max_setpoint, v)))

        def evaluate(mode, pattern):
            key = (mode, tuple((uid, tuple(p)) for uid, p in sorted(pattern.items())))
            if key in cache:
                return cache[key]
            evals[0] += 1
            run_now = {uid: running.get(uid, False) and (uid in fixed or mode == house.mode) for uid in m.units}
            modes_by_unit = {uid: (fixed[uid][0] if uid in fixed else mode) for uid in m.units}
            def sim(mm, offs, mass0):
                """Roll the pattern out on one house (mm, its disturbance offsets, its mass states)."""
                cur, lag, mass = dict(temps), dict(lagged) if lagged is not None else None, dict(mass0 or {})
                comp_state = dict(comp) if comp is not None else None
                run = dict(run_now)
                opts = opts_for(mode)
                traj, outs, first_sp, first_fan = [], [], {}, {}
                block_cmds = []
                for bi, (a, b) in enumerate(blocks):
                    sps, fan_now, bmodes = {}, dict(fans or {}), dict(modes_by_unit)
                    for u in known:
                        runb, fan, gap = opts[u.id][pattern[u.id][bi]]
                        if fan == "sleep":  # fully off for this block: no setpoint, no leak
                            bmodes[u.id], sps[u.id] = "off", None
                            if bi == 0:
                                first_sp[u.id], first_fan[u.id] = None, "sleep"
                            continue
                        if runb is None:  # setpoint option: the unit holds target + offset itself; whether it runs follows from the model
                            z = zone[u.id]
                            k_ = min(len(times) - 1, (a + b) // 2)
                            w_ = sum(tw[r.id][k_][1] for r in z) if z else 0.0
                            if w_ > 0:
                                tgt_u = sum(tw[r.id][k_][0] * tw[r.id][k_][1] for r in z) / w_
                            elif z:   # every room it serves is "don't care" now (12-18 22:07: the night coast + a dead sensor)
                                tgt_u = sum(tw[r.id][k_][0] for r in z) / len(z)
                            else:
                                tgt_u = hm.unit_reading(mm, u.id, cur)
                            sps[u.id] = None if tgt_u is None else core.to_grid(max(u.min_setpoint, min(u.max_setpoint, tgt_u + gap)))
                            if bi == 0:
                                first_sp[u.id], first_fan[u.id] = sps[u.id], None
                            continue
                        rd = unit_temps.get(u.id) if ((bi == 0 or learned is not None) and unit_temps and unit_temps.get(u.id) is not None) \
                            else hm.unit_reading(mm, u.id, cur)
                        sps[u.id] = sp_for(u, mode, rd, runb, gap)
                        if runb and fan:
                            fan_now[u.id] = fan
                        if bi == 0:
                            first_sp[u.id], first_fan[u.id] = sps[u.id], (fan if runb else None)
                    sps.update({uid: f[1] for uid, f in fixed.items()})
                    if learned is not None:
                        block_cmds.append({uid: (bmodes.get(uid, "off"), sps.get(uid), fan_now.get(uid)) for uid in m.units})
                        continue
                    tr, ou, run = hm.rollout(mm, cur, bmodes, sps, run, outdoor_seq[a:b], sun_seq[a:b], dt_h, 1, lag,
                                             None, fans=fan_now, masses=mass, offsets=offs, leak_scale=leak_scale,
                                             effect_scale=effect_scale, comp=comp_state, doors=doors)
                    traj += tr
                    outs += ou
                    cur = tr[-1]
                if n_tail and learned is None and js.tail_policy == "last":
                    tr, ou, run = hm.rollout(mm, cur, bmodes, sps, run, t_out, t_sun, dt_h, 1, lag, None, fans=fan_now,
                                             masses=mass, offsets=offs, leak_scale=leak_scale, effect_scale=effect_scale,
                                             comp=comp_state, doors=doors)
                    traj, outs = traj + tr, outs + ou
                elif n_tail and learned is None:
                    sps, bmodes = {}, dict(modes_by_unit)
                    k_ = n_tail // 2
                    for u in known:
                        z = zone[u.id]
                        w_ = sum(t_tw[r.id][k_][1] for r in z) if z else 0.0
                        tgt_u = (sum(t_tw[r.id][k_][0] * t_tw[r.id][k_][1] for r in z) / w_ if w_ > 0 else
                                 sum(t_tw[r.id][k_][0] for r in z) / len(z) if z else None)
                        sps[u.id] = None if tgt_u is None else core.to_grid(max(u.min_setpoint, min(u.max_setpoint, tgt_u)))
                        if tgt_u is None:
                            bmodes[u.id] = "off"
                    sps.update({uid: f[1] for uid, f in fixed.items()})
                    tr, ou, run = hm.rollout(mm, cur, bmodes, sps, run, t_out, t_sun, dt_h, 1, lag, None, fans=dict(fans or {}),
                                             masses=mass, offsets=offs, leak_scale=leak_scale, effect_scale=effect_scale,
                                             comp=comp_state, doors=doors)
                    traj, outs = traj + tr, outs + ou
                return traj, outs, first_sp, first_fan, block_cmds

            traj, outs, first_sp, first_fan, block_cmds = sim(m, offsets, masses)
            if learned is not None:
                traj, outs = learned_rollout(block_cmds)
            labs_ = labels_for(mode)
            wakes = {}  # model step -> unit ids switched from fully off back on at that step's block start
            if js.wake_start_prob > 0:
                for u in known:
                    asleep = cmd_now.get(u.id) == "sleep"
                    for bi, (a, b) in enumerate(blocks):
                        s_ = labs_[u.id][pattern[u.id][bi]] == "sleep"
                        if asleep and not s_ and a < n_steps:
                            wakes.setdefault(a, []).append(u.id)
                        asleep = s_
            wake_win = max(1, int(round(5 / js.step_min)))  # a start the model predicts within 5 min of a wake is the same start

            def cost_of(traj, outs):
                c = 0.0
                for i, tk in enumerate(traj):
                    tail = i >= n_steps
                    for r in scored:
                        tgt, w = t_tw[r.id][i - n_steps] if tail else tw[r.id][i]
                        t = tk[r.id]
                        aim = js.aim_weight * w * (t - (tgt - settings.aim_offset)) ** 2
                        c += (optimizer.band_cost(t, tgt, w, settings) + aim) * dt_h * (js.tail_weight if tail else end_w[i])
                    c += js.energy_cost * sum(abs(y) for y in outs[i].values()) * dt_h
                on = {uid: run_now.get(uid, False) for uid in m.units}
                comp_on = any(on.values())
                thr = LEARNED_ON if learned is not None else 1e-9
                for i in range(len(outs)):
                    now_on = {uid: abs(outs[i].get(uid, 0.0)) > thr for uid in m.units}
                    for uid in m.units:
                        if now_on[uid] and not on[uid]:
                            c += js.unit_start_cost
                    if any(now_on.values()) and not comp_on:
                        c += js.compressor_start_cost
                    for uid in wakes.get(i, ()):
                        if uid in m.units and not on[uid] and not any(abs(outs[j].get(uid, 0.0)) > thr
                                                                      for j in range(i, min(n_steps, i + wake_win))):
                            c += js.wake_start_prob * (js.unit_start_cost + (0.0 if comp_on else js.compressor_start_cost))
                    on, comp_on = now_on, any(now_on.values())
                return c

            if scenarios and learned is None:
                # expected cost over plausible houses (particles.py / model.sample): each rolls the same commands out
                # on its own parameters and disturbance; the trajectory shown is the fitted model's
                cs = []
                for mm, offs, ms in scenarios:
                    m0 = dict(masses or {}); m0.update(ms or {})
                    tr_s, ou_s = sim(mm, offs, m0)[:2]
                    cs.append(cost_of(tr_s, ou_s))
                c = sum(cs) / len(cs)
                if js.risk_weight > 0:
                    # the worse fifth of the outcomes counted extra (when a bad outcome hurts more than its share)
                    worst = sorted(cs)[-max(1, len(cs) // 5):]
                    c += js.risk_weight * (sum(worst) / len(worst) - c)
            else:
                c = cost_of(traj, outs)
            for u in known:
                p = pattern[u.id]
                c += js.change_cost * sum(1 for x, y in zip(p, p[1:]) if x != y)
                c += hold(u.id, labels_for(mode)[u.id][p[0]])
            cache[key] = (c, traj[:n_steps], first_sp, first_fan)   # the tail is costed, not shown
            return cache[key]

        # -- modes to compare (same rules as optimizer.plan) --
        forced = next((f[0] for f in fixed.values() if f[0] in ("heat", "cool")), None)
        try:
            out_now = outdoor(now) if callable(outdoor) else outdoor
        except Exception:  # noqa: BLE001 - no forecast: no limit
            out_now = None
        cool_ok = core.cool_allowed(out_now, rooms, temps, now, settings)
        if forced:
            modes = [forced]
        elif house.mode == "cool" and not cool_ok:
            modes = ["off"] + (["heat"] if settings.allow_heat else [])   # too cold out to go on cooling
        elif house.mode in ("heat", "cool"):
            modes = [house.mode]
            other = "cool" if house.mode == "heat" else "heat"
            held = core.elapsed(now, house.since) if house.since else 1e9
            if held >= settings.min_mode_s and ((settings.allow_cool and cool_ok) if other == "cool" else settings.allow_heat):
                modes.append(other)
        else:
            modes = ["off"] + [md for md, ok in (("heat", settings.allow_heat), ("cool", settings.allow_cool and cool_ok)) if ok]

        if fixed_pattern is not None:
            md = fixed_mode or forced or (house.mode if house.mode in ("heat", "cool") else "off")
            pat = {}
            for u in known:
                lab = fixed_pattern.get(u.id) or []
                ol, ll = opts_for(md)[u.id], labels_for(md)[u.id]
                eff = 1.5 if md == "heat" else -1.5  # the "run1" stand-in: some effort in the mode's direction
                mid = next((k for k, (r_, f_, g_) in enumerate(ol) if r_ is None and g_ == eff), None) if ol and ol[0][0] is None else None
                if mid is None:
                    mid = mid_of(ol) or 0  # "run1": a run at the middle gap (setpoint options: effort 1.5 in the mode's direction)
                pat[u.id] = [(mid if lab[i] == "run1" else ll.index(lab[i]) if lab[i] in ll else 0)
                             if i < len(lab) else 0 for i in range(nb)]
            c, traj, _, _ = evaluate(md, pat)
            return JointPlan(md, {}, c, {}, {r.id: [round(t[r.id], 2) for t in traj] for r in scored}, "fixed pattern", {}, 0.0, {}, {}, fixed_pattern,
                             js.step_min, evals[0])
        rng = random.Random(js.seed * 1000003 + int(now.timestamp() // 60))
        results, by_mode = {}, {}
        for mode in modes:
            if mode == "off":
                pat = {u.id: [0] * nb for u in known}
                c, traj, fsp, ffan = evaluate(mode, pat)
                results[mode] = (c, pat, traj, fsp, ffan)
            else:
                results[mode] = self._search(mode, known, opts_for(mode), nb, evaluate, zone, tw, rng, house, now, labels_for(mode), temps)
            c, pat, traj, fsp, ffan = results[mode]
            if house.mode in ("heat", "cool") and mode != house.mode:
                c += js.switch_cost
            by_mode[mode] = {"cost": round(c, 3), "setpoints": dict(fsp), "later": {}, "first": dict(fsp)}
            results[mode] = (c, pat, traj, fsp, ffan)
        best = min(modes, key=lambda md: results[md][0])
        if (best != house.mode and house.mode in results and not forced
                and results[best][0] > results[house.mode][0] * (1.0 - js.switch_margin)):
            best = house.mode  # not enough better to be worth switching
        c, pat, traj, fsp, ffan = results[best]
        comfort = 0.0
        for i, tk in enumerate(traj):
            for r in scored:
                tgt, w = tw[r.id][i]
                comfort += optimizer.band_cost(tk[r.id], tgt, w, settings)
        comfort /= max(1, len(traj))
        pattern = {uid: [labels_for(best)[uid][i] for i in p] for uid, p in pat.items()}
        self.prev = (now, best, pattern)
        self._update_due(now, pattern, js)
        others = ", ".join(f"{md} {v['cost']:.2f}" for md, v in by_mode.items() if md != best)
        return JointPlan(best, dict(fsp), c, by_mode, {r.id: [round(t[r.id], 2) for t in traj] for r in scored},
                         f"{best}: cost {c:.2f}" + (f" (vs {others})" if others else ""), {}, round(comfort, 3), dict(fsp),
                         {u: (None if f == "sleep" else f) for u, f in ffan.items()}, pattern, js.step_min, evals[0],
                         {u: f == "sleep" for u, f in ffan.items() if f == "sleep"})

    def _update_due(self, now, pattern, js):
        due = {}
        for uid, p in pattern.items():
            if len(p) < 2:
                continue
            old = self.due.get(uid)
            if old is not None and p[0] != old[0] and old[0] in p[1:]:
                due[uid] = old                                   # still planned, not done yet: keep its due time
            elif p[1] != p[0]:
                t = now + timedelta(minutes=js.block_min[0])
                due[uid] = (p[1], min(t, old[1]) if (old is not None and old[0] == p[1]) else t)
        self.due = due

    def _search(self, mode, known, opts, nb, evaluate, zone, tw, rng, house, now, label, temps):
        js = self.js
        uids = [u.id for u in known]
        # sampling distribution: probability of each option per unit and block
        prob = {uid: [[1.0 / len(opts[uid])] * len(opts[uid]) for _ in range(nb)] for uid in uids}
        seeds = [{uid: [0] * nb for uid in uids}]
        # a second generic starting point (the search is free to move away from it): every unit running at the middle gap
        g = {}
        for u in known:
            ol = opts[u.id]
            g[u.id] = [(next((k for k, (r_, f_, g_) in enumerate(ol) if r_ is None and g_ == 0.0), 0) if ol and ol[0][0] is None else
                        next((k for k, (r_, f_, g_) in enumerate(ol) if r_ and g_ == js.gaps[len(js.gaps) // 2]), 0))] * nb
        seeds.append(g)
        # previous plan, shifted by the time elapsed
        if self.prev and self.prev[1] == mode:
            t0, _, pat = self.prev
            shift = int(((now - t0).total_seconds() / 60) // js.block_min[0])
            warm = {}
            for uid in uids:
                lab = pat.get(uid)
                if not lab:
                    continue
                idx = [min(len(lab) - 1, i + shift) for i in range(nb)]
                warm[uid] = [label[uid].index(lab[i]) if lab[i] in label[uid] else 0 for i in idx]
            if len(warm) == len(uids):
                seeds.append(warm)
                for uid in uids:
                    for bi in range(nb):
                        w = warm[uid][bi]
                        prob[uid][bi] = [0.25 / max(1, len(opts[uid]) - 1)] * len(opts[uid])
                        prob[uid][bi][w] = 0.75
        best = None
        for s in seeds:
            c, traj, fsp, ffan = evaluate(mode, s)
            if best is None or c < best[0]:
                best = (c, s, traj, fsp, ffan)
        for _ in range(js.iters):
            pop = []
            for _ in range(js.population):
                cand = {uid: [self._draw(rng, prob[uid][bi]) for bi in range(nb)] for uid in uids}
                c, traj, fsp, ffan = evaluate(mode, cand)
                pop.append((c, cand, traj, fsp, ffan))
                if c < best[0]:
                    best = (c, cand, traj, fsp, ffan)
            pop.sort(key=lambda x: x[0])
            elite = pop[:js.elite]
            for uid in uids:
                for bi in range(nb):
                    cnt = [0.0] * len(opts[uid])
                    for _, cand, *_ in elite:
                        cnt[cand[uid][bi]] += 1.0 / len(elite)
                    prob[uid][bi] = [js.smooth * q + (1 - js.smooth) * p for q, p in zip(cnt, prob[uid][bi])]
                    s = sum(prob[uid][bi])
                    prob[uid][bi] = [max(0.02, p / s) for p in prob[uid][bi]]
        # polish: one variable at a time from the best
        improved = True
        passes = 0
        while improved and passes < 2:
            improved, passes = False, passes + 1
            for uid in uids:
                for bi in range(nb):
                    for o in range(len(opts[uid])):
                        if o == best[1][uid][bi]:
                            continue
                        cand = {u: list(p) for u, p in best[1].items()}
                        cand[uid][bi] = o
                        c, traj, fsp, ffan = evaluate(mode, cand)
                        if c < best[0] - 1e-9:
                            best, improved = (c, cand, traj, fsp, ffan), True
        c, pat, traj, fsp, ffan = best
        return c, pat, traj, fsp, ffan

    @staticmethod
    def _draw(rng, p):
        x, acc = rng.random(), 0.0
        for i, q in enumerate(p):
            acc += q
            if x <= acc:
                return i
        return len(p) - 1
