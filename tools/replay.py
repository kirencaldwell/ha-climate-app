"""Closed-loop replay: run the real joint planner over a real night with a candidate predictor, the house played by the
fitted thermal model, and score what the controller would have done (comfort, compressor starts, run/rest lengths,
unserved priority-10 rooms, energy).

    ~/room-climate-watch/venv/bin/python tools/replay.py --data <room_climate_data> --model room_climate_model.json \
        --config room_climate_config.json --start 2026-12-15T21:00 --hours 10 [--learned A.json] [--learned B.json]

Each night starts from the logged temperatures and unit states, with the logged outdoor temperature and sun (the planner
gets them as a perfect forecast, so forecast error doesn't blur the comparison) and the 6 h before it fed to the planner's
buffers (the learned model's history window). Every predictor faces the same emulated house, so differences are the
predictor's. The emulator is the thermal model: a predictor that only looks good against itself can't hide here, but one
that is better than the thermal model at what the real house does can look worse; read it next to the held-out scores.

The live system's cycling guard (core.cycle_guard) sits between the plan and the units, as on the Green.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import deque
from datetime import datetime, timedelta

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))
import coupled  # noqa: E402
import learned_house as lh  # noqa: E402
import core, joint, learned, model as hm, mpc  # noqa: E402

LMODES = ("heat", "cool", "dry", "fan_only", "off")


class LogWeather:
    """The logged outdoor temperature and sun, as the simulator and the planner read weather."""

    def __init__(self, L):
        self.L = L

    def _i(self, t):
        return min(self.L.n - 1, max(0, int((t - self.L.t0).total_seconds() // 60)))

    def outdoor(self, t):
        v = self.L.out[self._i(t)]
        return 50.0 if v != v else float(v)

    def sun(self, t):
        sv = self.L.sunv[self._i(t)]
        if sv and sv[0] is not None:
            return hm.sun_from_irradiance(*sv)
        return hm.as_sun(0.0)

    def cloud(self, t):
        return 50.0


def rooms_units(cfg, m):
    rooms = []
    for d in cfg["rooms"]:
        if d["id"] not in m.rooms or not d.get("unit"):
            continue
        rooms.append(core.Room(id=d["id"], name=d.get("name", d["id"]), unit=d["unit"], sensor="x",
                               priority=float(d.get("priority", 3)), default_temp=float(d.get("default_temp", 68)),
                               schedule=[core.ScheduleEntry(list(e["days"]), e["start"], float(e["temp"])) for e in d.get("schedule", [])],
                               priority_schedule=[core.PriorityEntry(list(e["days"]), e["start"], float(e["priority"]))
                                                  for e in d.get("priority_schedule", [])],
                               floor=int(d.get("floor", 1))))
    units = [core.Unit(u["id"], u.get("entity", "climate.x"), float(u.get("min_setpoint", 61)), float(u.get("max_setpoint", 88)))
             for u in cfg["units"] if u["id"] in m.units]
    return rooms, units


class Guard:
    """The Green's cycling guard bookkeeping (Manager._guard) for the simulated units."""

    def __init__(self):
        self.last, self.run_start, self.stop_at, self.starts = {}, {}, {}, {}

    def track(self, uid, running, now):
        if running and uid not in self.run_start:
            self.run_start[uid] = now
            self.starts.setdefault(uid, deque()).append(now)
        elif not running and uid in self.run_start:
            self.run_start.pop(uid)
            self.stop_at[uid] = now

    def apply(self, u, cmd, running, rooms, temps, now, settings, others_running=False):
        prev = self.last.get(u.id)
        st = self.starts.setdefault(u.id, deque())
        while st and (now - st[0]).total_seconds() > 3600:
            st.popleft()
        run_s = (now - self.run_start[u.id]).total_seconds() if running and u.id in self.run_start else None
        off_s = (now - self.stop_at[u.id]).total_seconds() if not running and u.id in self.stop_at else None
        urgent = False
        for r in rooms:
            if r.unit == u.id and r.id in temps:
                lo, hi = core.hard_limits(core.room_priority(r, now), settings)
                urgent |= (temps[r.id] < lo) if cmd.mode != "cool" else (temps[r.id] > hi)
        mode_change = prev is not None and prev.mode in ("heat", "cool") and cmd.mode in ("heat", "cool") and cmd.mode != prev.mode
        out, why = core.cycle_guard(cmd, prev, running, run_s, off_s, len(st), settings, urgent, mode_change, others_running)
        self.last[u.id] = out
        return out, why


def prewarm(sh, L, i0, rooms, units, weather):
    """Feed the planner's buffers the 6 h of real log before the night starts (the learned model's history window)."""
    nr = len(L.rooms)
    for i in range(max(1, i0 - 375), i0):
        t = L.t0 + timedelta(minutes=i)
        temps = {r: float(L.T[i, k]) for k, r in enumerate(L.rooms) if L.T[i, k] == L.T[i, k]}
        actual = {}
        for j, u in enumerate(L.units):
            md = int(L.mode[i, j])
            actual[u] = {"mode": LMODES[md] if 0 <= md < len(LMODES) else "off", "running": bool(L.run[i, j] > 0.5),
                         "setpoint": None if L.sp[i, j] != L.sp[i, j] else float(L.sp[i, j]),
                         "temp": None if L.T[i, nr + j] != L.T[i, nr + j] else float(L.T[i, nr + j]),
                         "fan": "auto" if L.fan_auto[i, j] > 0.5 else "high",
                         "power": None if L.P[i, j] != L.P[i, j] else float(L.P[i, j]),
                         "freq": None if L.F[i, j] != L.F[i, j] else float(L.F[i, j])}
        sh.observe(t, temps, actual, weather.outdoor(t), weather.sun(t))


def run_night(L, m, cfg, start, hours, lm=None, every_min=15, seed=0, quiet=True, trace_every=0, follow=False,
              truth=None, scen=None, settings_over=None, plant_dist=None, plant_wake=None, door_fn=None):
    """One closed-loop night. lm: a learned.LearnedHouse to plan with (None: the thermal model). -> metrics dict.
    trace_every (min): also return "trace": every that many minutes, each room's simulated temperature and target and each
    unit's mode / setpoint / running. follow: don't plan; command the simulated units exactly as the log says the real ones
    were (the same simulated house under what really happened: the fair baseline for a new controller).
    truth: a different house to play the real one (default: m, the planner's own model). scen: a particles.ScenarioSource
    built on m: the planner scores plans by expected cost over its scenarios. settings_over: settings to change for this
    run (dict). plant_dist: the simulated house's unmeasured disturbance (coupled.CoupledSim.dist)."""
    from zoneinfo import ZoneInfo
    start = start.astimezone(ZoneInfo("America/Los_Angeles"))   # the house's clock (the log's first days may be in PDT)
    import dataclasses as _dc
    settings = core.settings_from(cfg.get("settings"))
    if settings_over:
        settings = _dc.replace(settings, **settings_over)
    if hasattr(core, "apply_fan_priors"):   # a held fan's prior share of auto, as the live planner applies it
        import copy as _copy
        m = _copy.deepcopy(m)
        core.apply_fan_priors(m, settings)
        if hasattr(core, "apply_leak_scale"):
            core.apply_leak_scale(m, settings)
    plant = truth if truth is not None else m   # (the planner's model as corrected above, when it plays the house too)
    held_fans = core.fan_hold_map(settings) if hasattr(core, "fan_hold_map") else {}
    rooms, units = rooms_units(cfg, m)
    weather = LogWeather(L)
    i0 = int((start - L.t0).total_seconds() // 60)
    nr = len(L.rooms)
    temps0 = {r: float(L.T[i0, k]) for k, r in enumerate(L.rooms) if r in m.rooms and L.T[i0, k] == L.T[i0, k]}
    for r in m.rooms:
        temps0.setdefault(r, float(np.nanmean(L.T[i0, :nr])))
    sim = coupled.CoupledSim(plant, start, weather, temps=temps0, seed=seed)
    sim.door_fn = door_fn   # the simulated house's doors (and what the planner is told, as live: the state now)
    if plant_dist:
        sim.dist = plant_dist
    if plant_wake:   # the simulated units start up on waking, like the real ones (coupled.CoupledSim.wake)
        sim.wake = plant_wake
    for j, u in enumerate(L.units):
        if u in sim.mode:
            md = int(L.mode[i0, j])
            sim.command(u, LMODES[md] if 0 <= md < len(LMODES) else "off", None if L.sp[i0, j] != L.sp[i0, j] else float(L.sp[i0, j]))
            sim.running[u] = bool(L.run[i0, j] > 0.5)
    sh = mpc.ShadowPlanner()
    sh.set_model(m)
    sh.learned = lm
    prewarm(sh, L, i0, rooms, units, weather)
    planner, house, guard = joint.JointPlanner(), core.HouseState("heat" if (L.mode[i0] == 0).any() else "off", start - timedelta(hours=6)), Guard()
    js = planner.js   # the costs the live planner takes from the settings each plan (mpc._joint_plan)
    for a_, b_ in (("unit_start_cost", "joint_unit_start_cost"), ("compressor_start_cost", "joint_compressor_start_cost"),
                   ("hold_class_cost", "joint_hold_class_cost"), ("hold_detail_cost", "joint_hold_detail_cost"), ("wake_start_prob", "joint_wake_start_prob"),
                   ("setpoint_actuator", "setpoint_actuator")):
        if hasattr(settings, b_):
            setattr(js, a_, getattr(settings, b_))
    js.tail_min = getattr(settings, "joint_tail_min", 0)
    js.tail_policy = getattr(settings, "joint_tail_policy", "target")
    js.commit_cost = getattr(settings, "joint_commit_cost", 0.0)
    if hasattr(settings, "joint_energy_cost"):
        js.energy_cost = settings.joint_energy_cost
    if hasattr(core, "block_minutes"):
        js.block_min = core.block_minutes(getattr(settings, "joint_block_min", ""), joint.JointSettings.block_min)
    if hasattr(core, "float_list"):
        js.sp_levels = core.float_list(getattr(settings, "joint_sp_levels", ""), joint.JointSettings.sp_levels)
    if scen is not None:
        js.risk_weight = getattr(settings, "scenario_risk", 0.0)
    next_plan, plans, plan_s, fails, held, wakes = start, 0, 0.0, 0, 0, 0
    miss_cold, miss_warm = {}, {}
    starts = {u.id: 0 for u in units}
    comp_starts = 0   # the shared outdoor compressor: every unit idle -> one running
    runs = {u.id: [] for u in units}; rests = {u.id: [] for u in units}
    since_change = {u.id: None for u in units}
    was_running = {u.id: sim.running.get(u.id, False) for u in units}
    err2, n_err, unserved_min = 0.0, 0, 0
    trace, sent, within_w, all_w = [], {}, 0.0, 0.0
    logged_cmd = {}
    for minute in range(int(hours * 60)):
        now = sim.now
        if follow:
            i = i0 + minute
            for j, u in enumerate(L.units):
                if u not in sim.mode or i >= L.n:
                    continue
                md = int(L.mode[i, j])
                c = (LMODES[md] if 0 <= md < len(LMODES) else "off", None if L.sp[i, j] != L.sp[i, j] else float(L.sp[i, j]))
                if logged_cmd.get(u) != c:
                    sim.command(u, *c); logged_cmd[u] = c
        temps = {r.id: sim.reading(r.id) for r in rooms if r.id in sim.temps}
        running = {u.id: sim.action(u.id) in ("heating", "cooling") for u in units}
        actual = {u.id: {"mode": sim.mode[u.id], "running": running[u.id], "setpoint": sim.sp[u.id], "temp": sim.unit_temp(u.id),
                         "fan": sim.fan[u.id], "power": 1000.0 * abs(sim.output[u.id]) if running[u.id] else 0.0,
                         "freq": 60.0 * abs(sim.output[u.id]) if running[u.id] else 0.0} for u in units}
        sh.observe(now, temps, actual, weather.outdoor(now), weather.sun(now))
        if scen is not None:
            scen.observe(now, temps, {u.id: sim.mode[u.id] for u in units}, {u.id: sim.sp[u.id] for u in units},
                         running, {u.id: sim.fan[u.id] for u in units}, weather.outdoor(now), weather.sun(now))
        comp_starts += any(running.values()) and not any(was_running.values())
        for u in units:
            guard.track(u.id, running[u.id], now)
            if running[u.id] != was_running[u.id]:
                if since_change[u.id] is not None:
                    (runs if was_running[u.id] else rests)[u.id].append((now - since_change[u.id]).total_seconds() / 60)
                since_change[u.id] = now
                starts[u.id] += running[u.id]
                was_running[u.id] = running[u.id]
        he = core.house_error(rooms, temps, now, settings)
        if he:
            err2 += he["weighted_rms_F"] ** 2; n_err += 1
        for r in rooms:   # each room's priority-weighted degree-minutes outside +-1 F of its target (rooms with a unit)
            pr = core.room_priority(r, now)
            if pr > 0 and r.unit and r.id in temps:
                tg = core.target_temp(r, now)
                miss_cold[r.id] = miss_cold.get(r.id, 0.0) + pr * max(0.0, tg - 1.0 - temps[r.id])
                miss_warm[r.id] = miss_warm.get(r.id, 0.0) + pr * max(0.0, temps[r.id] - tg - 1.0)
        for r in rooms:   # the dashboard's comfort share: rooms you care about with a unit of their own, weighted by priority
            pr = core.room_priority(r, now)
            if pr >= 1 and r.unit and r.id in temps:
                all_w += pr; within_w += pr * (abs(temps[r.id] - core.target_temp(r, now)) <= 1.0)
        if trace_every and minute % trace_every == 0:
            trace.append({"t": now.isoformat(),
                          "rooms": {r.id: [round(temps[r.id], 2), core.target_temp(r, now)] for r in rooms if r.id in temps},
                          "units": {u.id: [sim.mode[u.id], sim.sp[u.id], int(running[u.id])] for u in units}})
        for r in rooms:
            if core.room_priority(r, now) >= 10 and r.id in temps and temps[r.id] < core.target_temp(r, now) - 1.0:
                unserved_min += 1
                break
        if not follow and now >= next_plan:
            next_plan = now + timedelta(minutes=every_min)
            kw = dict(lagged=dict(sim.effect), fans=dict(sim.fan), comp={"h": sim.comp_min / 60},
                      unit_temps={u.id: sim.unit_temp(u.id) for u in units})
            if door_fn is not None:
                kw["doors"] = door_fn(now)
            if lm is not None:
                kw["learned"] = (lm, sh.learned_state(now, temps, actual, weather.outdoor, weather.sun))
            if scen is not None:
                kw["scenarios"] = scen.scenarios()
            t0 = time.perf_counter()
            try:
                p = planner.plan(m, rooms, units, temps, now, house, running, weather.outdoor, weather.sun, settings, **kw)
            except Exception as e:  # noqa: BLE001 - count it; the units keep what they had, as live
                fails += 1
                if not quiet:
                    print(f"  {now:%H:%M} plan failed: {type(e).__name__}: {e}", flush=True)
                p = None
            plan_s += time.perf_counter() - t0; plans += 1
            if p is not None and trace_every:
                pr3 = (p.predicted or {}).get("bedroom_3") or []
                trace.append({"t": now.isoformat(), "plan": {u: (pat[:4] if pat else pat) for u, pat in (p.pattern or {}).items()},
                              "cost": round(p.cost, 2), "comfort": round(p.comfort, 2), "reason": (p.reason or "")[:160],
                              "sp": dict(p.setpoints), "pred_b3": [round(x, 2) for x in pr3[::3][:12]],
                              "b3": round(temps.get("bedroom_3", float("nan")), 2), "run": dict(running)})
            if p is not None:
                setpoints, sleep = p.setpoints, getattr(p, "sleep", {})
                if house.mode not in ("heat", "cool"):
                    want = p.mode if p.mode != "off" else "heat"
                    benefit = 0.0 if p.mode == "off" else p.by_mode.get("off", {}).get("cost", p.cost) - p.cost
                    house, _ = core.choose_mode(benefit if want == "heat" else 0.0, benefit if want == "cool" else 0.0, house, now, settings)
                    if house.mode in ("heat", "cool"):
                        setpoints = p.by_mode[house.mode]["setpoints"]
                elif p.mode != house.mode:
                    house = core.HouseState(p.mode, now)
                for u in units:
                    if house.mode not in ("heat", "cool"):
                        cmd = core.Command("off", None, "plan")
                    elif sleep.get(u.id):
                        cmd = core.Command("off", None, "plan: fully off")
                    else:
                        cmd = core.Command(house.mode, setpoints.get(u.id), "plan")
                    # the live pipeline's calming step (core.steady_model): gentle wall units, setpoint hysteresis
                    own = [r for r in rooms if r.unit == u.id and r.id in temps]
                    ut = sim.unit_temp(u.id)
                    thermo_sp = (core.target_temp(own[0], now) + (ut - temps[own[0].id])) if (own and ut is not None) else None
                    gentle = u.id in [x.strip() for x in (getattr(settings, "steady_units", "") or "").split(",") if x.strip()]
                    if hasattr(core, "steady_model"):
                        um = m.units.get(u.id)
                        center = (core.steady_center(um, settings) if hasattr(core, "steady_center") else
                                  ((um.stop + um.coast - um.start) / 2) if (um is not None and getattr(um, "coast", 0) > 0) else None)
                        try:
                            cmd, changed, _ = core.steady_model(cmd, thermo_sp, sent.get(u.id), ut, now, settings, gentle, center=center)
                        except TypeError:   # an older controller (no band centre)
                            cmd, changed, _ = core.steady_model(cmd, thermo_sp, sent.get(u.id), ut, now, settings, gentle)
                        if changed and cmd.setpoint is not None:
                            sent[u.id] = (cmd, now)
                    out, why = guard.apply(u, cmd, running[u.id], rooms, temps, now, settings,
                                           any(v for k, v in running.items() if k != u.id))
                    held += why is not None
                    wakes += sim.mode[u.id] == "off" and out.mode in ("heat", "cool") and house.mode in ("heat", "cool")
                    sim.command(u.id, out.mode, out.setpoint)
                    if trace_every:
                        trace.append({"t": now.isoformat(), "sent": u.id, "mode": out.mode, "sp": out.setpoint, "why": why})
                    if held_fans.get(u.id):   # the live pipeline holds this unit's fan (fan_hold)
                        sim.set_fan(u.id, held_fans[u.id])
                    elif p.fans.get(u.id):
                        sim.set_fan(u.id, p.fans[u.id])
        sim.advance(1)
    short = lambda v, lim: sum(1 for x in v if x < lim)
    return {"comfort_rms_F": round(math.sqrt(err2 / n_err), 3) if n_err else None,
            "starts": starts, "starts_total": sum(starts.values()), "compressor_starts": comp_starts, "wakes": wakes,
            "miss_cold_h": {k: round(v / 60, 2) for k, v in miss_cold.items()}, "miss_warm_h": {k: round(v / 60, 2) for k, v in miss_warm.items()},
            "short_runs": {u: short(v, settings.min_run_min or 15) for u, v in runs.items()},
            "short_rests": {u: short(v, settings.min_off_min or 10) for u, v in rests.items()},
            "min_run_min": {u: round(min(v), 1) if v else None for u, v in runs.items()},
            "unserved_p10_h": round(unserved_min / 60, 2), "energy_unit_h": round(sim.energy, 2),
            "plans": plans, "plan_failures": fails, "guard_holds": held, "plan_s_mean": round(plan_s / max(1, plans), 2),
            "within": round(within_w / all_w, 3) if all_w else None, **({"trace": trace} if trace_every else {})}


def door_fn(specs):
    if not specs:
        return None
    sched = []
    for sp in specs:
        rid, hrs = sp.split(":")
        a_, b_ = (int(x) for x in hrs.split("-"))
        sched.append((rid, a_, b_))
    def f(now):
        h = now.hour
        return {rid: 0.0 if ((a_ <= h or h < b_) if a_ > b_ else (a_ <= h < b_)) else 1.0 for rid, a_, b_ in sched}
    return f


def settings_over(items):
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        cur = getattr(core.Settings(), k)
        out[k] = (v.lower() in ("1", "true", "yes")) if isinstance(cur, bool) else type(cur)(v)
    return out or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--model", required=True); ap.add_argument("--config", required=True)
    ap.add_argument("--start", required=True, help="local time the night starts (ISO), e.g. 2026-12-15T21:00")
    ap.add_argument("--hours", type=float, default=10); ap.add_argument("--every", type=int, default=15)
    ap.add_argument("--learned", action="append", default=[], help="a learned model JSON to plan with (repeatable)")
    ap.add_argument("--no-physics", action="store_true", help="don't also plan with the thermal model")
    ap.add_argument("--trace", type=int, default=0, help="also record a trace every N minutes, and every plan")
    ap.add_argument("--door-sched", action="append", default=[],
                    help="room:closed_from-closed_to (hours), e.g. bedroom_3:20-6: that door closed then, open otherwise")
    ap.add_argument("--setting", action="append", default=[], help="name=value to change for the run, e.g. min_run_shared=true")
    ap.add_argument("--truth", help="a model JSON to play the house (default: --model)")
    ap.add_argument("--out")
    a = ap.parse_args()
    m = hm.HouseModel.from_dict(json.load(open(a.model)))
    cfg = json.load(open(a.config)); cfg = cfg.get("data", cfg)
    L = lh.Log(lh.load_days(a.data))
    st = datetime.fromisoformat(a.start)
    st = st.replace(tzinfo=L.t0.tzinfo) if st.tzinfo is None else st
    res = {}
    cands = ([] if a.no_physics else [("physics", None)]) + [(os.path.basename(p), learned.LearnedHouse(json.load(open(p)))) for p in a.learned]
    for name, lm in cands:
        t0 = time.time()
        res[name] = run_night(L, m, cfg, st, a.hours, lm, a.every, quiet=False, door_fn=door_fn(a.door_sched), trace_every=a.trace,
                              settings_over=settings_over(a.setting),
                              truth=hm.HouseModel.from_dict(json.load(open(a.truth))) if a.truth else None)
        print(f"{name}: {json.dumps(res[name])}  ({time.time() - t0:.0f} s)", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
