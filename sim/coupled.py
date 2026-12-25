"""A coupled multi-room house for developing the model-based controller offline.

The "true" house is a model.HouseModel with known parameters (first floor coupled up the stairs to the bedrooms,
sun, outdoor loss), integrated minute by minute. Sensors are quantized like the real ones (H5100s in 0.18 F steps,
unit sensors in 0.5 C), units store setpoints in 0.5 C steps and run their own inverter loop, and the weather has
day-to-day variety and a real sun path for the house's latitude.

Controllers plug in with tick(sim, now): HeuristicController is today's controller (core.control_step), mirroring
the HA integration's tick; MPCController plans with optimizer.plan. run() scores them on the *true* temperatures.
Every minute can also be logged in the same shape as /config/room_climate_data rows, so tools/fit_model.py fits
simulated and real data the same way.
"""
from __future__ import annotations

import math
import os
import random
import sys
from datetime import datetime, timedelta

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "custom_components", "room_climate"))  # appended: its select.py must not shadow the stdlib select module
import core  # noqa: E402
import model as hm  # noqa: E402
import optimizer  # noqa: E402

LAT, LON = 47.68, -122.38  # the house (from its NWS weather entity)
# Assumed share of a unit's output at each fan speed (a slower fan moves less air over the coil). Unmeasured.
FAN_SCALE = {"quiet": 0.55, "low": 0.7, "medium": 0.85, "middle": 0.93, "high": 1.0, "auto": 1.0}


def sun_azimuth(t: datetime, lat=LAT, lon=LON, utc_offset_h=-7.0) -> float:
    return hm.sun_azimuth(t - timedelta(hours=utc_offset_h), lat, lon)  # sim times are naive local; model wants UTC


def sun_elevation(t: datetime, lat=LAT, lon=LON, utc_offset_h=-7.0) -> float:
    doy = t.timetuple().tm_yday
    decl = math.radians(23.44) * math.sin(2 * math.pi * (284 + doy) / 365)
    solar_hour = t.hour + t.minute / 60 - utc_offset_h + lon / 15  # local solar time (ignores the equation of time)
    ha = math.radians(15 * (solar_hour - 12))
    la = math.radians(lat)
    s = math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(ha)
    return math.degrees(math.asin(max(-1.0, min(1.0, s))))


class Weather:
    """Outdoor temperature (min ~4am, max ~3pm), cloud cover per day, sun from the real sun path."""

    def __init__(self, start: datetime, days: int, mean=55.0, swing=8.0, seed=0):
        rng = random.Random(seed)
        self.start = start.replace(hour=0, minute=0, second=0, microsecond=0)
        self.days = [(mean + rng.uniform(-5, 5), swing * rng.uniform(0.6, 1.3), rng.choice([0, 10, 30, 60, 90, 100]))
                     for _ in range(days + 3)]

    def _day(self, t):
        return self.days[min(len(self.days) - 1, max(0, (t - self.start).days))]

    def outdoor(self, t: datetime) -> float:
        mean, swing, _ = self._day(t)
        h = t.hour + t.minute / 60
        return mean + swing * math.sin(2 * math.pi * (h - 9.5) / 24)

    def cloud(self, t: datetime) -> float:
        return float(self._day(t)[2])

    def sun(self, t: datetime) -> float:
        return hm.sun_vector(sun_elevation(t), sun_azimuth(t), self.cloud(t))


def the_house() -> hm.HouseModel:
    """A plausible stand-in for the real house: first floor (air handler) open plan, bedrooms 1-2 off it, two
    minisplit bedrooms upstairs that the first floor warms up the stairs (stack effect: stronger up than down).
    Bedroom 3 faces south (warms most around midday), the Primary bedroom gets the late-afternoon sun from the west, and
    Bedroom 3's unit, idling in heat, leaks heat into it while the shared compressor runs for the others."""
    R = hm.RoomModel
    first = ["kitchen", "living_room", "dining_area"]
    rooms = {
        "kitchen": R(loss=0.035, solar=0.8, bias=0.5, heat={"air_handler": 5.0}, cool={"air_handler": 4.2},
                     coupling={"living_room": 0.8, "dining_area": 0.8}),
        "living_room": R(loss=0.035, solar=1.2, bias=0.3, heat={"air_handler": 5.0}, cool={"air_handler": 4.2},
                         coupling={"kitchen": 0.8, "dining_area": 0.8, "bedroom_1": 0.15, "bedroom_2": 0.15,
                                   "primary_bedroom": 0.04, "bedroom_3": 0.04}),
        "dining_area": R(loss=0.035, solar=0.6, bias=0.1, heat={"air_handler": 4.5}, cool={"air_handler": 3.8},
                         coupling={"kitchen": 0.8, "living_room": 0.8}),
        "bedroom_1": R(loss=0.045, solar=0.8, bias=0.1, heat={"air_handler": 4.0}, cool={"air_handler": 3.4},
                       coupling={"living_room": 0.15, "bedroom_2": 0.1}),
        "bedroom_2": R(loss=0.045, solar=0.8, bias=0.1, heat={"air_handler": 4.0}, cool={"air_handler": 3.4},
                       coupling={"living_room": 0.15, "bedroom_1": 0.1}),
        "primary_bedroom": R(loss=0.055, solar=0.6, sun_dir={"w": 1.5}, bias=0.15, heat={"minisplit_1": 7.0}, cool={"minisplit_1": 6.0},
                             coupling={"living_room": 0.12, "bedroom_3": 0.15}),
        "bedroom_3": R(loss=0.06, solar=0.5, sun_dir={"s": 3.0}, bias=0.1, heat={"minisplit_2": 7.0}, cool={"minisplit_2": 6.0},
                       leak={"minisplit_2": 2.5},  # its unit idling in heat picks up heat while the others run
                       coupling={"living_room": 0.12, "primary_bedroom": 0.15}),
    }
    fans = {k: v for k, v in FAN_SCALE.items() if v < 1}
    units = {"air_handler": hm.UnitModel(sensor_rooms=["kitchen"], fan_scale=dict(fans)),
             "minisplit_1": hm.UnitModel(sensor_rooms=["primary_bedroom"], fan_scale=dict(fans)),
             "minisplit_2": hm.UnitModel(sensor_rooms=["bedroom_3"], fan_scale=dict(fans))}
    return hm.HouseModel(rooms, units, {"source": "sim truth", "first_floor": first})


def _q(v: float, step: float) -> float:
    return round(round(v / step) * step, 2)


class CoupledSim:
    def __init__(self, truth: hm.HouseModel, start: datetime, weather: Weather, temps=None, seed=0,
                 room_step=0.18, unit_step=0.9, noise=0.03):
        self.m, self.now, self.weather = truth, start, weather
        self.temps = dict(temps or {r: 66.0 for r in truth.rooms})
        self.mode = {u: "off" for u in truth.units}
        self.sp = {u: None for u in truth.units}
        self.running = {u: False for u in truth.units}
        self.output = {u: 0.0 for u in truth.units}
        self.effect = {u: 0.0 for u in truth.units}  # output seen through each unit's lag (coil and ducts)
        self.fan = {u: "auto" for u in truth.units}
        self.fan_changes = 0
        self.room_step, self.unit_step, self.noise = room_step, unit_step, noise
        self.rng = random.Random(seed)
        self.starts = 0
        self.door_fn = None  # now -> {room id: how open its door is, 0..1}; None: every door counted open
        self.comp_min = 0  # minutes the compressor has been running (for rooms with a start-up pulse)
        self.energy = 0.0  # full-output unit-hours
        self.commands = 0
        # Optional unmeasured disturbance per room (doors, people): room id -> (tau h, sigma F/h, mean day, mean night),
        # extra F/h wandering as an Ornstein-Uhlenbeck process (see particles.py). None: none (the default).
        self.dist, self.dval = None, {}
        # Optional start-up on waking: unit id -> (chance, minutes). Switched from off to heat/cool, the real units start their
        # compressor whatever the room needs in most wakes (12-22, the log since 12-01: 86% / 76% / 59% for the air handler /
        # Primary / Davis's Room, runs a median 20 / 19 / 7 min). None: the unit only follows its band (the default).
        self.wake, self.forced, self.wake_rng = None, {}, random.Random(seed + 7919)
        self.since = {}  # unit id -> hours since it last ran (after-run leaks)

    # --- what the controller can do and see ---
    def command(self, uid: str, mode: str, setpoint_f=None):
        if mode != self.mode[uid]:
            if self.wake and self.mode[uid] == "off" and mode in ("heat", "cool") and uid in self.wake:
                p_, mins = self.wake[uid]
                if self.wake_rng.random() < p_:
                    self.forced[uid] = mins
            self.mode[uid] = mode
            self.commands += 1
        if setpoint_f is not None:
            stored = core.stored_setpoint_c(setpoint_f) * 1.8 + 32  # 0.5 C steps, like the real units
            if self.sp[uid] is None or abs(stored - self.sp[uid]) > 0.01:
                self.sp[uid] = stored
                self.commands += 1

    def set_fan(self, uid: str, fan):
        if fan is not None and fan != self.fan[uid]:
            self.fan[uid] = fan
            self.fan_changes += 1

    def reading(self, rid: str) -> float:
        return _q(self.temps[rid] + self.rng.gauss(0, self.noise), self.room_step)

    def unit_temp(self, uid: str):
        r = hm.unit_reading(self.m, uid, self.temps)
        return None if r is None else _q(r, self.unit_step)

    def action(self, uid: str) -> str:
        if self.mode[uid] not in ("heat", "cool"):
            return "off"
        y = self.output[uid]
        return "heating" if y > 0 else "cooling" if y < 0 else "idle"

    # --- physics ---
    def advance(self, minutes: int = 1):
        for _ in range(minutes):
            for uid, u in self.m.units.items():
                was = self.running[uid]
                y, self.running[uid] = hm.unit_output(u, self.mode[uid], self.sp[uid], hm.unit_reading(self.m, uid, self.temps), was)
                if self.forced.get(uid, 0) > 0:
                    if self.mode[uid] in ("heat", "cool"):   # the start-up run after a wake: full output, then the band again
                        y, self.running[uid] = (1.0 if self.mode[uid] == "heat" else -1.0), True
                        self.forced[uid] -= 1
                    else:
                        self.forced[uid] = 0
                y *= hm.fan_factor(u, self.fan[uid])
                self.starts += (not was) and self.running[uid]
                self.output[uid] = y
                self.effect[uid] = hm.lag(u, self.effect[uid], y, 1 / 60)
                self.energy += abs(y) / 60
            leaks = hm.leak_inputs(self.mode, self.running, self.output, self.m.units)
            on = any(abs(y) > 1e-9 for y in self.output.values())
            pulse = ({rid: math.exp(-(self.comp_min + 0.5) / (r.leak_pulse_tau_h * 60)) for rid, r in self.m.rooms.items()
                      if r.leak_pulse and r.leak_pulse_tau_h > 0} if on else None)
            self.comp_min = self.comp_min + 1 if on else 0
            offs = None
            if self.dist:
                night = self.now.hour >= 22 or self.now.hour < 7
                for rid, (tau, sig, mu_d, mu_n) in self.dist.items():
                    mu = mu_n if night else mu_d
                    a = math.exp(-(1 / 60) / tau)
                    self.dval[rid] = mu + a * (self.dval.get(rid, mu) - mu) + sig * math.sqrt(1 - a * a) * self.rng.gauss(0, 1)
                offs = dict(self.dval)
            d = hm.derivative(self.m, self.temps, self.weather.outdoor(self.now), self.weather.sun(self.now), self.effect,
                              leaks, pulse=pulse, offsets=offs, after=self.since or None,
                              doors=self.door_fn(self.now) if self.door_fn else None)
            self.since = {u: (0.0 if self.output[u] > 1e-9 else (None if self.since.get(u) is None else self.since[u] + 1 / 60))
                          for u in self.m.units}
            for rid, v in d.items():
                self.temps[rid] += v / 60
            self.now += timedelta(minutes=1)

    def row(self, rooms) -> dict:
        """One minute in the shape of the HA long-term log."""
        t = self.now
        return {"t": t.isoformat(), "outdoor": round(self.weather.outdoor(t), 2),
                "weather": {"cloud": self.weather.cloud(t)}, "sun": {"elev": round(sun_elevation(t), 2), "az": round(sun_azimuth(t), 2)},
                "rooms": {r.id: {"temp": self.reading(r.id), "target": core.target_temp(r, t), "prio": core.room_priority(r, t),
                                 "unit": r.unit} for r in rooms if r.id in self.temps},
                "units": {u: {"state": self.mode[u], "sp": None if self.sp[u] is None else round(self.sp[u], 1),
                              "action": self.action(u), "temp": self.unit_temp(u), "fan": self.fan[u]} for u in self.m.units}}


class HeuristicController:
    """Today's controller, as the HA integration runs it each tick."""

    name = "heuristic"

    def __init__(self, rooms, units, settings=core.Settings()):
        self.rooms, self.units, self.s = rooms, units, settings
        self.house, self.states, self.hist, self.sent, self.prev_busy, self.last_good = core.HouseState(), {}, {}, {}, set(), {}
        self.drives, self.zone_hist, self.run_start, self.coast, self.vote = {}, {}, {}, {}, {}
        self.kp = {}  # unit id -> outer-loop gain (from a model's learned effects; default gain when empty)
        self.lead = {}  # unit id -> look-ahead minutes (a model's learned lag; default lead when empty)

    def tick(self, sim: CoupledSim, now: datetime):
        readings, predicted = {}, {}
        for r in self.rooms:
            if r.id not in sim.temps:
                continue
            got, self.last_good[r.id] = core.hold_reading((sim.reading(r.id), now), self.last_good.get(r.id), now, self.s)
            readings[r.id] = got
            h = self.hist.setdefault(r.id, [])
            h.append((now, got[0]))
            del h[:max(0, next((k for k, (t, _) in enumerate(h) if core.elapsed(now, t) <= self.s.history_s), len(h)))]
            predicted[r.id] = core.predict(h, now, self.s)
        busy = {u.id for u in self.units if sim.action(u.id) in ("heating", "cooling")}
        for u in self.units:
            if (u.id in busy) != (u.id in self.prev_busy):
                for r in self.rooms:
                    if r.unit == u.id and self.hist.get(r.id):
                        self.hist[r.id] = self.hist[r.id][-1:]
                        predicted[r.id] = None
        self.prev_busy = busy
        coasting = set()  # as Manager.async_tick
        for u in self.units:
            res = core.weighted_error([r for r in self.rooms if r.unit == u.id], readings, now, self.s)
            room_now = None if res is None else res[1]
            if u.id in busy:
                self.run_start.setdefault(u.id, now)
                self.coast.pop(u.id, None)
            elif u.id in self.run_start:
                run_s = core.elapsed(now, self.run_start.pop(u.id))
                self.coast[u.id] = {"until": core.coast_until(now, run_s, self.lead.get(u.id) or 0.0, self.s), "room": room_now}
            if core.still_coasting(self.coast.get(u.id), now, room_now, self.s):
                coasting.add(u.id)
        k = 1.0 - math.exp(-1.0 / max(0.1, self.s.vote_smooth_min))  # as Manager.async_tick
        for rid, (val, _t) in readings.items():
            self.vote[rid] = val if rid not in self.vote else self.vote[rid] + (val - self.vote[rid]) * k
        cmds, self.house, info = core.control_step(self.units, self.rooms, readings, predicted,
                                                   {u.id: sim.unit_temp(u.id) for u in self.units}, self.states, self.house,
                                                   now, self.s, {}, busy, sim.weather.outdoor(now), coasting, dict(self.vote))
        for u in self.units:
            if self.s.drive:  # same outer loop as Manager.async_tick
                c = cmds[u.id]
                h = self.zone_hist.setdefault(u.id, [])
                if c.room is not None:
                    h.append((now, c.room))
                    del h[:max(0, len(h) - 60)]
                cmd, self.drives[u.id], changed = core.drive(c, self.drives.get(u.id), core.slope(h, now, self.s.drive_slope_s),
                                                             self.kp.get(u.id, self.s.drive_kp), u, now, self.s,
                                                             self.lead.get(u.id), core.max_push_for(u.id, None, self.s))
            else:
                cmd, changed = core.stabilize(cmds[u.id], self.sent.get(u.id), now, self.s)
            if changed and cmd.setpoint is not None:
                self.sent[u.id] = (cmd, now)
            state = self.states.setdefault(u.id, core.UnitState())
            if not (cmd.setpoint is None and cmd.mode == state.mode):  # same rule as Manager._send
                sim.command(u.id, cmd.mode, cmd.setpoint)
                sim.set_fan(u.id, cmd.fan)
            self.states[u.id] = core.apply(state, cmd, now)
            if core.regime_changed(state, self.states[u.id]):
                for r in self.rooms:
                    if r.unit == u.id and self.hist.get(r.id):
                        self.hist[r.id] = self.hist[r.id][-1:]
        return self.house.mode


class MPCController:
    """Plans every `every_min` with optimizer.plan on `model` (the truth, or one fitted from logs). Setpoints still go
    through core.stabilize, and leaving "off" still needs core's confirmation, so the safety rules are unchanged."""

    name = "mpc"

    def __init__(self, rooms, units, model: hm.HouseModel, settings=core.Settings(), ps=optimizer.PlanSettings(),
                 every_min=10, observer=None, confirm_plans=1, name="mpc"):
        self.rooms, self.units, self.m, self.s, self.ps, self.every = rooms, units, model, settings, ps, every_min
        self.house, self.sent, self.next_at, self.last_plan = core.HouseState(), {}, None, None
        self.targets, self.drives, self.zone_hist = {}, {}, {}
        self.observer, self.confirm, self.votes, self.name = observer, confirm_plans, 0, name  # see observer.py, mpc.py

    def _drive(self, sim: CoupledSim, now: datetime):
        """Every minute: the outer loop turns the planned targets into setpoints, as Manager.async_tick does."""
        if self.house.mode not in ("heat", "cool"):
            return
        for u in self.units:
            mine = [r for r in self.rooms if r.unit == u.id and r.id in sim.temps]
            if not mine or self.targets.get(u.id) is None:
                continue
            res = core.weighted_error(mine, {r.id: (sim.reading(r.id), now) for r in mine}, now, self.s)
            if res is None:
                continue
            room = res[1]
            ut = sim.unit_temp(u.id)
            off = 0.0 if ut is None else max(-self.s.max_offset, min(self.s.max_offset, ut - room))
            h = self.zone_hist.setdefault(u.id, [])
            h.append((now, room))
            del h[:max(0, len(h) - 60)]
            eff = [self.m.rooms[r.id].heat.get(u.id, 0.0) for r in mine if r.id in self.m.rooms]
            kp = core.drive_gain(sum(eff) / len(eff) if eff else None, self.s)
            cmd = core.Command(self.house.mode, None, "", True, None, self.targets[u.id], room, off)
            lag = self.m.units[u.id].lag_h * 60 if u.id in self.m.units else 0.0
            cmd, self.drives[u.id], _ = core.drive(cmd, self.drives.get(u.id), core.slope(h, now, self.s.drive_slope_s),
                                                   kp, u, now, self.s, lag if lag > 0 else None,
                                                   core.max_push_for(u.id, sum(eff) / len(eff) if eff else None, self.s))
            sim.command(u.id, cmd.mode, cmd.setpoint)
            sim.set_fan(u.id, cmd.fan)

    def _observe(self, sim: CoupledSim, now: datetime):
        if self.observer is None:
            return
        temps = {r.id: sim.reading(r.id) for r in self.rooms if r.id in sim.temps and r.id in self.m.rooms}
        actual = {u.id: {"mode": sim.mode[u.id], "setpoint": sim.sp[u.id], "running": sim.action(u.id) in ("heating", "cooling"),
                         "fan": sim.fan[u.id]} for u in self.units}
        self.observer.update(self.m, now, temps, actual, sim.weather.outdoor(now), sim.weather.sun(now), dict(sim.effect),
                             None, {"h": sim.comp_min / 60})

    def tick(self, sim: CoupledSim, now: datetime):
        self._observe(sim, now)
        if self.next_at is not None and now < self.next_at:
            if self.s.drive:
                self._drive(sim, now)
            return self.house.mode
        self.next_at = now + timedelta(minutes=self.every)
        temps = {r.id: sim.reading(r.id) for r in self.rooms if r.id in sim.temps and r.id in self.m.rooms}
        n = int(round(self.ps.horizon_h * 60 / self.ps.step_min))
        ts = [now + timedelta(minutes=self.ps.step_min * k) for k in range(n)]
        running = {u.id: sim.action(u.id) in ("heating", "cooling") for u in self.units}
        if self.s.drive:
            now_sp = dict(self.targets)
        else:
            now_sp = {u.id: (self.sent[u.id][0].setpoint if u.id in self.sent else None) for u in self.units}
        fw = getattr(sim.weather, "w", sim.weather)  # the forecast: without the plant's own weather error
        p = optimizer.plan(self.m, self.rooms, self.units, temps, now, self.house, now_sp, running,
                           [fw.outdoor(t) for t in ts], [fw.sun(t) for t in ts], self.s, self.ps,
                           drives=dict(self.drives) if self.s.drive else None, lagged=dict(sim.effect),
                           fans=dict(sim.fan), comp={"h": sim.comp_min / 60},
                           **(self.observer.corrections() if self.observer else {}))
        self.last_plan = p
        setpoints = p.setpoints
        if self.house.mode not in ("heat", "cool"):
            # Starting from off: the "demand" is how much better the best mode is than staying off, and it goes
            # through the same start threshold and 10-minute confirmation as today's controller.
            want = p.mode if p.mode != "off" else "heat"
            benefit = 0.0 if p.mode == "off" else p.by_mode["off"]["cost"] - p.cost
            self.house, _ = core.choose_mode(benefit if want == "heat" else 0.0, benefit if want == "cool" else 0.0,
                                             self.house, now, self.s)
            if self.house.mode not in ("heat", "cool"):
                return self.house.mode
            setpoints = p.by_mode[self.house.mode]["setpoints"]
        elif p.mode != self.house.mode:
            self.votes += 1
            if self.votes >= self.confirm:
                self.house, self.votes = core.HouseState(p.mode, now), 0
            elif self.house.mode in p.by_mode:
                setpoints = p.by_mode[self.house.mode]["setpoints"]
        else:
            self.votes = 0
        if self.s.drive:
            self.targets = dict(setpoints)
            self._drive(sim, now)
            return self.house.mode
        for u in self.units:
            sp = setpoints.get(u.id)
            cmd = core.Command(self.house.mode, sp, p.reason, True, sp)
            cmd, changed = core.stabilize(cmd, self.sent.get(u.id), now, self.s)
            if changed and cmd.setpoint is not None:
                self.sent[u.id] = (cmd, now)
            sim.command(u.id, cmd.mode, cmd.setpoint)
        return self.house.mode


def run(truth: hm.HouseModel, rooms, units, controller, start: datetime, days: float, weather: Weather,
        settings=core.Settings(), temps=None, log=None, seed=0, sim=None) -> dict:
    """Run `controller` on the true house; score on the true temperatures. `log`: list to append minute rows to.
    `sim`: a ready simulated house (e.g. sim/disturbed.py's) instead of the default."""
    sim = sim or CoupledSim(truth, start, weather, temps=temps, seed=seed)
    scored = [r for r in rooms if r.unit is not None and r.id in truth.rooms]
    disc, out_min, switches, last_mode = {r.id: 0.0 for r in scored}, {r.id: 0 for r in scored}, 0, None
    worst = {r.id: 0.0 for r in scored}
    signed = {r.id: 0.0 for r in scored}  # minutes x (temp - target): which side rooms miss on
    for _ in range(int(days * 1440)):
        now = sim.now
        mode = controller.tick(sim, now)
        if mode in ("heat", "cool") and last_mode in ("heat", "cool") and mode != last_mode:
            switches += 1
        if mode in ("heat", "cool"):
            last_mode = mode
        if log is not None:
            log.append(sim.row(rooms))
        sim.advance(1)
        for r in scored:
            t, tgt, w = sim.temps[r.id], core.target_temp(r, now), core.room_priority(r, now)
            disc[r.id] += optimizer.band_cost(t, tgt, w, settings) / 60
            bl, ab = core.room_band(w, settings)
            dev = max((tgt - bl) - t, t - (tgt + ab), 0.0)
            out_min[r.id] += dev > 0
            worst[r.id] = max(worst[r.id], dev)
            signed[r.id] += t - tgt
    return {"controller": controller.name, "discomfort": round(sum(disc.values()), 2),
            "by_room": {k: round(v, 2) for k, v in disc.items()},
            "hours_outside_band": {k: round(v / 60, 1) for k, v in out_min.items()},
            "worst_F": {k: round(v, 2) for k, v in worst.items()},
            "mean_vs_target_F": {k: round(v / max(1, int(days * 1440)), 2) for k, v in signed.items()},
            "mode_switches": switches, "compressor_starts": sim.starts, "commands": sim.commands,
            "energy_unit_h": round(sim.energy, 1)}


def rooms_units_from_config(cfg: dict, truth: hm.HouseModel):
    """core.Room/Unit objects from a Room Climate config (the HA store or room_climate/get), keeping the real
    schedules and priorities, for the rooms the simulated house has. Every simulated room gets its own sensor."""
    rooms = []
    for d in cfg["rooms"]:
        if d["id"] not in truth.rooms or not d.get("unit"):
            continue
        rooms.append(core.Room(
            id=d["id"], name=d.get("name", d["id"]), unit=d["unit"], sensor=f"sim.{d['id']}",
            priority=int(d.get("priority", 3)), default_temp=float(d.get("default_temp", 68)),
            schedule=[core.ScheduleEntry(list(e["days"]), e["start"], float(e["temp"])) for e in d.get("schedule", [])],
            priority_schedule=[core.PriorityEntry(list(e["days"]), e["start"], int(e["priority"]))
                               for e in d.get("priority_schedule", [])],
            floor=int(d.get("floor", 1))))
    units = [core.Unit(u["id"], f"climate.{u['id']}", float(u.get("min_setpoint", 61)), float(u.get("max_setpoint", 88)))
             for u in cfg["units"] if u["id"] in truth.units]
    return rooms, units


def settings_from_config(cfg: dict) -> core.Settings:
    return core.settings_from(cfg.get("settings_effective") or cfg.get("settings"))
