"""Pure control logic (no Home Assistant imports). All temperatures are degrees F.

A *room* has a wifi sensor, a target (from its schedule) and a priority (fixed, or from its priority schedule).
A *unit* is a Mitsubishi climate entity serving one or more rooms. The
controller picks one house-wide mode (the units share an outdoor compressor) from
the rooms' current and predicted temperatures, then holds each unit at its rooms'
target. Setpoints and modes change rarely and gently so the inverter can modulate
instead of stopping and starting.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Optional

MIN_PRIORITY, MAX_PRIORITY = 0.0, 100.0  # a room's weight: the exchange rate between rooms' errors (was 1..5)
# Weight 0 is "don't care": the room's comfort costs nothing and it doesn't count toward the house's heat/cool choice;
# only the wide dont_care_floor/ceiling still hold (a room nobody is using). The card offers three tiers:
# don't care (0), care (2) and really care (10); any other weight still works as before.
FLOOR_NAMES = {1: "Basement", 2: "First floor", 3: "Second floor"}  # shown on the wall screen
WEIGHT_LADDER = (0, 2, 10)  # the priority tiers the wall screen offers (the card has its own copy of this, LADDER)
PRIORITY_TIERS = ("Don't care", "Care", "Really care")  # their names, in the same order


@dataclass
class ScheduleEntry:
    days: list[int]  # 0=Monday .. 6=Sunday
    start: str  # "HH:MM"
    temp: float

    def minutes(self) -> int:
        h, m = self.start.split(":")
        return int(h) * 60 + int(m)


@dataclass
class PriorityEntry:
    """From `start` on these days the room has this priority (until the next entry). Steps, no glide."""
    days: list[int]
    start: str
    priority: int

    def minutes(self) -> int:
        h, m = self.start.split(":")
        return int(h) * 60 + int(m)


@dataclass
class Room:
    id: str
    name: str
    unit: Optional[str]  # None = monitor-only (sensor shown, never drives a unit)
    sensor: Optional[str] = None
    priority: int = 3  # used when no priority schedule entry applies
    default_temp: float = 68.0
    schedule: list[ScheduleEntry] = field(default_factory=list)
    priority_schedule: list[PriorityEntry] = field(default_factory=list)  # e.g. bedrooms low during the day
    hold_temp: Optional[float] = None  # manual override ...
    hold_until: Optional[datetime] = None  # ... until this time (None = until next schedule change)
    hold_priority: Optional[float] = None  # a manual weight, held for the same time as hold_temp
    floor: int = 1
    shape: dict = field(default_factory=dict)  # {"x","y","w","h"} on a 0-100 map grid


@dataclass
class Unit:
    id: str
    entity: str
    min_setpoint: float = 61.0
    max_setpoint: float = 88.0


@dataclass
class Settings:
    # Comfort band around each room's target: inside it a room is "fine" and asks for nothing.
    # Comfort leans cool: the household would rather add a sweater than be too warm. So the band sits mostly below the
    # target, a miss above it costs `warm_weight` times a miss below, and heating aims `aim_offset` under the target.
    band_below: float = 1.5
    band_above: float = 1.0
    # How far to trust a register's or door's reported state (the owner says about half of them are right at any time):
    # right after the owner sets or confirms one it is `fresh`, and decays towards `floor` with time constant `tau_h`.
    opening_conf_floor: float = 0.5
    opening_conf_fresh: float = 0.95
    opening_conf_tau_h: float = 24.0
    explore_dither_f: float = 0.0  # small logged setpoint nudge on model-run units (0: off; the owner sets its size)
    explore_block_min: int = 45  # each nudge holds this long
    explore_max_err_f: float = 1.0  # only while every room the unit serves is within this of its target
    explore_skip_rooms: str = "bedroom_3"  # comma-separated: never nudge a unit serving these rooms
    explore_seed: int = 1  # the nudges are a fixed function of (seed, unit, block): reproducible from the log
    residual_mode: str = "shadow"  # the learned residual on the thermal model: "off" | "shadow" (computed, shown) | "on" (planner uses it)
    learned_require_gate: bool = True  # load a learned model only if the mini PC's nightly gate passed it (meta.gate.pass)
    learned_rollback: bool = True  # live drift monitor: a learned model whose 2 h errors drift is swapped for the previous one, then physics
    observer_on: bool = False  # the planner's feedback (observer.py): per-room drift and per-unit gain corrections learned online
    #                            (offset-free MPC); 2026-10-29 simulator: joint planner discomfort 32.8 -> 25.8
    experiment_auto_offsets: str = "0,3,-3"  # the auto-mode experiment's setpoints, F from each unit's room target, one block each
    experiment_auto_level_min: int = 40
    experiment_feed_off: bool = True  # in experiments, switch off the room-sensor feed of units that are idle (their own inlet sensor is then readable)
    experiment_vane_units: str = ""  # comma-separated unit ids whose solos sweep the vertical vane (at fan auto) instead of the fan
    experiment_focus: str = "air_handler"  # the unit an experiment spends the most time on (experiment.py): the weakest model
    # What the joint planner charges for cycling (cost units of its comfort cost): per indoor-unit start, per start of the shared
    # compressor, and for changing what a unit is doing now (run/off/sleep, then gap/fan). Raised 2.5x on 2026-11-10 (they were 0.6 /
    # 1.6 / 0.4 / 0.08) after Bedroom 3 averaged 3-minute runs; the simulator: compressor starts -7% for +34% discomfort.
    # The planner's actuator is each unit's setpoint (target + an offset it chooses), in the hvac mode WE set (heat or cool): the
    # units' own AUTO mode did not switch between heating and cooling in the 11-12 experiment, so the mode is ours to set.
    unit_fan_auto: bool = True  # units under model control keep their fan on "auto": the unit scales it with how hard it is working
    # Units under model control held on a fixed fan instead of auto ("unit:fan,..."): an oversized unit in a small room on
    # quiet makes one long gentle run instead of a short full blast (12-20 test on minisplit_2: a 36 min run, the room up
    # ~5 F/h, against ~10-15 F/h and 13 min runs on auto).
    fan_hold: str = ""
    fan_hold_prior: float = 0.4  # a held fan's output as a share of auto's until the nightly fit has learned it (12-20 test)
    # Share of the unit's thermostat band centre the gentle cap takes off the setpoint (1: the whole centre, as fitted on
    # auto-fan runs; a quiet fan overshoots less, so less is needed).
    steady_center_frac: float = 1.0
    # Scale a room's fitted leak term (heat through its idle unit from the shared compressor), "room:factor,...": the fit
    # overstates it for bedroom_3 (7.0 F/h; 4.5 forecasts better on Dec 7-13 and 14-20, 2 h error 1.46 -> 1.36 F), which
    # made the planner count on heat that didn't come and leave the room cold.
    leak_room_scale: str = ""
    # Planning over plausible houses (particles.py): how many (0: off, plan on the fitted model alone), how much the
    # fit's parameter uncertainty is widened (variance factor; 1000 gave honest, slightly wide forecast ranges on two held-out weeks with 14-day fits,
    # tools/uncertainty_lab.py), and how much extra the worst fifth of outcomes counts (0: plain expected cost).
    scenarios: int = 0
    scenario_inflate: float = 1000.0
    scenario_risk: float = 0.0
    setpoint_actuator: bool = True
    model_predictor: str = "learned"  # what the joint planner predicts with: "learned" (learned.py, when its file is loaded) or "physics"
    auto_hvac: bool = False  # send hvac mode "auto" instead of heat/cool with the setpoint (it will not switch modes for us)
    joint_unit_start_cost: float = 1.5
    joint_compressor_start_cost: float = 4.0
    joint_hold_class_cost: float = 1.0
    joint_hold_detail_cost: float = 0.2
    # Switching a unit from fully off back on starts its compressor within 5 min in most wakes (12-22, the log since 12-01: 59% Davis's
    # Room, 76% Primary, 86% air handler; Davis's runs then a median 7 min), whatever the room needs. The planner counts that share of a
    # start for each wake (0: off). Without it a sleep -> heat -> sleep cycle looked nearly free: 10 off->on overnight 12-21/22.
    joint_wake_start_prob: float = 0.7
    # The planner's look-ahead as block lengths in minutes ("" = joint.JointSettings' 15,15,15,15,30,30: two hours) and its cost per
    # hour of full unit output (comfort and starts are in the same units). With two hours it can't see a morning target in time to
    # warm a slow room for it, and with ~0 energy cost it has no reason to let an unused room coast: the schedule had to do both.
    joint_block_min: str = ""
    # The setpoint offsets from a unit's rooms' target the planner may choose ("" = joint.JointSettings' -3,-1.5,0,1.5,3). The air
    # handler reads the kitchen: at +3 with the kitchen on target it gives ~75% output, so full output (all a cold living room can
    # get) was never a choice. Offsets are clamped to each unit's setpoint range.
    joint_sp_levels: str = ""
    joint_energy_cost: float = 0.02
    model_gate_skip_rooms: str = ""  # the owner's call (2026-11-05): rooms whose live 60/120-min score checks the readiness gate skips
    model_gate_skip_fit: bool = False  # the owner's call (2026-10-28 trial of the joint planner): hand units to the model although
    #                                    the latest fit doesn't beat 'nothing changes' on every room (the live per-room scores still count)
    model_planner: str = "optimizer"  # what units under "model" control follow: "optimizer" (setpoint targets + the outer loop) or
    #                                   "joint" (joint.py: run / fan / fully off per unit, no outer loop; replans every 5 min)
    joint_shadow: bool = True  # also run the joint run/fan planner beside the planner, shadow only (nothing sent): mpc.py
    band_min_scale: float = 0.0  # ...but never below this fraction of the global band (a tight band makes the house flip heat/cool)
    band_by_weight: bool = True  # scale a room's dead zone by its allowed error (1/sqrt(weight)): a heavy room is held tighter
    warm_weight: float = 2.0
    aim_offset: float = 0.5
    # House-wide hard limits: a room past these outweighs any priority.
    floor: float = 63.0  # below every schedule's night target, so a target at 65 doesn't sit on the hard limit
    ceiling: float = 72.0
    # The cycling guard (cycle_guard): what every model-run unit must respect, whatever the planner asks. 0 turns
    # each part off. Starts and stops are the compressor's (hvac_action heating/cooling), not commands.
    min_run_min: float = 15.0   # once a unit starts, nothing we send may stop it for this long
    # The run/rest locks only while the change would start or stop the shared outdoor compressor: stopping one unit while
    # another keeps the compressor running (or starting one while it runs) costs it no start. Off: lock every unit.
    min_run_shared: bool = False
    joint_tail_min: int = 0   # JointSettings.tail_min: after the horizon, roll on this long (costed, not shown); 0 = off
    joint_tail_policy: str = "target"   # JointSettings.tail_policy
    joint_commit_cost: float = 0.0   # JointSettings.commit_cost: fee for still putting off a scheduled change once it is due
    # The planner on the mini PC (tools/planner_service.py): units listed here take its decisions (room_climate/external_plan)
    # while its last plan is under external_stale_s old; otherwise (or if it's never sent one) the Green's own planner,
    # which keeps running, decides as before. The cycling guard applies to both. "" = the Green plans every unit.
    external_units: str = ""
    external_stale_s: int = 900
    min_off_min: float = 10.0   # once it stops, nothing we send may start it for this long
    max_starts_h: int = 3       # and nothing we send may start it a 4th time within an hour
    dont_care_floor: float = 55.0    # the hard limits for a room at weight 0 ("don't care"): only protect the house
    dont_care_ceiling: float = 80.0
    hard_weight: float = 20.0
    # Prediction: project each room's recent trend this far ahead.
    horizon_s: int = 2700
    history_s: int = 1800
    max_predicted_change: float = 3.0
    # House mode switching (heat <-> cool): only when the other side is clearly worse, and not too often.
    min_mode_s: int = 1200
    switch_confirm_s: int = 600  # the other mode must stay clearly better this long before switching
    switch_ratio: float = 1.5
    switch_margin: float = 0.5
    # How the house picks heat vs cool. "accumulate": switch once the cost of staying, added up over time (and fading
    # with switch_leak_min), passes switch_acc; leave "off" once the need adds up to start_acc. One threshold instead of
    # ratio/margin/confirm/minimum-time, and a short spike barely adds up (with readings smoothed over 10 min: Bedroom
    # 3's coasts 0.3-0.4, the midday sun on it 6-7, a cold first floor at 6am 23). "thresholds": the older rules (start_cost, ratio, margin,
    # switch_confirm_s, min_mode_s). Either way the vote reads each room smoothed over vote_smooth_min, not a trend.
    switch_mode: str = "accumulate"
    switch_acc: float = 3.0  # was 1.5 (Oct 16-18); 5 (10-26) held the house in cool 2 h with a weight-2 room 2.4 F under, so 3
    start_acc: float = 0.5
    switch_leak_min: float = 60.0
    switch_min_s: int = 600  # compressor protection: at least this long in a mode before reversing
    vote_smooth_min: float = 5.0
    vote_exclude_coast: bool = False  # the older patch: rooms coasting after their unit stops sit out the vote
    model_fallback: bool = True  # hand units under model control back to Room Climate when the model stops predicting well
    # (off: they stay on the model, and a notification says it isn't ready; the owner's call)
    screen_hold_hours: str = "1,2,4,8"  # the wall screen's four hold buttons (comma-separated hours)
    screen_temp_min: float = 55.0  # the wall screen's temperature range
    screen_temp_max: float = 85.0
    allowable_ref_f: float = 1.0  # the error (F) a weight-1 room may have: larger counts comfort for less against cycling/energy
    min_cost: float = 0.05  # demand below this counts as comfortable
    start_cost: float = 1.0  # demand needed to leave "off" (then confirmed for switch_confirm_s like any mode switch)
    max_offset: float = 6.0  # clamp on sensor-vs-unit-sensor compensation
    # Inverter efficiency: keep setpoints steady so the compressor modulates instead of stopping and starting.
    setpoint_min_change: float = 1.0  # ignore setpoint moves smaller than this (F)
    # Calmer planner commands (steady_model): the planner's setpoints, like the thermostat's, change only for a reason.
    model_steady: bool = True
    steady_min_change: float = 1.0  # a planner setpoint move smaller than this is held (F)...
    steady_min_interval_s: int = 1800  # ...and so is any move within this long of the last one, unless it flips run <-> rest
    steady_units: str = "minisplit_1,minisplit_2"  # units that heat at a gentle setpoint: at most the room's own target
    steady_push_f: float = 0.5  # (corrected for the unit's sensor) plus this, never a 3-4 F push
    setpoint_min_interval_s: int = 900  # at most one setpoint change per unit this often (mode changes excepted)
    # Outer loop (see drive): set each unit's setpoint relative to its room so it pushes gently, instead of sending
    # the target and letting the unit blast at full output until it overshoots. Off = the old fixed-setpoint behaviour.
    drive: bool = True
    drive_tau_min: float = 40.0  # how fast the loop closes on target; each unit's gain follows from its learned effect
    drive_kp: float = 1.0  # gain (F of setpoint push per F of error) when the model has nothing learned for a unit
    drive_kp_min: float = 0.3
    drive_kp_max: float = 1.0  # 1 = never push past the target on P alone: gentler than today even for a weak unit
    drive_ti_min: float = 90.0  # integral time: removes the steady-state shortfall a pure P loop would leave
    drive_i_max: float = 2.0  # cap on the integral's share of the push (anti-windup)
    drive_lead_min: float = 10.0  # act on where the room will be this far ahead (anticipates the coast after a stop);
    #                               a unit's learned lag replaces it
    drive_max_push: float = 2.0  # setpoint at most this far past the room reading: limits the blast of hot/cold air
    # Per unit, for rooms that respond very differently: "unit:F,unit:F". A unit not listed gets a push limit from its
    # learned effect (so it moves its rooms at most drive_max_rate F/h), else drive_max_push.
    drive_max_push_units: str = "air_handler:4,minisplit_2:1"
    drive_max_rate: float = 4.0
    drive_push_cap: float = 4.0  # never more than this, set or learned
    drive_stop_push: float = 2.0  # setpoint this far behind the reading to make the unit stop (it idles ~1 C past it)
    drive_off: float = 0.5  # stop the unit once the room is predicted this far past target
    drive_restart: float = 0.6  # once stopped, restart only when the room is predicted this far short of target
    drive_slope_s: int = 600  # the room's rate of change from this much history
    # After a unit stops, its rooms keep moving on its leftover heat (Bedroom 3: +2.4 F in 12 min). For this long (or 3x
    # the unit's learned lag, if longer) that's the unit's own coast: those rooms don't vote on heat vs cool, and the
    # loop restarts the unit only on the reading itself, not on a trend. Otherwise the coast feeds back as a disturbance
    # and the house goes round a heat/cool limit cycle.
    drive_coast_min: float = 20.0
    drive_coast_run_x: float = 2.0  # ...but no longer than this many times the run that caused it (a 1-min run: 2 min)
    drive_coast_rise: float = 1.5  # ...and over once the room has moved this far since the stop: that's not the coast
    drive_min_interval_s: int = 300  # at most one setpoint change per unit this often (starts and stops excepted)
    drive_min_change: float = 0.7  # ignore setpoint moves smaller than this (most of a 0.5 C step)
    # Fan speed, the loop's second output (units listed here only; others keep whatever fan they're set to). A gentle
    # push runs the fan low: less capacity at the compressor's lowest speed, so a strong unit in a small room runs
    # longer and softer instead of in short blasts, and less draft near it. A hard push steps the fan up; a room far
    # from target gets the unit's own auto fan.
    fan_units: str = "minisplit_1,minisplit_2"  # comma-separated unit ids
    fan_levels: str = "quiet,low,medium"  # slowest first, for pushes up to 1/3, 2/3 and the rest of drive_max_push
    fan_far: float = 2.0  # room predicted this far short of target: auto fan
    fan_min_interval_s: int = 600  # at most one fan change per unit this often (going to auto excepted)
    # Reading older than this is ignored. Long, because Bluetooth sensors (e.g. Govee) only update when the value
    # changes; a sensor that really drops out goes unavailable instead.
    stale_s: int = 7200
    # A sensor that goes unavailable (Bluetooth sensors drop out for seconds to minutes) keeps its last reading this
    # long before the room counts as having no reading.
    dropout_grace_s: int = 900
    # Free cooling/heating (off by default): when it's at least this much colder outside than a room, a room merely
    # above its comfort band is left to cool off on its own, so only the hard ceiling asks for cooling (mirrored for
    # heat on hot days). Off because a schedule drop to a cold target should actively cool, not wait for the weather.
    free_delta: Optional[float] = None
    outdoor_entity: str = ""  # weather.* or sensor.*; empty = the first weather entity
    allow_cool: bool = True
    # No cooling while it is this cold outdoors (F; None: no limit), unless a room you care about (priority >= 1) is
    # more than cool_override_f over its target: a cold night cools warm rooms by itself, and cooling to fix a degree or
    # two in one room chills the rest (12-18 20:10: all three units cooled at 45 F outdoor, Davis's Room fell to 63.5).
    cool_min_outdoor_f: Optional[float] = 58.0
    cool_override_f: float = 3.0
    allow_heat: bool = True
    deadband: float = 1.0  # legacy (card gauge width); kept so stored settings still load
    stop_margin: float = 0.0  # legacy
    min_run_s: int = 300  # legacy
    min_off_s: int = 300  # legacy
    mode_switch_s: int = 900  # legacy


def round_cool(x: float) -> float:
    """Nearest whole degree, ties going down: with setpoints aimed half a degree under whole-degree targets, a tie
    rounding to even would land cool one degree and warm the next (66.5 -> 66 but 67.5 -> 68)."""
    return float(math.floor(x + 0.5 - 1e-9))


def settings_from(d) -> Settings:
    """Settings from stored values, ignoring names this version doesn't know (a removed setting must not crash)."""
    known = set(Settings.__dataclass_fields__)
    return Settings(**{k: v for k, v in (d or {}).items() if k in known})


@dataclass
class UnitState:
    mode: str = "off"  # "off" | "heat" | "cool"
    since: Optional[datetime] = None
    last_run: Optional[str] = None  # last non-off mode
    active: bool = False  # driving its rooms to target (vs idling at the maintenance setpoint)


@dataclass
class Command:
    mode: str
    setpoint: Optional[float]
    reason: str = ""
    active: bool = False
    raw: Optional[float] = None  # setpoint before rounding, so stabilize can tell real moves from rounding jitter
    target: Optional[float] = None  # what the unit's rooms should reach (room scale, aim included), for drive
    room: Optional[float] = None  # the rooms' priority-weighted reading now
    offset: float = 0.0  # the unit's own reading minus `room`
    fan: Optional[str] = None  # fan mode to set (None: leave the unit's fan as it is)
    vane: Optional[str] = None  # vertical vane position to set (experiments only; None: leave it)


@dataclass
class HouseState:
    """The one mode all units share (they have a common outdoor compressor)."""
    mode: str = "off"  # "off" until something first needs conditioning, then "heat" | "cool"
    since: Optional[datetime] = None
    pending: Optional[str] = None  # a mode switch that is being confirmed
    pending_since: Optional[datetime] = None
    acc: float = 0.0  # accumulated cost of staying in this mode when the other would be better (priority x F^2 x h)
    acc_at: Optional[datetime] = None


def elapsed(later: datetime, earlier: datetime) -> float:
    """Real seconds between two times. Subtracting two local times in the same zone gives wall-clock time, which is
    an hour off across a daylight-saving change (and negative during the repeated fall-back hour), so aware times
    go through their UTC timestamps. Naive times (sim, tests) have no DST to get wrong."""
    if later.tzinfo is None or earlier.tzinfo is None:
        return (later - earlier).total_seconds()
    return later.timestamp() - earlier.timestamp()


def _hold_live(room: Room, now: datetime) -> bool:
    return room.hold_until is None or now < room.hold_until


def _hold_active(room: Room, now: datetime) -> bool:
    if room.hold_temp is None:
        return False
    return _hold_live(room, now)


SCHEDULE_RAMP_S = 3600  # glide into each schedule change over this long instead of stepping


def _entry_times(room: Room, now: datetime, days, entries=None, value=lambda e: e.temp):
    for back in days:
        day = now - timedelta(days=back)
        for e in (room.schedule if entries is None else entries):
            if day.weekday() in e.days:
                yield day.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(minutes=e.minutes()), value(e)


def scheduled_temp(room: Room, now: datetime) -> float:
    """Latest schedule entry at or before `now` (looking back up to a week), gliding linearly toward the next
    entry over the hour before it. A heat pump recovers far more efficiently from a gentle ramp than a step."""
    past = [x for x in _entry_times(room, now, range(8)) if x[0] <= now]
    current = max(past)[1] if past else room.default_temp
    upcoming = [x for x in _entry_times(room, now, (0, -1)) if now < x[0] <= now + timedelta(seconds=SCHEDULE_RAMP_S)]
    if not upcoming:
        return current
    at, nxt = min(upcoming)
    frac = 1 - (at - now).total_seconds() / SCHEDULE_RAMP_S
    return round(current + (nxt - current) * frac, 1)


def target_temp(room: Room, now: datetime) -> float:
    return room.hold_temp if _hold_active(room, now) else scheduled_temp(room, now)


def dont_care(weight: float) -> bool:
    """Weight 0: nobody minds this room's temperature (see MIN_PRIORITY)."""
    return weight <= 0


def hard_limits(weight: float, settings: "Settings") -> tuple[float, float]:
    """(floor, ceiling) the planner treats as hard for a room of this weight: the wide dont_care ones at weight 0."""
    if dont_care(weight):
        return settings.dont_care_floor, settings.dont_care_ceiling
    return settings.floor, settings.ceiling


def allowable_error(weight: float, ref: float = 1.0) -> float:
    """The error (F) a room with this weight may have: `ref` at weight 1, falling as 1/sqrt(weight). A weight is an
    exchange rate (1 F of error in a weight-4 room costs as much as 4 F in a weight-1 room), which
    is the same thing as saying how large an error each room is allowed before it matters as much as 1 F of `ref`.
    Infinite at weight 0 (don't care): report it as None, not as a number."""
    if dont_care(weight):
        return math.inf
    return ref / math.sqrt(weight)


def room_band(weight: float, settings: "Settings") -> tuple[float, float]:
    """(below, above): how far under / over target a room may be before it costs anything. The global band_below /
    band_above at weight 1; scaled by the room's allowed error otherwise (weight 10 -> about a third)."""
    if dont_care(weight):
        return math.inf, math.inf
    k = max(settings.band_min_scale, allowable_error(weight, settings.allowable_ref_f) / settings.allowable_ref_f) \
        if settings.band_by_weight else 1.0
    return settings.band_below * k, settings.band_above * k


def error_weight(weight: float, ref: float = 1.0) -> float:
    """What the planner multiplies a room's squared miss by: 1 / allowable_error(weight)^2, i.e. the miss measured in
    units of the room's allowable error. At the default ref of 1 F this is the weight itself; 0 at weight 0."""
    if dont_care(weight):
        return 0.0
    return 1.0 / allowable_error(weight, ref) ** 2


def house_error(rooms: list, temps: dict, now: datetime, settings: "Settings" = None) -> Optional[dict]:
    """The whole-house tracking error: sqrt(sum w_i e_i^2 / sum w_i) over the rooms with a unit and a reading, e = reading -
    target, with each room's weight, allowable error and share of the total. None when nothing has a reading."""
    s = settings or Settings()
    items, num, den = [], 0.0, 0.0
    for r in rooms:
        v = temps.get(r.id)
        if r.unit is None or v is None:
            continue
        w = room_priority(r, now)
        if dont_care(w):
            continue  # nobody minds it: not part of the house's error
        e = v - target_temp(r, now)
        num += w * e * e
        den += w
        items.append({"id": r.id, "weight": w, "allowable_F": round(allowable_error(w, s.allowable_ref_f), 2), "error_F": round(e, 2), "_c": w * e * e})
    if not den:
        return None
    for it in items:
        it["share"] = round(it.pop("_c") / num, 3) if num > 0 else 0.0
        it["within"] = abs(it["error_F"]) <= it["allowable_F"]
    return {"weighted_rms_F": round((num / den) ** 0.5, 3), "rooms": items}


def room_priority(room: Room, now: datetime) -> int:
    """Priority (weight) in force now: the latest priority-schedule entry at or before `now` (looking back up to a week),
    else the room's fixed priority. Clamped to MIN_PRIORITY..MAX_PRIORITY."""
    if room.hold_priority is not None and _hold_live(room, now):
        p = room.hold_priority
    else:
        past = [x for x in _entry_times(room, now, range(8), room.priority_schedule, lambda e: e.priority) if x[0] <= now]
        p = max(past)[1] if past else room.priority
    p = max(MIN_PRIORITY, min(MAX_PRIORITY, float(p)))
    return int(p) if p == int(p) else p  # whole weights stay ints, as when they were priorities 1-5


def weighted_error(rooms: list[Room], readings: dict[str, tuple[float, datetime]],
                   now: datetime, settings: Settings):
    """Priority-weighted (reading - target). Returns (error, avg_reading) or None."""
    num = den = rsum = 0.0
    for r in rooms:
        got = readings.get(r.id)
        if not got or elapsed(now, got[1]) > settings.stale_s:
            continue
        w = room_priority(r, now)
        num += w * (got[0] - target_temp(r, now))
        rsum += w * got[0]
        den += w
    if not den:
        return None
    return num / den, rsum / den


def stored_setpoint_c(setpoint_f: float) -> float:
    """The setpoint a Mitsubishi unit actually stores for `setpoint_f`, in C: it keeps 0.5 C steps, so 64 F is stored
    as 18.0 C and reads back as 64.4 F. Compare read-backs against this, not against the F we asked for."""
    return round((setpoint_f - 32) / 1.8 * 2) / 2


def hold_reading(fresh: Optional[tuple[float, datetime]], last: Optional[tuple[float, datetime, datetime]],
                 now: datetime, settings: Settings = Settings()):
    """Bridge a sensor dropout. `fresh` is this tick's (value, time) or None if unavailable; `last` is the previous
    result of this function's second value: (value, time, when it was last seen). Returns (reading to use, new last)."""
    if fresh is not None:
        return fresh, (fresh[0], fresh[1], now)
    if last is not None and elapsed(now, last[2]) <= settings.dropout_grace_s:
        return (last[0], last[1]), last
    return None, last


def predict(history: list[tuple[datetime, float]], now: datetime, settings: Settings = Settings()) -> Optional[float]:
    """Project a room's temperature `horizon_s` ahead from a least-squares trend over the last `history_s`."""
    pts = [(t, v) for t, v in history if elapsed(now, t) <= settings.history_s]
    if len(pts) < 3 or elapsed(pts[-1][0], pts[0][0]) < 600:
        return None
    xs = [elapsed(t, pts[0][0]) for t, _ in pts]
    ys = [v for _, v in pts]
    if len({round(v, 2) for v in ys}) < 3:
        # One step on a coarse sensor (a Mitsubishi unit reports in 0.5 C = 0.9 F steps) or a reading flickering
        # between two values is not a trend; extrapolating it predicts a phantom 2 F swing.
        return ys[-1]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if not den:
        return None
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    change = max(-settings.max_predicted_change, min(settings.max_predicted_change, slope * settings.horizon_s))
    return ys[-1] + change


def room_costs(room: Room, current: float, predicted: Optional[float], now: datetime,
               settings: Settings = Settings(), outdoor: Optional[float] = None) -> tuple[float, float]:
    """(cold, hot) discomfort for one room. A room counts as cold if it is cold now *or* will be, same for hot.

    With `free_delta` set and an outdoor temperature, comfort demand the weather will settle by itself is dropped;
    the hard floor/ceiling always count."""
    t = target_temp(room, now)
    raw_w = room_priority(room, now)
    w = error_weight(raw_w, settings.allowable_ref_f)
    below, above = room_band(raw_w, settings)
    lo = current if predicted is None else min(current, predicted)
    hi = current if predicted is None else max(current, predicted)
    free = settings.free_delta is not None and outdoor is not None
    free_cool = free and outdoor <= current - settings.free_delta
    free_heat = free and outdoor >= current + settings.free_delta
    floor, ceiling = hard_limits(raw_w, settings)
    comfort = not dont_care(raw_w)
    cold = (w * max(0.0, (t - below) - lo) ** 2 if comfort and not free_heat else 0.0) \
        + settings.hard_weight * max(0.0, floor - lo) ** 2
    hot = (settings.warm_weight * w * max(0.0, hi - (t + above)) ** 2 if comfort and not free_cool else 0.0) \
        + settings.hard_weight * max(0.0, hi - ceiling) ** 2
    return cold, hot


def cool_allowed(outdoor_f: Optional[float], rooms: list, temps: dict, now: datetime, settings: Settings) -> bool:
    """Whether cooling may be considered now (see Settings.cool_min_outdoor_f)."""
    lim = settings.cool_min_outdoor_f
    if lim is None or outdoor_f is None or outdoor_f >= lim:
        return True
    return any(room_priority(r, now) >= 1 and temps.get(r.id) is not None
               and temps[r.id] > target_temp(r, now) + settings.cool_override_f for r in rooms)


def choose_mode(cold: float, hot: float, house: HouseState, now: datetime,
                settings: Settings = Settings()) -> tuple[HouseState, str]:
    if settings.switch_mode == "accumulate":
        return _choose_mode_acc(cold, hot, house, now, settings)
    return _choose_mode_thresholds(cold, hot, house, now, settings)


def _choose_mode_acc(cold: float, hot: float, house: HouseState, now: datetime,
                     settings: Settings) -> tuple[HouseState, str]:
    """Switch when the cost of staying, accumulated over time, passes switch_acc (cost rates are priority x F^2 per
    hour, as room_costs gives them). The total fades with switch_leak_min, so short spikes and alternating needs don't
    add up, while a large sustained need gets there quickly."""
    can = {"heat": settings.allow_heat, "cool": settings.allow_cool}
    dt_h = 0.0 if house.acc_at is None else max(0.0, min(0.25, elapsed(now, house.acc_at) / 3600))
    fade = math.exp(-dt_h * 60 / max(1e-6, settings.switch_leak_min))
    if house.mode not in ("heat", "cool"):
        want = "heat" if cold >= hot else "cool"
        demand = max(cold, hot) if can[want] else 0.0
        acc = (house.acc * fade if house.pending == want else 0.0) + demand * dt_h
        if demand < settings.min_cost and acc < settings.min_cost * 0.1:
            return HouseState("off", acc_at=now), "house comfortable"
        if acc >= settings.start_acc:
            return HouseState(want, now, acc_at=now), f"{want}: need added up to {acc:.2f}"
        return HouseState("off", None, want, house.pending_since or now, acc, now), \
            f"{want} wanted ({'cold' if want == 'heat' else 'hot'} {demand:.2f}/h, {acc:.2f} of {settings.start_acc:g})"
    mine, theirs = (cold, hot) if house.mode == "heat" else (hot, cold)
    other = "cool" if house.mode == "heat" else "heat"
    adv = (theirs - mine) if can[other] else 0.0
    acc = max(0.0, house.acc * fade + adv * dt_h)
    held = elapsed(now, house.since) if house.since else 1e9
    if acc >= settings.switch_acc and held >= settings.switch_min_s:
        return HouseState(other, now, acc_at=now), f"switching: staying in {house.mode} added up to {acc:.1f}"
    stay = HouseState(house.mode, house.since, other if acc > 0 else None, house.pending_since if acc > 0 else None,
                      acc, now)
    if acc >= settings.switch_acc:
        return stay, f"{other} wanted ({acc:.1f}); holding {house.mode} min time"
    if acc > 0.05:
        return stay, f"{house.mode} ({other} building {acc:.1f} of {settings.switch_acc:g}; cold {cold:.2f}, hot {hot:.2f})"
    if max(cold, hot) < settings.min_cost:
        return stay, f"{house.mode} mode, idle: nothing needed"
    return stay, f"{house.mode} (cold {cold:.2f}, hot {hot:.2f})"


def _choose_mode_thresholds(cold: float, hot: float, house: HouseState, now: datetime,
                            settings: Settings) -> tuple[HouseState, str]:
    """Pick the house mode from total cold vs hot demand. Never goes back to off once running.

    Leaving "off" (first start, or after a restart) takes demand of `start_cost`, held for `switch_confirm_s`, so a
    sensor ticking a hair past a limit can't start the compressor.

    Each heat<->cool switch stops the compressor and reverses the refrigerant flow, so a switch needs the other
    side to be clearly worse *continuously* for `switch_confirm_s`, after at least `min_mode_s` in the mode.
    """
    can = {"heat": settings.allow_heat, "cool": settings.allow_cool}
    if house.mode not in ("heat", "cool"):
        want = "heat" if cold >= hot else "cool"
        demand = max(cold, hot)
        if demand < settings.start_cost or not can[want]:
            return HouseState("off"), "house comfortable"
        what = f"{'cold' if want == 'heat' else 'hot'} demand {demand:.2f}"
        if house.pending != want:
            return HouseState("off", None, want, now), f"{want} wanted ({what}); confirming"
        waited = elapsed(now, house.pending_since)
        if waited < settings.switch_confirm_s:
            return HouseState("off", None, want, house.pending_since), \
                f"{want} wanted ({what}); confirming {int(waited // 60)}/{settings.switch_confirm_s // 60} min"
        return HouseState(want, now), what
    mine, theirs = (cold, hot) if house.mode == "heat" else (hot, cold)
    other = "cool" if house.mode == "heat" else "heat"
    stay = HouseState(house.mode, house.since)
    if can[other] and theirs >= settings.min_cost and theirs > mine * settings.switch_ratio + settings.switch_margin:
        held = elapsed(now, house.since) if house.since else 1e9
        if held < settings.min_mode_s:
            return stay, f"{other} wanted ({theirs:.2f} vs {mine:.2f}); holding {house.mode} min time"
        if house.pending != other:
            return HouseState(house.mode, house.since, other, now), f"{other} wanted ({theirs:.2f} vs {mine:.2f}); confirming"
        waited = elapsed(now, house.pending_since)
        if waited < settings.switch_confirm_s:
            return HouseState(house.mode, house.since, other, house.pending_since), \
                f"{other} wanted ({theirs:.2f} vs {mine:.2f}); confirming {int(waited // 60)}/{settings.switch_confirm_s // 60} min"
        return HouseState(other, now), f"switching: {'hot' if other == 'cool' else 'cold'} demand {theirs:.2f} vs {mine:.2f}"
    if max(cold, hot) < settings.min_cost:
        return stay, f"{house.mode} mode, idle: nothing needed"
    return stay, f"{house.mode} (cold {cold:.2f}, hot {hot:.2f})"


def unit_command(unit: Unit, rooms: list[Room], readings: dict[str, tuple[float, datetime]],
                 predicted: dict[str, Optional[float]], mode: str, unit_temp: Optional[float],
                 state: UnitState, now: datetime, settings: Settings = Settings()) -> Command:
    """Setpoint for one unit in the house mode: its rooms' target, held steady.

    An inverter heat pump is most efficient left at one setpoint so it can slow down as the room nears target,
    rather than being flipped between "run" and "idle" setpoints (which makes the compressor stop and restart).
    Rooms already past target simply make the unit idle on its own.
    """
    if mode not in ("heat", "cool"):
        return Command("off", None, "house comfortable")
    res = weighted_error(rooms, readings, now, settings)
    if res is None:
        # No reading (sensors out past the dropout grace, or none yet after a restart): leave the unit's setpoint as
        # it is rather than jumping to a limit; stabilize keeps our last setpoint if we have one.
        return Command(mode, None, "no fresh sensors; holding setpoint")
    err, avg = res
    # Aim a little cool while heating (less heat). Not while cooling: aiming under the target there parks rooms near
    # the cool edge of the band, and the evening cool-down then tips the house into heat. The band's tighter warm
    # edge and the doubled cost of running warm already make cooling start sooner.
    target = avg - err - (settings.aim_offset if mode == "heat" else 0.0)
    offset = 0.0
    if unit_temp is not None:  # make the unit's own thermostat chase the *room* temperature
        offset = max(-settings.max_offset, min(settings.max_offset, unit_temp - avg))
    raw = max(unit.min_setpoint, min(unit.max_setpoint, target + offset))
    needs = avg < target if mode == "heat" else avg > target
    # Whole degrees in the reason: it is logged whenever it changes, and tenths tick over through every ramp.
    why = (("heating" if mode == "heat" else "cooling") + f" toward {target:.0f}°") if needs else "at target; idling"
    return Command(mode, round_cool(raw), why, needs, raw, target, avg, offset)


def stabilize(cmd: Command, prev: Optional[tuple[Command, datetime]], now: datetime,
              settings: Settings = Settings()) -> tuple[Command, bool]:
    """Hold the previous setpoint unless the new one differs by at least `setpoint_min_change` and the last change
    was at least `setpoint_min_interval_s` ago. Mode changes always go through. Returns (command, changed).

    "Small" compares the unrounded setpoint, so a value hovering near x.5 doesn't alternate between two whole
    degrees. A small hold is the normal steady state and isn't annotated; only a real move held back by the
    interval says so."""
    if cmd.setpoint is None:
        if prev is not None and prev[0].mode == cmd.mode and prev[0].setpoint is not None:
            return Command(cmd.mode, prev[0].setpoint, cmd.reason, cmd.active, prev[0].setpoint), False
        return cmd, True
    if prev is None:
        return cmd, True
    pcmd, at = prev
    if pcmd.mode != cmd.mode or pcmd.setpoint is None:
        return cmd, True
    want = cmd.raw if cmd.raw is not None else cmd.setpoint
    if abs(want - pcmd.setpoint) < settings.setpoint_min_change:
        return Command(cmd.mode, pcmd.setpoint, cmd.reason, cmd.active, cmd.raw), False
    if elapsed(now, at) < settings.setpoint_min_interval_s:
        return Command(cmd.mode, pcmd.setpoint, f"{cmd.reason} (holding {pcmd.setpoint:g}°: recently changed)",
                       cmd.active, cmd.raw), False
    return cmd, True


def float_list(text: str, default: tuple) -> tuple:
    """"-3/-1.5/0/3/6" or "-3,0,3" -> floats; empty or unreadable -> `default`."""
    try:
        v = tuple(float(x) for x in str(text or "").replace(" ", "").replace("/", ",").split(",") if x)
    except ValueError:
        return tuple(default)
    return v or tuple(default)


def block_minutes(text: str, default: tuple) -> tuple:
    """Setting joint_block_min ("15,15,30,60") -> block lengths in minutes; empty or unreadable -> `default`."""
    try:
        v = tuple(int(x) for x in str(text or "").replace(" ", "").replace("/", ",").split(",") if x)
    except ValueError:
        return tuple(default)
    return v if v and all(x > 0 for x in v) else tuple(default)


def fan_hold_map(settings: Settings) -> dict:
    """settings.fan_hold as unit id -> fan mode."""
    out = {}
    for part in (settings.fan_hold or "").split(","):
        if ":" in part:
            u, f = (x.strip() for x in part.split(":", 1))
            if u and f:
                out[u] = f
    return out


def apply_fan_priors(m, settings: Settings) -> None:
    """Give a held fan (fan_hold) a share of auto's output in the model until the nightly fit has learned it from data.
    In place; a fitted value is never overwritten."""
    for uid, fan in fan_hold_map(settings).items():
        u = m.units.get(uid) if m is not None else None
        if u is not None and fan not in u.fan_scale and fan != "auto":
            u.fan_scale = {**u.fan_scale, fan: settings.fan_hold_prior}


def apply_leak_scale(m, settings: Settings) -> None:
    """Scale rooms' fitted leak terms by leak_room_scale. In place and idempotent: the fitted values are kept on the model
    (m._leak_fitted) and the scale is always applied to them, so applying again, or after a settings change, never compounds."""
    if m is None:
        return
    fitted = getattr(m, "_leak_fitted", None)
    if fitted is None:
        fitted = {rid: dict(r.leak) for rid, r in m.rooms.items()}
        m._leak_fitted = fitted
    scale = {}
    for part in (settings.leak_room_scale or "").split(","):
        if ":" in part:
            rid, f = (x.strip() for x in part.split(":", 1))
            try:
                scale[rid] = float(f)
            except ValueError:
                pass
    for rid, r in m.rooms.items():
        k = scale.get(rid, 1.0)
        r.leak = {u: v * k for u, v in fitted.get(rid, {}).items()}


def steady_center(um, settings: Settings) -> Optional[float]:
    """Where a steady setpoint really settles, past the setpoint (F), for steady_model's `center`: the middle of the band
    the unit's own thermostat swings the room in (fitted start/stop/coast), scaled by steady_center_frac; None without a
    fitted band."""
    if um is None or getattr(um, "coast", 0) <= 0:
        return None
    return (um.stop + um.coast - um.start) / 2 * settings.steady_center_frac


def steady_model(cmd: Command, thermo_sp: Optional[float], prev: Optional[tuple[Command, datetime]],
                 unit_temp: Optional[float], now: datetime, settings: Settings, gentle: bool = False,
                 bypass: bool = False, center: Optional[float] = None) -> tuple[Command, bool, Optional[str]]:
    """Calm a planner command before it goes out. Returns (command, changed, why or None).

    gentle (wall units): in heat, the setpoint is at most `thermo_sp` (what the thermostat controller would send: the
    room's target corrected for the unit's own sensor) + steady_push_f, so a start runs the unit at the target and lets its
    inverter modulate instead of pushing 3-4 F over and overshooting a small room; in cool, at least thermo_sp - push.
    Resting setpoints are left alone.

    Hysteresis (all units): same mode as the last sent command, a move under steady_min_change, or any move within
    steady_min_interval_s of the last change, keeps the previous setpoint, unless it flips the unit between running and
    resting (the two setpoints on either side of its own reading), which goes through at once. `bypass`: a person just
    changed a room it serves (goes through).

    center: where the room really settles past a steady setpoint (F; the middle of the band it swings in on the unit's own
    thermostat, from the fitted start/stop/coast). Given, a gentle heat setpoint is at most thermo_sp - center (cool: at
    least thermo_sp + center), so the swing is around the target and not 2-3 F above it. A held setpoint is never kept
    past that cap."""
    why = None
    if gentle and thermo_sp is not None and cmd.setpoint is not None and cmd.mode in ("heat", "cool"):
        push = settings.steady_push_f if center is None else -center
        cap = thermo_sp + push if cmd.mode == "heat" else thermo_sp - push
        over = cmd.setpoint > cap if cmd.mode == "heat" else cmd.setpoint < cap
        if over:
            sp = to_grid(cap)
            why = f"gentle: {cmd.setpoint:g} -> {sp:g}"
            cmd = replace(cmd, setpoint=sp, raw=sp, reason=f"{cmd.reason} [{why}]")
    else:
        cap = None
    if not settings.model_steady or bypass or cmd.setpoint is None or prev is None:
        return cmd, True, why
    pcmd, at = prev
    if cap is not None and pcmd.setpoint is not None and pcmd.mode == cmd.mode and \
            (pcmd.setpoint > to_grid(cap) + 0.01 if cmd.mode == "heat" else pcmd.setpoint < to_grid(cap) - 0.01):
        return cmd, True, why   # what it holds is past the gentle cap (a cap that just moved): never keep that
    if pcmd.mode != cmd.mode or pcmd.setpoint is None:
        return cmd, True, why
    if unit_temp is not None:
        side = lambda sp: (sp > unit_temp) if cmd.mode == "heat" else (sp < unit_temp)   # True: asks it to run
        if side(cmd.setpoint) != side(pcmd.setpoint):
            return cmd, True, why
    small = abs(cmd.setpoint - pcmd.setpoint) < settings.steady_min_change
    recent = elapsed(now, at) < settings.steady_min_interval_s
    if small or recent:
        held = f"steady: holding {pcmd.setpoint:g} (asked {cmd.setpoint:g}{'' if small else ', changed recently'})"
        return replace(cmd, setpoint=pcmd.setpoint, raw=pcmd.setpoint, reason=f"{cmd.reason} [{held}]"), False, held
    return cmd, True, why


@dataclass
class DriveState:
    """One unit's outer loop: whether it's pushing, its integral, and the last setpoint it sent."""
    mode: str = "off"
    on: bool = False
    i: float = 0.0  # F of push held by the integral
    at: Optional[datetime] = None  # last update
    sp: Optional[float] = None  # last setpoint sent (F, on the unit's 0.5 C grid)
    sent_at: Optional[datetime] = None
    miss: float = 0.0  # last predicted miss (F; > 0 the room still needs this mode's help)
    fan: Optional[str] = None  # last fan mode chosen
    fan_at: Optional[datetime] = None
    stopped_at: Optional[datetime] = None  # when the loop last stopped the unit (start of its coast)


def coast_until(stopped: datetime, run_s: float, lag_min: float, settings: Settings = Settings()) -> datetime:
    """When a unit's coast is over, for a run of run_s seconds that stopped at `stopped`."""
    mins = min(max(settings.drive_coast_min, 3 * lag_min), settings.drive_coast_run_x * run_s / 60)
    return stopped + timedelta(minutes=mins)


def still_coasting(coast: Optional[dict], now: datetime, room: Optional[float], settings: Settings = Settings()) -> bool:
    """coast: {"until", "room"} (the rooms' reading when the unit stopped). Over at `until`, or as soon as the room
    has moved drive_coast_rise from that reading (more than the coast can explain: sun, or a real need)."""
    if not coast or now >= coast["until"]:
        return False
    return room is None or coast.get("room") is None or abs(room - coast["room"]) < settings.drive_coast_rise


def slope(history: list[tuple[datetime, float]], now: datetime, window_s: int) -> Optional[float]:
    """Least-squares rate of change (F/h) over the last `window_s`, or None with too little to go on."""
    pts = [(t, v) for t, v in history if elapsed(now, t) <= window_s]
    if len(pts) < 3 or elapsed(pts[-1][0], pts[0][0]) < window_s / 2:
        return None
    xs = [elapsed(t, pts[0][0]) / 3600 for t, _ in pts]
    ys = [v for _, v in pts]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if not den:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def drive_gain(effect: Optional[float], settings: Settings = Settings(), k1: float = 0.5) -> float:
    """Outer-loop gain for a unit whose full output moves its room `effect` F/h (learned by the model). The inverter
    turns a setpoint push into output at about k1 per F, so the room closes on target at effect*k1*kp per hour; pick
    kp for a time constant of drive_tau_min. A powerful unit in a small room gets a small gain, and the reverse."""
    if not effect or effect <= 0:
        return settings.drive_kp
    kp = 1.0 / (effect * k1 * settings.drive_tau_min / 60)
    return max(settings.drive_kp_min, min(settings.drive_kp_max, kp))


def to_grid(setpoint_f: float) -> float:
    """`setpoint_f` on the unit's 0.5 C grid, in F."""
    return round(stored_setpoint_c(setpoint_f) * 1.8 + 32, 1)


def max_push_for(unit_id: str, effect: Optional[float], settings: Settings = Settings(), k0: float = 0.3,
                 k1: float = 0.5) -> float:
    """How far past the room a unit's setpoint may go: set per unit (drive_max_push_units), else from its learned
    effect on its rooms (F/h at full output; the inverter's output is about k0 + k1 x push), so that it moves them at
    most drive_max_rate F/h, else drive_max_push. At least one 0.5 C step, at most drive_push_cap."""
    for part in settings.drive_max_push_units.split(","):
        k, _, v = part.partition(":")
        if k.strip() == unit_id and v.strip():
            try:
                return max(0.9, min(settings.drive_push_cap, float(v)))
            except ValueError:
                break
    if effect and effect > 0:
        return max(0.9, min(settings.drive_push_cap, (settings.drive_max_rate / effect - k0) / k1))
    return settings.drive_max_push


def drive_law(st: Optional[DriveState], mode: str, room: float, target: float, rate: Optional[float], kp: float,
              now: datetime, settings: Settings = Settings(), lead_min: Optional[float] = None,
              max_push: Optional[float] = None) -> tuple[float, DriveState]:
    """The outer loop: how far past the room reading to put the setpoint (the push, F, positive = in the mode's
    direction), from the room's predicted miss `lead_min` ahead (target minus prediction, signed so that > 0 means
    the room still needs this mode's help). The lead is the unit's learned lag when there is one: with a first-order
    lag, rate x lag is how far the room goes on after the unit stops. Else drive_lead_min.

        push = kp * miss + integral      while running (clamped to -one 0.5 C step .. max_push; at least +one step
                                         while the room is more than drive_restart short, or the unit wouldn't start)
        push = -stop_push                once the room is on track to pass target by drive_off: stop it

    While running, a small or slightly negative push lets the inverter's own loop settle at low output; the integral
    supplies the steady push a cold night needs. An inverter can't go below its minimum output, though, and only
    idles once its reading is about 1 C past its setpoint, so to stop it before an overshoot takes a definite push the
    other way. Restarting needs `drive_restart` of predicted miss, so it doesn't chatter. The integral builds only
    while below the cap, bleeds off while stopped, and resets on a mode change. Returns (push, new state); the
    state's sp/sent_at are the caller's."""
    s = 1.0 if mode == "heat" else -1.0
    fresh = st is None or st.mode != mode
    dt_h = 0.0 if fresh or st.at is None else max(0.0, min(0.25, elapsed(now, st.at) / 3600))
    r = max(-12.0, min(12.0, rate or 0.0))
    lead = settings.drive_lead_min if lead_min is None else lead_min
    coasting = (not fresh and not st.on and st.stopped_at is not None
                and elapsed(now, st.stopped_at) < 60 * max(settings.drive_coast_min, 3 * lead))
    if coasting:
        r = 0.0  # just stopped: the room is coasting, and a trend through that says nothing about what it needs
    miss = s * (target - (room + r * lead / 60))
    i = 0.0 if fresh else st.i
    if fresh:
        on = miss > 0
    elif st.on:
        on = miss > -settings.drive_off
    else:
        on = miss > settings.drive_restart
    ti_h = max(1e-6, settings.drive_ti_min / 60)
    step = 0.9
    if on:
        p = kp * miss
        cap = settings.drive_max_push if max_push is None else max_push
        if p + i < cap:  # anti-windup: don't build while saturated
            i = max(0.0, min(settings.drive_i_max, i + kp * miss * dt_h / ti_h))
        # Clearly short: at least one step, or a push that rounds to the room's own reading never starts the unit
        # (Bedroom 3 sat idle at 65.3 with its setpoint 65.3 for an hour). Near target the unit may settle lower.
        low = step if miss > settings.drive_restart else -step
        push = max(low, min(cap, p + i))
    else:
        i = max(0.0, i + kp * min(0.0, miss) * dt_h / ti_h)  # bleeds off while past target
        push = -settings.drive_stop_push
    stopped = now if (not fresh and st.on and not on) else (None if fresh else st.stopped_at)
    keep = DriveState(mode, on, i, now, None if fresh else st.sp, None if fresh else st.sent_at, miss,
                      None if st is None else st.fan, None if st is None else st.fan_at, stopped)
    return push, keep


def fan_for(push: float, miss: float, on: bool, settings: Settings = Settings(), max_push: Optional[float] = None) -> Optional[str]:
    """Fan mode for a push (None: no opinion, i.e. stopped: leave it)."""
    if not on:
        return None
    if miss >= settings.fan_far:
        return "auto"
    levels = [x.strip() for x in settings.fan_levels.split(",") if x.strip()]
    if not levels:
        return None
    frac = max(0.0, push) / max(1e-6, settings.drive_max_push if max_push is None else max_push)
    return levels[min(len(levels) - 1, int(frac * len(levels)))]


def choose_fan(st: DriveState, push: float, now: datetime, settings: Settings = Settings(),
               max_push: Optional[float] = None) -> Optional[str]:
    """The fan mode to have now, holding a change for fan_min_interval_s (except to auto, which goes at once).
    Updates st.fan/st.fan_at. None: leave the fan alone."""
    want = fan_for(push, st.miss, st.on, settings, max_push)
    if want is None and not st.on and st.mode == "heat":
        # Idle in heat its coil still gets some hot refrigerant while the compressor runs for the other units: a slow
        # fan blows less of it (and less draft) into a room that's already warm enough.
        want = "quiet"
    if want is None or want == st.fan:
        return st.fan if want is not None else None
    if st.fan is not None and want != "auto" and st.fan_at is not None \
            and elapsed(now, st.fan_at) < settings.fan_min_interval_s:
        return st.fan
    st.fan, st.fan_at = want, now
    return want


def drive(cmd: Command, st: Optional[DriveState], rate: Optional[float], kp: float, unit: Unit, now: datetime,
          settings: Settings = Settings(), lead_min: Optional[float] = None,
          max_push: Optional[float] = None) -> tuple[Command, DriveState, bool]:
    """Turn a command's target into the setpoint to send this tick -> (command, new state, changed).

    Setpoints sit on the unit's 0.5 C grid. A new setpoint goes out on a start or stop, on a mode change, or when it
    has moved at least drive_min_change and drive_min_interval_s has passed; otherwise the last one is held."""
    if cmd.mode not in ("heat", "cool") or cmd.target is None or cmd.room is None:
        keep = st.sp if st is not None and st.mode == cmd.mode else None
        new = DriveState(cmd.mode, False, 0.0, now, keep, st.sent_at if st and keep is not None else None)
        return Command(cmd.mode, keep, cmd.reason, False, keep, cmd.target, cmd.room, cmd.offset), new, \
            st is None or st.mode != cmd.mode
    push, new = drive_law(st, cmd.mode, cmd.room, cmd.target, rate, kp, now, settings, lead_min, max_push)
    s = 1.0 if cmd.mode == "heat" else -1.0
    raw = max(unit.min_setpoint, min(unit.max_setpoint, cmd.room + cmd.offset + s * push))
    sp = to_grid(raw)
    toggled = st is None or st.mode != cmd.mode or st.on != new.on
    prev = new.sp
    if prev is None or toggled:
        send = True
    elif new.on:
        send = abs(raw - prev) >= settings.drive_min_change and sp != prev and (
            new.sent_at is None or elapsed(now, new.sent_at) >= settings.drive_min_interval_s)
    else:  # stopped: the stop setpoint stays put unless the room has come back close enough to restart the unit
        send = s * (prev - (cmd.room + cmd.offset)) > -settings.drive_stop_push / 2
    if send:
        new.sp, new.sent_at, changed = sp, now, sp != prev or toggled
    else:
        sp, changed = prev, False
    if new.on:
        why = f"{'heating' if cmd.mode == 'heat' else 'cooling'} toward {cmd.target:.0f}°"
    elif s * (cmd.target - cmd.room) > 0:
        why = f"easing off: on track for {cmd.target:.0f}°"
    else:
        why = "at target; idling"
    fan = None
    if unit.id in {x.strip() for x in settings.fan_units.split(",")}:
        fan = choose_fan(new, push, now, settings, max_push)
    return Command(cmd.mode, sp, why, new.on, raw, cmd.target, cmd.room, cmd.offset, fan), new, changed


MANUAL_MODES = ("dry", "fan_only")


def control_step(units: list[Unit], rooms: list[Room], readings: dict[str, tuple[float, datetime]],
                 predicted: dict[str, Optional[float]], unit_temps: dict[str, Optional[float]],
                 states: dict[str, UnitState], house: HouseState, now: datetime,
                 settings: Settings = Settings(), manual: Optional[dict[str, str]] = None,
                 busy: Optional[set[str]] = None, outdoor: Optional[float] = None, coasting: Optional[set] = None,
                 vote: Optional[dict] = None, defrosting: Optional[set] = None):
    """One control tick for the whole house -> (commands by unit id, new HouseState, info dict).

    All units always share one mode. `manual` holds the current mode of each unit under thermostat control (not
    driven by us); commands are still computed for those units, as what Room Climate would do. A unit in dry or fan
    takes over: the controller keeps every other unit off so the compressor never gets conflicting modes. A unit in
    heat or cool on its thermostat sets the house mode for the rest, for the same reason. `busy` lists units that are
    actually heating/cooling right now (by us or by hand): their rooms' trends come from the unit, not the room.
    """
    blocking = {u: m for u, m in (manual or {}).items() if m in MANUAL_MODES}
    if blocking:
        m = next(iter(blocking.values()))
        cmds = {u.id: (Command(blocking[u.id], None, f"manual {blocking[u.id]}; holding") if u.id in blocking
                       else Command("off", None, f"blocked: manual {m} on another unit")) for u in units}
        return cmds, house, {"mode": m, "reason": f"manual {m} in use", "cold": None, "hot": None, "rooms": {}}
    forced = next((m for m in (manual or {}).values() if m in ("heat", "cool")), None)

    cold = hot = 0.0
    per_room: dict[str, tuple[float, float]] = {}
    # Only rooms on units we drive pick heat vs cool: a unit left on its thermostat isn't ours to serve, and its room
    # may read from that unit's own (biased) sensor. With no unit under our control every room counts, so what Room
    # Climate *would* do stays meaningful.
    ours = {u.id for u in units} - set(manual or {})
    voters = ours or {u.id for u in units}
    unit_entity = {u.id: u.entity for u in units}
    zones: dict[str, list] = {}  # unit id -> [cold, hot] of its voting rooms
    for r in rooms:
        if r.unit is None or r.unit not in voters:
            continue  # monitor-only rooms (and rooms of thermostat-run units) don't steer the house
        got = readings.get(r.id)
        if not got or elapsed(now, got[1]) > settings.stale_s:
            continue
        # A room whose unit is heating/cooling it (by us or by hand) trends because of the unit, and that stops at
        # its setpoint, so the trend says nothing about the opposite need (it would flip cool->heat as cooling
        # works). Use the reading alone.
        driven = states.get(r.unit, UnitState()).active or r.unit in (busy or ())
        if vote is not None:  # each room smoothed, no trend: a short transient stays small
            c, h = room_costs(r, vote.get(r.id, got[0]), None, now, settings, outdoor)
        else:
            c, h = room_costs(r, got[0], None if driven else predicted.get(r.id), now, settings, outdoor)
        per_room[r.id] = (round(c, 2), round(h, 2))
        if r.sensor is not None and r.sensor == unit_entity.get(r.unit):
            # The room reads its own unit's sensor, which sits in that unit's airflow and swings with it (Bedroom 3:
            # 55-78 F in an hour as its unit went heat -> cool). It would drive the house into a heat/cool limit cycle,
            # so it follows the house mode and just holds its target until it has a sensor of its own.
            continue
        if settings.vote_exclude_coast and r.unit in (coasting or ()):
            continue  # its unit just stopped: the room is coasting on that unit's heat (or cold), not asking for more
        if r.unit in (defrosting or ()):
            continue  # its unit is defrosting (heat briefly off, coil cold): the dip will pass
        zone = zones.setdefault(r.unit, [0.0, 0.0])
        zone[0] += c
        zone[1] += h
    # A unit can't heat one of its rooms and cool another, so a zone's rooms vote together, by their net demand. Rooms
    # sharing the air handler at different targets (a kitchen set to 65 at night among rooms at 67) would otherwise
    # vote for opposite modes in turn: heating for the zone overheats the kitchen -> cool -> the zone is cold -> heat.
    # Netted, the zone asks for what most of it (by priority) needs, and the kitchen's miss is a trade-off, not a flip.
    for zc, zh in zones.values():
        if zc > zh:
            cold += zc - zh
        else:
            hot += zh - zc
    temps_now = {rid: v[0] for rid, v in readings.items() if v}
    if not cool_allowed(outdoor, rooms, temps_now, now, settings):
        hot = 0.0   # too cold outdoors to vote for cooling (Settings.cool_min_outdoor_f)
    new_house, reason = choose_mode(cold, hot, house, now, settings)
    if forced and new_house.mode != forced:
        new_house = HouseState(forced, now if house.mode != forced else house.since)
        reason = f"following {forced} set on a thermostat ({reason})"
    mode = new_house.mode
    cmds = {}
    for u in units:
        mine = [r for r in rooms if r.unit == u.id]
        cmds[u.id] = unit_command(u, mine, readings, predicted, mode, unit_temps.get(u.id),
                                  states.get(u.id, UnitState()), now, settings)
    return cmds, new_house, {"mode": mode, "reason": reason, "cold": round(cold, 2), "hot": round(hot, 2), "rooms": per_room,
                             "outdoor": outdoor}


def regime_changed(old: UnitState, new: UnitState) -> bool:
    """True when a unit starts/stops driving its rooms or changes mode; trends from before no longer apply."""
    return (old.mode, old.active) != (new.mode, new.active)


def apply(state: UnitState, cmd: Command, now: datetime) -> UnitState:
    """Return the unit's state after issuing `cmd`."""
    if cmd.mode == state.mode:
        return UnitState(state.mode, state.since, state.last_run, cmd.active)
    return UnitState(cmd.mode, now, cmd.mode if cmd.mode != "off" else state.last_run, cmd.active)


def diagnose(unit: Unit, rooms: list[Room], readings: dict[str, tuple[float, datetime]],
             unit_temp: Optional[float], state: UnitState, cmd: Optional[Command], now: datetime,
             settings: Settings = Settings()) -> dict:
    """Why a unit is doing what it's doing: its mode/setpoint plus each served room's weight and pull on the error."""
    mine = [r for r in rooms if r.unit == unit.id]
    items, den = [], 0.0
    for r in mine:
        got = readings.get(r.id)
        fresh = bool(got) and elapsed(now, got[1]) <= settings.stale_s
        w = room_priority(r, now)
        items.append({"id": r.id, "name": r.name, "priority": w, "temp": got[0] if got else None,
                      "target": target_temp(r, now), "fresh": fresh, "w": w})
        if fresh:
            den += w
    for it in items:
        w = it.pop("w")
        if it["fresh"]:
            it["delta"] = round(it["temp"] - it["target"], 2)
            it["weight_pct"] = round(100 * w / den, 1) if den else 0.0
            it["pull"] = round(w * (it["temp"] - it["target"]) / den, 2) if den else 0.0  # this room's share of the weighted error
        else:
            it["delta"], it["weight_pct"], it["pull"] = None, 0.0, 0.0
    items.sort(key=lambda i: (-i["priority"], i["name"]))
    res = weighted_error(mine, readings, now, settings)
    driver = max((i for i in items if i["fresh"]), key=lambda i: abs(i["pull"]), default=None)
    return {
        "unit": unit.id, "mode": state.mode,
        "setpoint": cmd.setpoint if cmd else None, "reason": cmd.reason if cmd else "",
        "held_s": int(elapsed(now, state.since)) if state.since else None,
        "error": None if res is None else round(res[0], 2),
        "avg": None if res is None else round(res[1], 2),
        "target": None if res is None else round(res[1] - res[0], 2),
        "unit_temp": None if unit_temp is None else round(unit_temp, 1),
        "offset": None if (res is None or unit_temp is None) else round(unit_temp - res[1], 1),
        "rooms": items, "driver": driver["id"] if driver and abs(driver["pull"]) > 0 else None,
    }


def cycle_guard(cmd: "Command", prev: "Optional[Command]", running: bool, run_s: Optional[float],
                off_s: Optional[float], starts_last_h: int, settings: "Settings", urgent: bool = False,
                mode_change: bool = False, others_running: bool = False) -> tuple["Command", Optional[str]]:
    """Keep a unit from short cycling: the planner replans every few minutes and can ask a unit to stop just after
    it started, or start just after it stopped. Returns (command to send, why it was changed or None).

    running/run_s: the compressor is running, for run_s seconds. off_s: seconds since it last stopped (None: not
    seen). starts_last_h: compressor starts in the last hour. While locked, only the direction that would change the
    compressor's state is blocked: a running unit may still be pushed harder, a resting one may still be turned down
    or off. `urgent`: a room it serves is past its hard limit on the side this unit fixes (the guard steps aside).
    `mode_change`: the house is switching heat <-> cool (rare, gated on its own; the guard steps aside).
    `others_running`: another unit on the shared compressor is running (with Settings.min_run_shared the guard steps aside:
    this unit's change doesn't start or stop the compressor)."""
    if urgent or mode_change or prev is None or (settings.min_run_shared and others_running):
        return cmd, None
    fam = lambda m: None if m in (None, "off") else ("cool" if m == "cool" else "heat")  # "auto" acts as heat here
    prev_on, new_on = fam(prev.mode) is not None, fam(cmd.mode) is not None
    if running:
        if settings.min_run_min <= 0 or run_s is None or run_s >= settings.min_run_min * 60 or not prev_on:
            return cmd, None
        left = (settings.min_run_min * 60 - run_s) / 60
        why = f"min run: on {run_s / 60:.0f} min, {left:.0f} more before a stop"
        if not new_on or fam(cmd.mode) != fam(prev.mode):
            return replace(prev, reason=f"{cmd.reason} [held: {why}]"), why
        if cmd.setpoint is not None and prev.setpoint is not None:
            lower = cmd.setpoint < prev.setpoint if fam(cmd.mode) == "heat" else cmd.setpoint > prev.setpoint
            if lower:  # easing off could stop it: keep at least the push it started on
                return replace(cmd, setpoint=prev.setpoint, raw=prev.setpoint,
                               reason=f"{cmd.reason} [held: {why}]"), why
        return cmd, None
    # resting
    why = None
    if settings.min_off_min > 0 and off_s is not None and off_s < settings.min_off_min * 60:
        why = f"min off: stopped {off_s / 60:.0f} min ago, {(settings.min_off_min * 60 - off_s) / 60:.0f} more before a start"
    elif settings.max_starts_h > 0 and starts_last_h >= settings.max_starts_h:
        why = f"start cap: {starts_last_h} starts in the last hour"
    if why is None or not new_on:
        return cmd, None
    if not prev_on or fam(cmd.mode) != fam(prev.mode):
        return replace(prev, reason=f"{cmd.reason} [held: {why}]"), why  # stays off (or in its mode)
    if cmd.setpoint is not None and prev.setpoint is not None:
        harder = cmd.setpoint > prev.setpoint if fam(cmd.mode) == "heat" else cmd.setpoint < prev.setpoint
        if harder:  # pushing it could start it: keep the setpoint it is resting at
            return replace(cmd, setpoint=prev.setpoint, raw=prev.setpoint, reason=f"{cmd.reason} [held: {why}]"), why
    return cmd, None


def dither_offset(uid: str, now: datetime, settings: "Settings") -> float:
    """The exploration nudge for a unit now: -a, 0 or +a F (a = explore_dither_f), fixed for each explore_block_min block and
    drawn from (seed, unit, block) so the log can reconstruct it. Independent of the house's state: what makes it usable
    to learn what a unit's command does from the planner's own data."""
    a = getattr(settings, "explore_dither_f", 0.0) or 0.0
    if a <= 0:
        return 0.0
    import hashlib
    block = int(now.timestamp() // (60 * max(1, settings.explore_block_min)))
    h = int(hashlib.sha256(f"{settings.explore_seed}:{uid}:{block}".encode()).hexdigest()[:8], 16)
    return (-a, 0.0, a)[h % 3]


def dither_allowed(uid: str, rooms: list, readings: dict, now: datetime, settings: "Settings") -> bool:
    """Nudge only while every room the unit serves is near its target and none is on the skip list."""
    skip = {x.strip() for x in (settings.explore_skip_rooms or "").split(",") if x.strip()}
    mine = [r for r in rooms if r.unit == uid]
    if not mine or any(r.id in skip for r in mine):
        return False
    for r in mine:
        t = readings.get(r.id)
        if t is None or abs(t - target_temp(r, now)) > settings.explore_max_err_f:
            return False
    return True
