# Room Climate (Home Assistant)

Holds each room at its own temperature (e.g. 68°F) using a wifi sensor in the room, instead of the
Mitsubishi unit's own sensor and its 70-75°F-minded auto mode.

- `custom_components/room_climate/core.py` – pure control logic (schedules, priority weighting, hysteresis, min run/off times, sensor-offset compensation). No HA imports.
- `custom_components/room_climate/__init__.py` – HA integration: persisted rooms/units, 60 s loop + reacts to sensor updates, websocket API (`room_climate/get`, `room_climate/set_room`), publishes `room_climate.<room>` states.
- `custom_components/room_climate/www/room-map-card.js` – Lovelace card: floorplan map, click a room, set default temp, priority (don't care / care / really care), schedule, temporary hold.
- `sim/house.py` + `tests/` – single-zone thermal simulator and tests.
- `esphome/` – example config for the ESP32 boards (assumed CN105 component; unverified).

## How control works
Each unit serves one or more rooms (the air handler can serve several first-floor rooms; each mini split serves one).
The unit's error is the priority-weighted average of (room sensor − room target). It heats/cools when the error passes the
deadband (±1°F), stops at target, and respects minimum run/off times and a heat↔cool lockout. The unit's setpoint is
`target + (unit sensor − room sensor) ± 1`, so the unit's own thermostat chases the *room* temperature. Stale/missing
sensors are ignored; with none, the unit is left alone.

**Heat vs cool for the house** (`core.choose_mode`, `switch_mode: accumulate`): each room's comfort cost is read from
its reading smoothed over 5 minutes (no trend projection), and the house switches once the cost of staying in its
mode, added up over time and fading over an hour, passes `switch_acc` (1.5, priority × °F² × h). Short spikes, like a
small room coasting after its unit stops, barely add up; a large sustained need switches within minutes. Units that
report DEFROST sit out the vote (and hold their setpoint) for the defrost and 10 minutes after. `switch_mode:
thresholds` restores the older rules (ratio, margin, 10-min confirmation, 20-min minimum, trend projection).

**Outer loop** (`core.drive`, on by default; `drive: false` restores fixed setpoints). Sending the target as the
setpoint makes an inverter run hard until the room is a degree past it, and the coil keeps heating after it stops: in a
small room that overshoots by several degrees and can flip the whole house between heat and cool. Instead each unit's
setpoint is placed relative to its rooms' reading every minute:
`setpoint = reading + kp × (target − predicted reading) + integral`, at most 2 °F past the room, with the reading
predicted 10 min ahead from its trend. Once the room is on track to pass the target by 0.5 °F the setpoint goes 2 °F
behind the reading so the unit stops; it restarts 0.6 °F short. The gain comes from the model's learned effect of the
unit on its own rooms (a powerful unit in a small room gets a small gain; never above 1), the integral covers a cold
night's steady load, and setpoints move at most every 5 minutes on the unit's 0.5 °C grid. The model-based controller
plans *targets* and runs the same loop in its simulation, so its predictions match what is sent.
The loop also sets the **fan speed** on the units in `fan_units` (the two minisplits by default; the ducted air handler
keeps its fan): quiet for a gentle push, then low and medium as it pushes harder, auto when a room is far from target.
A slower fan means less output at the compressor's lowest speed, so a strong unit in a small room runs longer and
softer instead of in short bursts. The model learns each fan speed's share of a unit's output from the log.

## Experiment days
From the card's home panel ("Experiment while nobody's home": 4, 6, 8 or 10 h), the units under Room Climate or Model
control take turns while the house is empty (`experiment.py`): everything idle (the house drifts), one unit at a time at
a steady push (minisplits sweep their fan speeds quiet → auto, then back), and an idle coast after each run. One mode
for the whole run; the house floor (63 °F) and ceiling (72 °F) still hold. The last hour is normal control, so the
house is back on schedule when the time is up; Stop ends it at once. Every experiment minute is tagged (`exp`) in the
log. It gives the fit what everyday running doesn't: one unit's effect on every room at a time, and fan speeds compared
in the same conditions.

## Model-based control ("would do" mode: shown, not sent)
A learned thermal model plus a model-predictive optimizer. HA refits the model every night at 3:40 on the last 14 days
of the minute log; the optimizer plans every 5 minutes next to today's controller and its decisions are logged and
shown on the card's **Model** page, with live prediction accuracy (30/60/120 min ahead, replaying what the units
actually did, vs "nothing changes"), predicted-vs-actual charts and the learned room x unit sensitivities.
- `custom_components/room_climate/model.py` – grey-box model: each room's loss to outdoors, sun gain, directed coupling
  to other rooms (heat rising up the stairs), sun overhead and on east/south/west walls (from the sun's height and
  bearing, so a south room warms at midday and a west one late; each room learns its own mix), each unit's
  heating/cooling effect and lag (a warm coil keeps heating
  after the compressor stops), and the units' own inverter loop.
- `custom_components/room_climate/optimizer.py` – every few minutes, tries heat/cool and setpoints (two blocks: now and
  later), simulates ~2 h ahead and minimizes Σ priority × (miss outside the comfort band)², plus charges for mode
  switches, setpoint moves and energy. Priorities and their schedules are the weights.
  A room at priority 0 ("don't care", e.g. an empty bedroom) costs nothing inside `dont_care_floor`..`dont_care_ceiling`
  (55-80 F), doesn't count toward heating vs cooling or the house error; the card's tiers are 0, 2 and 10.
- Cycling guard (`core.cycle_guard`, applied to every unit the model runs): whatever the planner asks, once a
  compressor starts nothing we send may stop it for `min_run_min` (15), once it stops nothing may start it for
  `min_off_min` (10), and nothing may start it a 4th time within an hour (`max_starts_h`, 3). Only the direction that
  would flip the compressor is held (a running unit can still be pushed harder, a resting one turned down or off);
  it steps aside for a room past its hard limit and for a house heat <-> cool switch. 0 turns a part off. A unit that
  stops on its own at its setpoint isn't ours to hold. Holds show in the unit's reason as `[held: ...]`.
- `custom_components/room_climate/datalog.py` – the minute log in `/config/room_climate_data` the model learns from.
- `custom_components/room_climate/fit.py` – fits the model to logs (pure Python; non-negative ridge regression on
  30-min windows, unit sensor rooms detected from the log) and checks it by predicting held-out data 2 h ahead; a fit
  is only `usable` if it beats "nothing changes" for every room. `tools/fit_model.py` runs it from the command line.
- `custom_components/room_climate/mpc.py` – the optimizer in "would do" mode plus live accuracy tracking.
- `sim/coupled.py` + `tools/compare_controllers.py` – the simulated house (real rooms, schedules and priorities;
  quantized sensors; 0.5 °C unit setpoints; real sun path) and a head-to-head of today's controller vs the optimizer.

Tests: plain-Python runners in `tests/` (`python3 tests/test_model.py` etc.); the card's are in `dev/test_editor.html`.

## Install (HACS)
1. HACS → ⋮ → **Custom repositories** → add `https://github.com/kirencaldwell/ha-climate-app`, category **Integration**, then download **Room Climate**.
2. Add `room_climate:` to `configuration.yaml` and restart Home Assistant.
3. Add the card to a dashboard: `type: custom:room-map-card` (the integration loads the card's JavaScript itself; no resource to add).
   Optional card keys: `theme: tech`, `north: left`, `floorplan`, `image_size`, `floor_views` (see the header of `room-map-card.js`).
4. Rooms/units are seeded from `default_config.json` on first run and then stored in `.storage/room_climate`; the entity ids in the seed are placeholders until the hardware exists.

**Updating:** push to GitHub; HACS shows an update, click **Update**, then restart HA (Python changes) and refresh the browser (card changes). Bump `version` in `manifest.json` so browsers pick up a new card.

Manual install also works: copy `custom_components/room_climate` into HA's `config/custom_components/`.

## Status
Core logic and simulator are tested (13 tests). The integration loads in a real Home Assistant container and its websocket API was exercised end to end with fake sensors; it has not driven real climate entities, and there is no hardware yet.
Not built yet: editing rooms/units from the UI, outdoor-temperature awareness, away mode.
