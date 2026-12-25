"""Fit the thermal model (model.py) to minute-log rows. Pure Python, so Home Assistant can refit it every night.

For each room, over windows of `window` minutes (overlapping, every `stride`):
    (T_end - T_start) / hours  =  loss*(out - T) + sum c_j*(T_j - T) + solar*sun_h + sum_k sun_k*sun_k (east/south/west
                                  walls) + bias + sum heat_u*y_u+ - sum cool_u*y_u-
with every quantity averaged over the window and y_u+ / y_u- a unit's estimated heating / cooling output (0..1: on
when the log says heating / cooling, scaled by the inverter's response to its setpoint gap). Ridge least squares with
every coefficient except bias held >= 0, so the result stays physical; windows long enough to rise above sensor
quantization (H5100 0.18 F, unit sensors 0.9 F) matter more than more points.

Each unit's lag (how long its effect on the rooms trails its output: a warm coil and ducts keep heating after the
compressor stops) is chosen from a few candidates by how well the training windows are explained.

Which room(s) each unit regulates on is detected from the log: the room whose reading the unit's own reported
temperature tracks (a remote sensor), else its zone's mean plus an offset.

The fit is checked by simulating the held-out last part of the log 2 h ahead from real starting temperatures with the
units' logged outputs, against "nothing changes". A model is only `usable` if it beats that for every room.
"""
from __future__ import annotations

import math
from datetime import datetime

try:
    from . import model as hm
except ImportError:  # offline
    import model as hm  # type: ignore


def _particles():
    try:
        from . import particles
    except ImportError:  # offline
        import particles  # type: ignore
    return particles


def _mean(xs):
    v = [x for x in xs if x is not None]
    return sum(v) / len(v) if v else None


def _median(xs):
    v = sorted(xs)
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


POWER_REF_W = 3000.0  # outdoor unit draw counted as full compressor drive (about its most, heating, at 50 F out)


def compressor_drive(extra: dict):
    """0..1 drive of the shared compressor from the units' telemetry, or None when it isn't reported: its frequency
    over 100 Hz when a unit reports one above 0 (these CN105 units report 0 always, so 0 isn't a reading), else the
    largest input power a unit reports over POWER_REF_W (one of the units reports the whole outdoor unit's draw; the
    others report a few watts or nothing)."""
    hz = [v for k, v in (extra or {}).items() if "compressor_frequency" in k and isinstance(v, (int, float)) and v > 0]
    if hz:
        return min(1.0, max(hz) / 100.0)
    pw = [v for k, v in (extra or {}).items() if k.endswith("input_power") and isinstance(v, (int, float))]
    if pw:
        return min(1.0, max(0.0, max(pw)) / POWER_REF_W)
    return None


def _gap(x: dict):
    """A logged unit's setpoint gap in the direction it's working (None when idle or unknown)."""
    act, sp, rd = x.get("action"), x.get("sp"), x.get("temp")
    if act not in ("heating", "cooling") or sp is None or rd is None:
        return None
    return (sp - rd) if act == "heating" else (rd - sp)


OUT_MIN_SOLO = 60  # minutes of a unit running alone with the outdoor unit's power logged before its output is learned
OUT_SKIP_MIN = 3  # first minutes of a run left out: the compressor is still spinning up


def fit_outputs(rows: list, units: list) -> dict:
    """Each unit's output while running, learned from the outdoor unit's measured draw (compressor_drive) in minutes
    when it runs alone: output = clip(k0 + k1 * gap, ymin, 1), k1 >= 0 (gap: setpoint past its reading in the
    direction it works). -> {unit: {"k0", "k1", "ymin", "minutes"}} for units with enough such minutes."""
    pts = {u: [] for u in units}
    since = {u: None for u in units}  # minute index each unit's current run started
    for k, row in enumerate(rows):
        xs = {u: (row.get("units", {}).get(u) or {}) for u in units}
        run = [u for u in units if xs[u].get("action") in ("heating", "cooling")]
        for u in units:
            since[u] = (since[u] if since[u] is not None else k) if u in run else None
        if len(run) != 1:
            continue
        u = run[0]
        d, g = compressor_drive(row.get("extra")), _gap(xs[u])
        if d is None or g is None or k - since[u] < OUT_SKIP_MIN:
            continue
        pts[u].append((max(-1.0, min(4.0, g)), d))
    res = {}
    for u, v in pts.items():
        if len(v) < OUT_MIN_SOLO:
            continue
        n = len(v)
        mg, md = sum(g for g, _ in v) / n, sum(d for _, d in v) / n
        sgg = sum((g - mg) ** 2 for g, _ in v)
        k1 = max(0.0, sum((g - mg) * (d - md) for g, d in v) / sgg) if sgg > 1e-9 else 0.0
        k0 = md - k1 * mg
        ds = sorted(d for _, d in v)
        ymin = max(0.02, min(max(k0, 0.02), ds[n // 10]))
        res[u] = {"k0": round(max(0.02, k0), 3), "k1": round(k1, 3), "ymin": round(ymin, 3), "minutes": n}
    return res


BAND_MIN_EVENTS = 8      # starts (stops) a unit must have made on its own before its start (stop) threshold is learned
BAND_QUIET_MIN = 10      # a start/stop counts as the unit's own only if its setpoint and mode were unchanged this long


def fit_bands(rows: list, units: list, sensor_rooms: dict) -> dict:
    """Each unit's own on/off band, as the model's unit_output uses it: it starts once its setpoint is more than `start`
    past its reading, and stops once its reading is more than `stop` past its setpoint (heat; mirrored in cool). The
    reading is the model's (the mean of the unit's sensor rooms), so the band is in the terms the planner predicts in.
    Learned from the starts and stops the unit made by itself (setpoint and mode unchanged for BAND_QUIET_MIN), as
    medians; a wall unit that runs on until 2 F over its setpoint (Bedroom 3's) gets stop ~2, and the planner then
    knows a setpoint at the target overshoots. -> {unit: {"start", "stop", "starts", "stops"}} (missing: too few)."""
    ev = {u: {"start": [], "stop": [], "coast": []} for u in units}
    rd_at = {u: [] for u in units}   # the model reading of each minute, for the coast after a stop
    stops = []                       # (unit, minute index, mode, reading at the stop)
    hist = {u: [] for u in units}   # (mode, setpoint) of the last BAND_QUIET_MIN + 1 minutes
    was = {u: None for u in units}
    for row in rows:
        for u in units:
            x = (row.get("units") or {}).get(u) or {}
            md, sp, act = x.get("state"), x.get("sp"), x.get("action")
            h = hist[u]
            h.append((md, sp))
            del h[:-(BAND_QUIET_MIN + 1)]
            on = act in ("heating", "cooling")
            vals = [(row.get("rooms") or {}).get(r, {}).get("temp") for r in sensor_rooms.get(u) or []]
            vals = [v for v in vals if v is not None]
            rd_at[u].append(sum(vals) / len(vals) if vals else None)
            quiet = len(h) > BAND_QUIET_MIN and len(set(h)) == 1 and md in ("heat", "cool") and sp is not None
            if quiet and vals and was[u] is not None and on != was[u]:
                rd = sum(vals) / len(vals)
                err = (sp - rd) if md == "heat" else (rd - sp)   # + : the setpoint is past the reading the way it works
                ev[u]["start" if on else "stop"].append(err if on else -err)
                if not on:
                    stops.append((u, len(rd_at[u]) - 1, md, rd))
            was[u] = on
    for u, k, md, rd in stops:   # how far the reading goes on in the 30 min after the stop
        after = [v for v in rd_at[u][k:k + 31] if v is not None]
        if len(after) > 20:
            ev[u]["coast"].append((max(after) - rd) if md == "heat" else (rd - min(after)))
    res = {}
    for u, e in ev.items():
        got = {}
        if len(e["start"]) >= BAND_MIN_EVENTS:
            got["start"] = round(max(-1.0, min(2.0, sorted(e["start"])[len(e["start"]) // 2] - 0.1)), 2)
        if len(e["stop"]) >= BAND_MIN_EVENTS:
            got["stop"] = round(max(0.0, min(4.0, sorted(e["stop"])[len(e["stop"]) // 2] - 0.1)), 2)
        if len(e["coast"]) >= BAND_MIN_EVENTS:
            got["coast"] = round(max(0.0, min(3.0, sorted(e["coast"])[len(e["coast"]) // 2])), 2)
        if got:
            res[u] = dict(got, starts=len(e["start"]), stops=len(e["stop"]))
    return res


def series(rows: list, rooms: list, units: list, outputs: dict = None):
    """Per-minute lists: times, temps[room], outdoor, sun, y[unit] (signed output, before any fan scaling), unit
    readings, fan mode[unit], leak drive[unit].

    A running unit's output is the outdoor unit's measured draw (compressor_drive) when it's logged, split between the
    units running by what each would give on its own; otherwise what it would give by its output rule (`outputs`:
    unit -> UnitModel with learned k0/k1/ymin, else the defaults), so minutes with and without the power logged are on
    the same scale."""
    ts, out, sun = [], [], []
    T = {r: [] for r in rooms}
    Y = {u: [] for u in units}
    U = {u: [] for u in units}
    F = {u: [] for u in units}
    L = {u: [] for u in units}
    rule = {u: (outputs or {}).get(u) or hm.UnitModel() for u in units}
    for row in rows:
        ts.append(datetime.fromisoformat(row["t"]))
        for r in rooms:
            v = (row.get("rooms", {}).get(r) or {}).get("temp")
            T[r].append(None if v is None else float(v))
        o = row.get("outdoor")
        if o is None:
            o = (row.get("weather") or {}).get("temp")
        out.append(None if o is None else float(o))
        sn = row.get("sun") or {}
        if sn.get("ghi") is not None:  # estimated sunshine (HRRR) when logged; else from the forecast's cloud cover
            sun.append(hm.sun_from_irradiance(sn.get("elev"), sn.get("az"), sn.get("ghi"), sn.get("dni"), sn.get("dhi")))
        else:
            sun.append(hm.sun_vector(sn.get("elev"), sn.get("az"), (row.get("weather") or {}).get("cloud")))
        drive = compressor_drive(row.get("extra"))
        est = {}
        for u in units:
            x = row.get("units", {}).get(u) or {}
            rd = x.get("temp")
            U[u].append(None if rd is None else float(rd))
            F[u].append(x.get("fan"))
            if x.get("action") in ("heating", "cooling"):
                g, d = _gap(x), rule[u]
                est[u] = (1.0 if g is None else max(d.ymin, min(1.0, d.k0 + d.k1 * g)), x["action"] == "heating")
        tot = sum(y for y, _ in est.values())
        for u in units:
            if u not in est:
                Y[u].append(0.0)
                continue
            y, heating = est[u]
            if drive is not None and tot > 0:
                y = drive * y / tot
            Y[u].append(y if heating else -y)
        # Leak drive for idle units (model.leak_inputs): how hard the shared compressor works, else the other units'
        # output in that mode. See compressor_drive.
        modes = {u: (row.get("units", {}).get(u) or {}).get("state") for u in units}
        running = {u: u in est for u in units}
        lk = hm.leak_inputs(modes, running, {u: Y[u][-1] for u in units}, units, drive)
        for u in units:
            L[u].append(lk[u])
    return ts, T, out, sun, Y, U, F, L


FAN_REF = ("auto", "high")  # fan modes counted as full output: the others' factors are relative to these
FAN_GRID = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0)  # relative to the reference speed


def scaled(Y: dict, F: dict, scales: dict) -> dict:
    """Unit outputs with each minute's fan factor applied (scales: unit -> {fan mode: factor})."""
    return {u: [y * scales.get(u, {}).get(f, 1.0) if y else y for y, f in zip(v, F.get(u, [None] * len(v)))]
            for u, v in Y.items()}


def effective(Y: dict, F: dict, m: hm.HouseModel) -> dict:
    """The units' outputs as the model sees them: fan factors, then lags."""
    return with_lags(scaled(Y, F, {u: x.fan_scale for u, x in m.units.items()}), m)


LAGS_MIN = (0, 5, 10, 20, 30)  # candidate unit lags


def lagged(y: list, lag_min: float) -> list:
    """A minute series of unit output seen through a first-order lag of `lag_min` minutes."""
    if lag_min <= 0:
        return list(y)
    a = 1.0 - pow(2.718281828459045, -1.0 / lag_min)
    out, z = [], 0.0
    for v in y:
        z += (v - z) * a
        out.append(z)
    return out


def with_lags(Y: dict, m: hm.HouseModel) -> dict:
    """The units' output series through the model's fitted lags."""
    return {u: lagged(v, (m.units[u].lag_h * 60) if u in m.units else 0.0) for u, v in Y.items()}


def detect_sensor_rooms(T: dict, U: dict, zones: dict) -> dict:
    """unit -> (sensor rooms, offset). A unit fed a room's sensor (remote temperature) reports within about half a
    degree of that room (its 0.5 C rounding); otherwise it reads its own air, taken as its zone's mean plus a bias."""
    res = {}
    for uid, readings in U.items():
        best = None
        own = set(zones.get(uid, []))
        for rid, temps in T.items():
            diffs = [a - b for a, b in zip(readings, temps) if a is not None and b is not None]
            if len(diffs) < 60:
                continue
            mad = _median([abs(x) for x in diffs])
            # With rooms held near the same temperature several can track the unit's reading; its own zone's wins.
            key = (mad > 0.6, rid not in own, mad)
            if best is None or key < best[3]:
                best = (mad, rid, _median(diffs), key)
        if best is not None and best[0] <= 0.6:
            res[uid] = ([best[1]], round(best[2], 2))
            continue
        zone = [r for r in zones.get(uid, []) if r in T]
        diffs = []
        for k, a in enumerate(readings):
            m = _mean([T[r][k] for r in zone])
            if a is not None and m is not None:
                diffs.append(a - m)
        res[uid] = (zone, round(_median(diffs), 2) if diffs else 0.0)
    return res


def solve(A: list, b: list, free: set, lam: float = 1e-3, iters: int = 3000) -> list:
    """min |Ax - b|^2 + lam*|x|^2 (standardized columns) with x_j >= 0 unless j in `free`: projected coordinate
    descent on the normal equations (a dozen or two columns, so plain Python is quick enough)."""
    p, n = len(A[0]), len(A)
    scale = [max(1e-12, (sum(row[j] ** 2 for row in A) / n) ** 0.5) for j in range(p)]
    G = [[0.0] * p for _ in range(p)]
    h = [0.0] * p
    for row, y in zip(A, b):
        z = [row[j] / scale[j] for j in range(p)]
        for i in range(p):
            zi = z[i]
            if zi == 0.0:
                continue
            h[i] += zi * y
            Gi = G[i]
            for j in range(p):
                Gi[j] += zi * z[j]
    for i in range(p):
        h[i] /= n
        for j in range(p):
            G[i][j] /= n
        G[i][i] += lam
    x = [0.0] * p
    for _ in range(iters):
        delta = 0.0
        for j in range(p):
            Gj = G[j]
            v = (h[j] - sum(Gj[k] * x[k] for k in range(p)) + Gj[j] * x[j]) / Gj[j]
            if j not in free and v < 0.0:
                v = 0.0
            delta = max(delta, abs(v - x[j]))
            x[j] = v
        if delta < 1e-10:
            break
    return [x[j] / scale[j] for j in range(p)]


def _lin_solve(A: list, b: list) -> list:
    """Solve A x = b (small, dense) by Gaussian elimination with partial pivoting."""
    n = len(b)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[piv][c]) < 1e-15:
            return [0.0] * n
        M[c], M[piv] = M[piv], M[c]
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            if f:
                Mr, Mc = M[r], M[c]
                for k in range(c, n + 1):
                    Mr[k] -= f * Mc[k]
    x = [0.0] * n
    for c in range(n - 1, -1, -1):
        x[c] = (M[c][n] - sum(M[c][k] * x[k] for k in range(c + 1, n))) / M[c][c]
    return x


OE_HORIZON_MIN, OE_STEP_MIN, OE_EVERY_MIN, OE_ITERS = 120, 5, 30, 25
OE_PRIOR = 0.01  # pull toward the slope fit, relative to each parameter's curvature there: keeps poorly seen ones put


MASS_TAUS_H = (0.5, 1.0, 2.0, 4.0, 8.0)  # candidate mass time constants for refine_mass
PULSE_TAUS_MIN = (12, 25)  # candidate decay times (min) of the start-up pulse, choose_pulse
PULSE_SIZES = (0.0, 6.0, 12.0)  # candidate sizes (F/h), with the room's constant leak kept whole or halved
PULSE_MIN_LEAK = 1.0  # F/h of fitted leak a room must have before it's offered a start-up pulse
PULSE_MIN_GAIN = 0.03  # share the combined (training + held-out) 2 h error must fall by for the pulse to be kept
PULSE_MAX_WORSE = 0.01  # ... while neither part may get this much worse
MASS_K_MAX = 20.0  # 1/h: the air settling on its mass within a few minutes is as fast as 5-minute steps can follow


def after_series(Y: dict, Lk: dict, tau_min: float) -> dict:
    """Unit id -> per minute: its leak drive x exp(-minutes since it last ran / tau_min) (0 before it has run, and while
    it runs, when the leak drive is 0 anyway). The after-run leak's input (RoomModel.leak_after)."""
    out = {}
    for u, ys in Y.items():
        lk = Lk.get(u)
        if lk is None:
            continue
        since, row = None, []
        for k, y in enumerate(ys):
            if y and y > 0:
                since = 0
            elif since is not None:
                since += 1
            row.append(0.0 if since is None or not lk[k] else lk[k] * math.exp(-since / tau_min))
        out[u] = row
    return out


def comp_on_series(Y: dict) -> list:
    """Per minute: 1 while any unit is running (the shared compressor is on), else 0."""
    n = max((len(v) for v in Y.values()), default=0)
    return [1 if any(abs(v[i]) > 1e-9 for v in Y.values() if i < len(v)) else 0 for i in range(n)]


def pulse_shapes(on: list, tau_min: float) -> list:
    """Per minute exp(-t_on / tau) while the compressor is on (t_on: minutes since it started), 0 while off."""
    out, t = [], 0
    for o in on:
        t = t + 1 if o else 0
        out.append(pow(2.718281828459045, -(t - 0.5) / tau_min) if o else 0.0)
    return out


def mass_series(v: list, tau_h: float) -> list:
    """A room's mass temperature each minute, driven by its readings (dM/dt = (T - M) / tau): what the model's mass
    would be given the room's real history, so a path can start from it."""
    a = 1.0 - pow(2.718281828459045, -1.0 / (tau_h * 60))
    out, M = [], None
    for t in v:
        if t is not None:
            M = t if M is None else M + (t - M) * a
        out.append(M)
    return out


def refine_paths(rid: str, rm: hm.RoomModel, T: dict, out: list, sun: list, Ye: dict, Lk: dict, end: int,
                 horizon: int = OE_HORIZON_MIN, step: int = OE_STEP_MIN, every: int = OE_EVERY_MIN,
                 iters: int = OE_ITERS, tau_h: float = 0.0, Pk: list = None, pulse_tau_min: float = 0.0,
                 want_cov: bool = False, D: list = None, start: int = 0, keep=None, Ak: dict = None, after_tau_min: float = 0.0,
                 rate_keep=None, rate_w: float = 0.0, rate_min: int = 30):
    """Refine one room's parameters (from the slope fit) so that its simulated paths match its readings.

    From every `every` minutes of its training part (before `end`), the room is simulated `horizon` minutes ahead the
    way validate does (Euler steps of `step` minutes, inputs averaged over each step), with its neighbours, the
    weather, the sun and the units at what was logged, and its own temperature simulated. The squared miss at every
    step along every path is minimised by projected Levenberg-Marquardt with forward sensitivities (the model is linear
    in its parameters but a path isn't: the room's own temperature feeds back through loss and coupling). Parameters
    stay >= 0 except bias. With `tau_h`, the room gets a mass state of that time constant, starting each path from
    mass_series, and its coupling to the air (mass_k) is fitted too. With `Pk` (per minute exp(-t_on / tau) while the
    compressor runs, see pulse_shapes) the room gets a start-up pulse whose size (F/h) is fitted too. -> (room model,
    report). With `D` (per minute, how open the room's door is, 0..1) the room also gets door terms (RoomModel.door_coupling,
    door_bias). `start`: paths from that minute on (with iters=0: score a held-out part); `keep(minute)`: only paths
    starting where it's true. `Ak` (unit id -> per minute leak drive x exp(-minutes since that unit last ran / after_tau_min),
    see after_series): the room also gets an after-run leak (RoomModel.leak_after) for its own units.
    `rate_keep(minute)` with `rate_w` > 0: also match the room's measured drift (F/h) over the `rate_min`-minute windows
    starting where it's true (from `start` to `end`): each adds the residual rate_w x (modelled - measured rate), the
    modelled rate taken at the logged temperatures and inputs. For quiet stretches, where the room drifts on its own:
    a 2 h path fit dominated by a unit's bursts can get the drift between them wrong (12-24, Davis's Room)."""
    nbrs, us, own = list(rm.coupling), list(rm.heat), list(rm.leak)
    names = (["loss"] + [f"c:{j}" for j in nbrs] + ["solar"] + [f"sun:{k}" for k in hm.WALLS] + ["bias"]
             + [f"h:{u}" for u in us] + [f"k:{u}" for u in us] + [f"l:{u}" for u in own])
    th0 = ([rm.loss] + [rm.coupling[j] for j in nbrs] + [rm.solar] + [rm.sun_dir.get(k, 0.0) for k in hm.WALLS]
           + [rm.bias] + [rm.heat[u] for u in us] + [rm.cool[u] for u in us] + [rm.leak[u] for u in own])
    if Pk is not None:
        names.append("pulse")
        th0.append(rm.leak_pulse if rm.leak_pulse_tau_h * 60 == pulse_tau_min else 0.0)
    if tau_h > 0:
        names.append("mass")
        th0.append(rm.mass_k if rm.mass_tau_h == tau_h else 0.0)
    aus = [u for u in own if Ak and u in Ak]
    names += [f"a:{u}" for u in aus]
    th0 += [rm.leak_after.get(u, 0.0) if rm.leak_after_tau_h * 60 == after_tau_min else 0.0 for u in aus]
    if D is not None:
        names += [f"o:{j}" for j in nbrs] + ["door"]
        th0 += [rm.door_coupling.get(j, 0.0) for j in nbrs] + [rm.door_bias]
    p, nb_n, bias_i = len(names), len(nbrs), names.index("bias")
    mi = names.index("mass") if tau_h > 0 else None
    oi = names.index(f"o:{nbrs[0]}") if (D is not None and nbrs) else None
    signed = {bias_i} | ({names.index("door")} if D is not None else set())
    beta = (1.0 - pow(2.718281828459045, -step / (tau_h * 60))) if tau_h > 0 else 0.0
    h = step / 60.0
    Tr = T[rid]
    Ms = mass_series(Tr, tau_h) if tau_h > 0 else None
    segs = []  # [(start temp, start mass, [(outdoor, [neighbour temps], other features, target or None)])]
    for a in range(start, max(0, end - horizon), every):
        if Tr[a] is None or (keep is not None and not keep(a)):
            continue
        steps = []
        for k in range(a, a + horizon, step):
            sl = slice(k, k + step)
            o = _mean(out[sl])
            nb = [_mean(T[j][sl]) for j in nbrs]
            dk = _mean(D[sl]) if D is not None else None
            if o is None or any(v is None for v in nb) or (D is not None and dk is None):
                break
            sv = hm.mean_sun(sun[sl])
            g = ([sv.get("h", 0.0)] + [sv.get(w, 0.0) for w in hm.WALLS] + [1.0]
                 + [sum(max(0.0, y) for y in Ye[u][sl]) / step for u in us]
                 + [sum(min(0.0, y) for y in Ye[u][sl]) / step for u in us]
                 + [sum(Lk[u][sl]) / step for u in own] + ([sum(Pk[sl]) / step] if Pk is not None else []))
            ga = [sum(Ak[u][sl]) / step for u in aus]
            steps.append((o, nb, g, Tr[k + step] if k + step < len(Tr) else None, dk, ga))
        if sum(st[3] is not None for st in steps) >= 3:
            segs.append((Tr[a], Ms[a] if Ms else None, steps))
    rrows = []  # (phi in `names` order, measured F/h): the drift-rate residuals
    if rate_keep is not None and rate_w > 0:
        for a in range(start, max(0, end - rate_min), 5):
            z = a + rate_min
            if Tr[a] is None or Tr[z] is None or not rate_keep(a):
                continue
            acc, ok = None, True
            for k in range(a, z):
                t = Tr[k] if Tr[k] is not None else Tr[a]
                o = out[k]
                nb = [T[j][k] for j in nbrs]
                if o is None or any(v is None for v in nb):
                    ok = False
                    break
                sv = hm.mean_sun(sun[k:k + 1])
                ph = ([o - t] + [v - t for v in nb] + [sv.get("h", 0.0)] + [sv.get(w, 0.0) for w in hm.WALLS] + [1.0]
                      + [max(0.0, Ye[u][k] or 0.0) for u in us] + [min(0.0, Ye[u][k] or 0.0) for u in us]
                      + [Lk[u][k] or 0.0 for u in own] + ([Pk[k]] if Pk is not None else [])
                      + ([0.0] if tau_h > 0 else []) + [Ak[u][k] for u in aus])
                if D is not None:
                    ph += [0.0] * (nb_n + 1)
                acc = ph if acc is None else [x + y for x, y in zip(acc, ph)]
            if ok and acc is not None:
                rrows.append(([x / rate_min for x in acc], (Tr[z] - Tr[a]) * 60.0 / rate_min))
    if not segs:
        return rm, {"paths": 0}

    def evaluate(th, need_j=True):
        """(cost, J'J, J'r, residual count) of the paths at th."""
        H = [[0.0] * p for _ in range(p)] if need_j else None
        gr = [0.0] * p
        cost, cnt = 0.0, 0
        a_base = th[0] + sum(th[1:1 + nb_n])
        o_sum = sum(th[oi:oi + nb_n]) if oi is not None else 0.0
        km = th[mi] if mi is not None else 0.0
        for t0, M0, steps in segs:
            t, M = t0, M0
            S = [0.0] * p
            R = [0.0] * p  # d(mass)/d(params)
            for o, nb, g, tgt, dk, ga in steps:
                phi = [o - t] + [v - t for v in nb] + g + ([M - t] if mi is not None else []) + ga
                if D is not None:
                    phi += [dk * (v - t) for v in nb] + [dk]
                a_self = a_base + (dk * o_sum if oi is not None else 0.0)
                f = sum(th[j] * phi[j] for j in range(p))
                if need_j:
                    if mi is None:
                        S2 = [S[j] + h * (phi[j] - a_self * S[j]) for j in range(p)]
                    else:
                        S2 = [S[j] + h * (phi[j] - (a_self + km) * S[j] + km * R[j]) for j in range(p)]
                        R = [R[j] + beta * (S[j] - R[j]) for j in range(p)]
                    S = S2
                if mi is not None:
                    M = M + beta * (t - M)
                t = t + h * f
                if abs(t) > 500:
                    return float("inf"), H, gr, cnt
                if tgt is None:
                    continue
                r = t - tgt
                cost += r * r
                cnt += 1
                if need_j:
                    for i in range(p):
                        Si = S[i]
                        if Si:
                            gr[i] += Si * r
                            Hi = H[i]
                            for j in range(i, p):
                                Hi[j] += Si * S[j]
        for ph, b in rrows:
            r = rate_w * (sum(th[j] * ph[j] for j in range(p)) - b)
            cost += r * r
            if need_j:
                for i in range(p):
                    Si = rate_w * ph[i]
                    if Si:
                        gr[i] += Si * r
                        Hi = H[i]
                        for j in range(i, p):
                            Hi[j] += Si * rate_w * ph[j]
        if need_j:
            for i in range(p):
                for j in range(i):
                    H[i][j] = H[j][i]
        return cost, H, gr, cnt

    c0, H0, g0, cnt = evaluate(th0)
    if not cnt or c0 == float("inf"):
        return rm, {"paths": len(segs)}
    prior = [OE_PRIOR * max(H0[j][j], 1e-9) for j in range(p)]

    def total(c, th):
        return c + sum(prior[j] * (th[j] - th0[j]) ** 2 for j in range(p))

    th, c, H, gr = list(th0), c0, H0, g0
    best = total(c, th)
    mu, it = 1e-3, 0
    for it in range(1, iters + 1):
        grad = [gr[j] + prior[j] * (th[j] - th0[j]) for j in range(p)]
        free = [j for j in range(p) if j in signed or th[j] > 1e-12 or grad[j] < 0]
        A = [[H[i][j] + ((prior[i] + mu * max(H[i][i], 1e-9)) if i == j else 0.0) for j in free] for i in free]
        dx = _lin_solve(A, [-grad[i] for i in free])
        cand = list(th)
        for i, d in zip(free, dx):
            cand[i] = th[i] + d if i in signed else max(0.0, th[i] + d)
        if mi is not None:
            cand[mi] = min(MASS_K_MAX, cand[mi])
        cn, Hn, gn, _ = evaluate(cand)
        tn = total(cn, cand)
        if tn < best:
            gain = (best - tn) / best if best > 0 else 0.0
            th, c, H, gr, best = cand, cn, Hn, gn, tn
            mu = max(1e-7, mu / 3)
            if gain < 1e-4:
                break
        else:
            mu *= 4
            if mu > 1e4:
                break
    q = dict(zip(names, th))
    unc = None
    if want_cov:
        unc = path_cov(names, th, H, prior, c, cnt, bias_i)
    new = hm.RoomModel(loss=round(q["loss"], 4), solar=round(q["solar"], 3), bias=round(q["bias"], 3),
                       sun_dir={k: round(q[f"sun:{k}"], 3) for k in hm.WALLS},
                       heat={u: round(q[f"h:{u}"], 3) for u in us}, cool={u: round(q[f"k:{u}"], 3) for u in us},
                       coupling={j: round(q[f"c:{j}"], 4) for j in nbrs}, leak={u: round(q[f"l:{u}"], 3) for u in own},
                       mass_k=round(q.get("mass", 0.0), 4), mass_tau_h=tau_h if q.get("mass", 0.0) > 0 else 0.0,
                       leak_pulse=round(q.get("pulse", 0.0), 3),
                       leak_pulse_tau_h=round(pulse_tau_min / 60, 5) if q.get("pulse", 0.0) > 0 else 0.0,
                       door_coupling={j: round(q[f"o:{j}"], 4) for j in nbrs} if D is not None else dict(rm.door_coupling),
                       door_bias=round(q["door"], 3) if D is not None else rm.door_bias,
                       leak_after={u: round(q[f"a:{u}"], 3) for u in aus} if aus else dict(rm.leak_after),
                       leak_after_tau_h=(round(after_tau_min / 60, 4) if any(q[f"a:{u}"] > 0 for u in aus) else 0.0) if aus
                       else rm.leak_after_tau_h)
    rate_rmse = None
    if rrows:
        rate_rmse = round((sum((sum(th[j] * ph[j] for j in range(p)) - b) ** 2 for ph, b in rrows) / len(rrows)) ** 0.5, 3)
    return new, {"paths": len(segs), "iters": it, "path_rmse_slope_fit_F": round((c0 / cnt) ** 0.5, 2),
                 "rate_rows": len(rrows), "rate_rmse_Fph": rate_rmse,
                 "path_rmse_F": round((c / cnt) ** 0.5, 2), "sse": c, **({"unc": unc} if unc else {})}


def _inv(A: list) -> list:
    """Inverse of a small dense matrix (Gauss-Jordan, partial pivoting); None if singular."""
    n = len(A)
    M = [list(map(float, row)) + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-15:
            return None
        M[c], M[p] = M[p], M[c]
        d = M[c][c]
        M[c] = [v / d for v in M[c]]
        for r in range(n):
            if r != c and M[r][c]:
                f = M[r][c]
                M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    return [row[n:] for row in M]


def path_cov(names, th, H, prior, sse, cnt, bias_i) -> dict:
    """How sure the path fit is of a room's parameters: the Laplace approximation s^2 (J'J + prior)^-1 at the fit, s^2
    the paths' mean squared miss. Parameters pinned at their bound of 0 (and not pushing to leave it) count as known:
    they get no spread. The paths overlap and their misses are correlated, so this is too narrow as it stands: how much
    to widen it is measured on held-out data (tools/uncertainty_lab.py), not assumed. -> {"names", "theta", "cov", "s2",
    "n"} (cov over every name, zeros for the pinned)."""
    p = len(names)
    free = [j for j in range(p) if j == bias_i or th[j] > 1e-9]
    if not free or cnt <= p:
        return None
    s2 = sse / max(1, cnt - p)
    inv = _inv([[H[i][j] + (prior[i] if i == j else 0.0) for j in free] for i in free])
    if inv is None:
        return None
    cov = [[0.0] * p for _ in range(p)]
    for a, i in enumerate(free):
        for b, j in enumerate(free):
            cov[i][j] = s2 * inv[a][b]
    return {"names": list(names), "theta": [float(v) for v in th], "cov": cov, "s2": s2, "n": cnt}


def room_uncertainty(rid: str, rm: hm.RoomModel, T, out, sun, Ye, Lk, end, comp_on) -> dict:
    """path_cov at a room's final fitted parameters (mass and start-up pulse as chosen), from its training paths."""
    Pk = pulse_shapes(comp_on, rm.leak_pulse_tau_h * 60) if rm.leak_pulse and rm.leak_pulse_tau_h > 0 else None
    _, rep = refine_paths(rid, rm, T, out, sun, Ye, Lk, end, iters=0, tau_h=rm.mass_tau_h if rm.mass_k else 0.0,
                          Pk=Pk, pulse_tau_min=rm.leak_pulse_tau_h * 60, want_cov=True)
    return rep.get("unc")


def choose_pulse(m: hm.HouseModel, rid: str, ts, T, out, sun, Y, splits, L, comp_on):
    """A start-up pulse for a room with a leak: extra heat right after the compressor starts, decaying with time constant
    from PULSE_TAUS_MIN, of a size from PULSE_SIZES, with the room's constant leak kept or halved (a pulse replaces most
    of a leak that was really a start-up effect). Scored on the room's 2 h predictions with every room simulated together,
    as the planner uses the model (the path fit gives each room its neighbours' real temperatures, which hides a pulse
    that is really a neighbour warming up), on its training part and on its held-out part. Kept only if it helps over
    both together by PULSE_MIN_GAIN and makes neither part worse by more than PULSE_MAX_WORSE: a pulse that helps in one
    stretch of the log only is not a pulse. The held-out part moves forward every night, so a pulse that stops holding up
    on new data is dropped at the next fit. -> report dict (m is changed when kept)."""
    rm = m.rooms[rid]
    leak0 = dict(rm.leak)
    if sum(abs(v) for v in leak0.values()) < PULSE_MIN_LEAK:
        return None

    def score(size, tau, keep):
        rm.leak = {u: v * keep for u, v in leak0.items()}
        rm.leak_pulse, rm.leak_pulse_tau_h = size, (tau / 60 if size else 0.0)
        tr = validate(m, ts, T, out, sun, Y, splits, L, every_min=60, comp_on=comp_on, train_span=True, only=rid)[rid]
        ho = validate(m, ts, T, out, sun, Y, splits, L, every_min=60, comp_on=comp_on, only=rid)[rid]
        if tr["model_rmse_F"] is None or ho["model_rmse_F"] is None:
            return None
        n1, n2 = tr["n"], ho["n"]
        comb = ((n1 * tr["model_rmse_F"] ** 2 + n2 * ho["model_rmse_F"] ** 2) / (n1 + n2)) ** 0.5
        return tr["model_rmse_F"], ho["model_rmse_F"], comb

    base = score(0.0, PULSE_TAUS_MIN[0], 1.0)
    best = None
    if base is not None:
        for size in PULSE_SIZES[1:]:
            for tau in PULSE_TAUS_MIN:
                for keep in (1.0, 0.5):
                    sc = score(size, tau, keep)
                    if sc and sc[0] <= base[0] * (1 + PULSE_MAX_WORSE) and sc[1] <= base[1] * (1 + PULSE_MAX_WORSE) \
                            and sc[2] <= base[2] * (1 - PULSE_MIN_GAIN) and (best is None or sc[2] < best[0][2]):
                        best = (sc, size, tau, keep)
    kept = best is not None
    sc, size, tau, keep = best if kept else (base, 0.0, 0, 1.0)
    rm.leak = {u: v * (keep if kept else 1.0) for u, v in leak0.items()}
    rm.leak_pulse, rm.leak_pulse_tau_h = (size, tau / 60) if kept else (0.0, 0.0)
    info = {"kept": kept, "base_train_holdout_rmse_F": None if base is None else [round(base[0], 3), round(base[1], 3)]}
    if kept:
        info.update({"pulse_f_per_h": size, "tau_min": tau, "leak_kept": keep,
                     "with_pulse_train_holdout_rmse_F": [round(sc[0], 3), round(sc[1], 3)]})
    return info


AFTER_TAUS_MIN = (10, 20)  # after-run leak fade times tried (the 12-24 lab: 10-20 min best on Davis's Room)


def choose_after(m: hm.HouseModel, rid: str, ts, T, out, sun, Y, splits, L, comp_on):
    """An after-run leak for a room whose own unit leaks (RoomModel.leak_after): the room refitted with it, each fade
    time in AFTER_TAUS_MIN, scored like choose_pulse (every room simulated together, training and held-out parts). Kept
    only if it helps over both parts together by PULSE_MIN_GAIN and makes neither worse by more than PULSE_MAX_WORSE.
    -> report dict (m is changed when kept)."""
    rm0 = m.rooms[rid]
    own = [u for u in rm0.leak if u in L]
    if not own or sum(abs(rm0.leak[u]) for u in own) < PULSE_MIN_LEAK:
        return None
    # the path fit needs every neighbour's reading: one without counts as at the room's temperature (no pull)
    Tf = {j: ([v if v is not None else T[rid][k] for k, v in enumerate(T[j])] if j != rid else T[j]) for j in T}
    Pk = pulse_shapes(comp_on, rm0.leak_pulse_tau_h * 60) if (rm0.leak_pulse and comp_on is not None) else None

    def score():
        tr = validate(m, ts, T, out, sun, Y, splits, L, every_min=60, comp_on=comp_on, train_span=True, only=rid)[rid]
        ho = validate(m, ts, T, out, sun, Y, splits, L, every_min=60, comp_on=comp_on, only=rid)[rid]
        if tr["model_rmse_F"] is None or ho["model_rmse_F"] is None:
            return None
        n1, n2 = tr["n"], ho["n"]
        return tr["model_rmse_F"], ho["model_rmse_F"], ((n1 * tr["model_rmse_F"] ** 2 + n2 * ho["model_rmse_F"] ** 2) / (n1 + n2)) ** 0.5

    base = score()
    if base is None:
        return None
    best = None
    for tau in AFTER_TAUS_MIN:
        Ak = after_series(Y, {u: L[u] for u in own}, tau)
        cand, _ = refine_paths(rid, rm0, Tf, out, sun, Y, L, splits[rid], tau_h=rm0.mass_tau_h, Pk=Pk,
                               pulse_tau_min=rm0.leak_pulse_tau_h * 60, Ak=Ak, after_tau_min=tau)
        if not cand.leak_after or not any(v > 0 for v in cand.leak_after.values()):
            continue
        m.rooms[rid] = cand
        sc = score()
        m.rooms[rid] = rm0
        if sc and sc[0] <= base[0] * (1 + PULSE_MAX_WORSE) and sc[1] <= base[1] * (1 + PULSE_MAX_WORSE) \
                and sc[2] <= base[2] * (1 - PULSE_MIN_GAIN) and (best is None or sc[2] < best[0][2]):
            best = (sc, tau, cand)
    info = {"kept": best is not None, "base_train_holdout_rmse_F": [round(base[0], 3), round(base[1], 3)]}
    if best:
        sc, tau, cand = best
        m.rooms[rid] = cand
        info.update({"tau_min": tau, "leak_after": cand.leak_after, "with_train_holdout_rmse_F": [round(sc[0], 3), round(sc[1], 3)]})
    return info


def refine_mass(rid: str, rm: hm.RoomModel, *args, **kw):
    """Every room's mass state, refined from its one-state paths fit `rm`: its time constant is the one of
    MASS_TAUS_H whose paths fit best, and how strongly the air trades heat with it (mass_k) starts at 0 and is pulled
    back toward 0 like every other parameter (OE_PRIOR), so a room that doesn't need it ends up with little or none.
    -> (room model, report)."""
    best = None
    for tau in MASS_TAUS_H:
        cand, rep = refine_paths(rid, rm, *args, tau_h=tau, **kw)
        if rep.get("sse") is not None and (best is None or rep["sse"] < best[1]["sse"]):
            best = (cand, rep)
    if best is None:
        return rm, None
    return best[0], {"tau_h": best[0].mass_tau_h, "mass_k": best[0].mass_k, "path_rmse_F": best[1]["path_rmse_F"]}


def fit(rows: list, layout: dict, window: int = 30, stride: int = 10, holdout: float = 0.25, lam: float = 1e-3,
        paths: bool = True, mass: bool = True, pulse: bool = True, uncertainty: bool = True, after: bool = True):
    """-> (HouseModel, report). layout: {"rooms": {id: {"units": [...], "neighbors": [...]}},
    "units": {id: {"sensor_rooms": [...] (optional: detected when missing), "zone": [...]}}}"""
    rooms, units = list(layout["rooms"]), list(layout["units"])
    learned_out = fit_outputs(rows, units)
    rule = {u: hm.UnitModel(k0=v["k0"], k1=v["k1"], ymin=v["ymin"]) for u, v in learned_out.items()}
    ts, T, out, sun, Y, U, F, Lk = series(rows, rooms, units, rule)
    comp_on = comp_on_series(Y)
    n = len(ts)
    # A room's readings from before its `since` (a sensor that was replaced or moved) aren't the room: leave them out.
    for rid, spec in layout["rooms"].items():
        cut = spec.get("since")
        if cut and rid in T:
            cut = datetime.fromisoformat(cut)
            T[rid] = [None if t < cut else v for t, v in zip(ts, T[rid])]
    split = int(n * (1 - holdout))
    m = hm.HouseModel()
    report = {}
    # A room is fitted once it has `min_hours` of readings (a new or moved sensor joins after a day, not after half the
    # fit window); it's anyone's neighbour only once it covers half the log, since a neighbour missing from a window
    # voids that window for every room it neighbours.
    min_cover, min_hours = 0.5, 24
    have = {r: sum(v is not None for v in T[r]) for r in rooms}
    cover = {r: (have[r] / n if n else 0.0) for r in rooms}
    for r in rooms:
        if have[r] < min_hours * 60:
            report[r] = {"skipped": f"not enough data yet ({have[r] / 60:.0f} of {min_hours} h of readings)"}
    T = {r: v for r, v in T.items() if have[r] >= min_hours * 60}
    neighbour_ok = {r for r in T if cover[r] >= min_cover}
    # Each room trains on the first part of its own readings and is tested on the rest: a room whose sensor started
    # recently has all its readings near the end of the log, inside a split made by time alone.
    splits = {}
    for r, v in T.items():
        idx = [k for k, x in enumerate(v) if x is not None]
        splits[r] = idx[min(len(idx) - 1, int(len(idx) * (1 - holdout)))] if idx else n

    def rooms_fit(Yl):
        """Fit every room with the units' outputs `Yl` -> (room models, per-room report, training SSE)."""
        rooms_m, rep, sse = {}, {}, 0.0
        for rid, spec in layout["rooms"].items():
            if rid not in T:
                continue
            nbrs = [j for j in spec.get("neighbors", []) if j in neighbour_ok and j != rid]
            us = [u for u in spec.get("units", units) if u in Yl]
            own = [u for u in units if rid in layout["units"].get(u, {}).get("zone", [])]  # units serving this room
            cols = (["loss"] + [f"c:{j}" for j in nbrs] + ["solar"] + [f"sun:{k}" for k in hm.WALLS] + ["bias"]
                    + [f"h:{u}" for u in us] + [f"k:{u}" for u in us] + [f"l:{u}" for u in own])
            A, b = [], []
            for a in range(0, max(0, splits[rid] - window), stride):
                z = a + window
                Ti = T[rid][a:z]
                if Ti[0] is None or Ti[-1] is None or sum(v is None for v in Ti) > 0.2 * window:
                    continue
                o = _mean(out[a:z])
                nb = [_mean(T[j][a:z]) for j in nbrs]
                if o is None or any(v is None for v in nb):
                    continue
                Tm = _mean(Ti)
                sv = hm.mean_sun(sun[a:z])
                row = [o - Tm] + [v - Tm for v in nb] + [sv.get("h", 0.0)] + [sv.get(k, 0.0) for k in hm.WALLS] + [1.0]
                row += [sum(max(0.0, y) for y in Yl[u][a:z]) / window for u in us]
                row += [sum(min(0.0, y) for y in Yl[u][a:z]) / window for u in us]  # negative: cooling
                row += [sum(Lk[u][a:z]) / window for u in own]
                A.append(row)
                b.append((Ti[-1] - Ti[0]) / (window / 60))
            if len(A) < 3 * len(cols):
                rep[rid] = {"skipped": f"only {len(A)} usable windows (need {3 * len(cols)})"}
                continue
            x = solve(A, b, free={cols.index("bias")}, lam=lam)
            pred = [sum(r[j] * x[j] for j in range(len(x))) for r in A]
            mb = sum(b) / len(b)
            ss = sum((y - mb) ** 2 for y in b)
            res = sum((y - q) ** 2 for y, q in zip(b, pred))
            sse += res
            r2 = 1 - res / ss if ss > 0 else 0.0
            p = dict(zip(cols, x))
            rooms_m[rid] = hm.RoomModel(loss=round(p["loss"], 4), solar=round(p["solar"], 3), bias=round(p["bias"], 3),
                                        sun_dir={k: round(p[f"sun:{k}"], 3) for k in hm.WALLS},
                                        heat={u: round(p[f"h:{u}"], 3) for u in us},
                                        cool={u: round(p[f"k:{u}"], 3) for u in us},
                                        coupling={j: round(p[f"c:{j}"], 4) for j in nbrs},
                                        leak={u: round(p[f"l:{u}"], 3) for u in own})
            rep[rid] = {"windows": len(A), "r2_rate": round(r2, 3)}
        return rooms_m, rep, sse

    # Each unit's lag: coordinate search over the candidates, by how well the training windows are explained.
    lags = {u: 0 for u in units}
    cache = {}

    def trial(lg, sc=None):
        sc = sc or {}
        key = (tuple(sorted(lg.items())), tuple(sorted((u, tuple(sorted(v.items()))) for u, v in sc.items())))
        if key not in cache:
            Ys = scaled(Y, F, sc)
            cache[key] = rooms_fit({u: lagged(Ys[u], lg.get(u, 0)) for u in Ys})
        return cache[key]

    # Only a unit with one of its own rooms in the fit: otherwise the "best" lag would come from how it happens to
    # line up with other rooms' changes (Bedroom 3's unit got 20 min from the kitchen and Primary bedroom). Those
    # keep 0, and the controller uses its default look-ahead.
    own_fitted = {u for u in units if any(r in T for r in layout["units"].get(u, {}).get("zone", []))}
    if any(Y[u] and any(Y[u]) for u in Y):
        for u in units:
            if u in own_fitted:
                lags[u] = min(LAGS_MIN, key=lambda L: trial({**lags, u: L})[2])
    # Each fan speed's output relative to a reference speed: full fan (auto/high) if the unit has run an hour at it,
    # else the speed it ran at most (whose factor the unit's effect then includes). Only speeds with an hour of running;
    # others count as the reference. By the same training fit.
    scales = {u: {} for u in units}
    ref_fan = {}
    for u in units:
        if u not in own_fitted:
            continue
        minutes = {}
        for y, f in zip(Y[u], F[u]):
            if y:
                minutes[f] = minutes.get(f, 0) + 1
        full = sum(minutes.get(f, 0) for f in FAN_REF)
        ref = "auto" if full >= 60 else max(minutes, key=minutes.get, default=None)
        if ref is None:
            continue
        ref_fan[u] = ref
        refs = set(FAN_REF) if ref in FAN_REF else {ref}
        levels = sorted(f for f, k in minutes.items() if f and f not in refs and k >= 60)
        for _ in range(3):  # coordinate search: a speed's best factor depends on the others', so a few passes
            moved = False
            for level in levels:
                best = min(FAN_GRID, key=lambda g: trial(lags, {**scales, u: {**scales[u], level: g}})[2])
                moved |= scales[u].get(level) != best
                scales[u][level] = best
            if not moved:
                break
    fitted, rep, _ = trial(lags, scales)
    # The slope fit explains each half hour on its own; refine each room so its 2 h simulated paths match too (what
    # the planner and the accuracy checks use). A fast room can otherwise explain its half hours with effects so large
    # that they run away over two hours.
    if paths:
        Ye = {u: lagged(v, lags.get(u, 0)) for u, v in scaled(Y, F, scales).items()}
        for rid in list(fitted):
            fitted[rid], rep[rid]["paths"] = refine_paths(rid, fitted[rid], T, out, sun, Ye, Lk, splits[rid])
            if mass and rep[rid]["paths"].get("sse") is not None:
                # Every room's second state (its mass): a small room's air swings fast around slower walls and
                # furniture, which one temperature can't follow.
                fitted[rid], rep[rid]["mass"] = refine_mass(rid, fitted[rid], T, out, sun, Ye, Lk, splits[rid])
            rep[rid]["paths"].pop("sse", None)
    m.rooms.update(fitted)
    report.update(rep)
    zones = {u: spec.get("zone", []) for u, spec in layout["units"].items()}
    detected = detect_sensor_rooms(T, U, zones)
    for uid, spec in layout["units"].items():
        sr, off = (spec["sensor_rooms"], 0.0) if spec.get("sensor_rooms") is not None else detected.get(uid, ([], 0.0))
        r0 = rule.get(uid) or hm.UnitModel()
        m.units[uid] = hm.UnitModel(sensor_rooms=[r for r in sr if r in m.rooms], sensor_offset=off,
                                    lag_h=round(lags.get(uid, 0) / 60, 4), fan_scale=scales.get(uid, {}),
                                    k0=r0.k0, k1=r0.k1, ymin=r0.ymin)
    bands = fit_bands(rows, list(layout["units"]), {u: m.units[u].sensor_rooms for u in m.units})
    for uid, b in bands.items():
        if uid in m.units:
            m.units[uid].start = b.get("start", m.units[uid].start)
            m.units[uid].stop = b.get("stop", m.units[uid].stop)
            m.units[uid].coast = b.get("coast", m.units[uid].coast)
    report["outputs"] = learned_out
    report["bands"] = bands
    report["lags_min"] = lags
    report["fan_scale"] = {u: {"relative_to": ref_fan.get(u), **v} for u, v in scales.items() if v}
    Yv, sp_v = effective(Y, F, m), {r: splits[r] for r in m.rooms}
    if pulse:
        for rid in list(m.rooms):
            info = choose_pulse(m, rid, ts, T, out, sun, Yv, sp_v, Lk, comp_on)
            if info and isinstance(report.get(rid), dict):
                report[rid]["pulse"] = info
    report["holdout"] = validate(m, ts, T, out, sun, Yv, sp_v, Lk, comp_on=comp_on)
    # A start-up pulse stays only in rooms where it does not make the held-out predictions worse.
    pulsed = [r for r, rm_ in m.rooms.items() if rm_.leak_pulse]
    if pulsed:
        saved = {r: (m.rooms[r].leak_pulse, m.rooms[r].leak_pulse_tau_h, dict(m.rooms[r].leak)) for r in pulsed}
        for r in pulsed:  # without the pulse: its start-up effect and the halving of the constant leak both undone
            keep = report[r]["pulse"].get("leak_kept", 1.0)
            m.rooms[r].leak_pulse = m.rooms[r].leak_pulse_tau_h = 0.0
            m.rooms[r].leak = {u: v / keep for u, v in m.rooms[r].leak.items()}
        plain = validate(m, ts, T, out, sun, Yv, sp_v, Lk, comp_on=comp_on)
        for r, (a, tau, leak_p) in saved.items():
            with_p, without = report["holdout"][r]["model_rmse_F"], plain[r]["model_rmse_F"]
            if with_p is not None and without is not None and with_p <= without * 1.02:
                m.rooms[r].leak_pulse, m.rooms[r].leak_pulse_tau_h, m.rooms[r].leak = a, tau, leak_p
                report[r]["pulse"]["holdout_rmse_F"] = [without, with_p]
            else:
                report[r]["pulse"] = {"dropped": f"held-out {with_p} vs {without} without it"}
        report["holdout"] = validate(m, ts, T, out, sun, Yv, sp_v, Lk, comp_on=comp_on)
    if after:
        changed = False
        for rid in list(m.rooms):
            try:
                info = choose_after(m, rid, ts, T, out, sun, Yv, sp_v, Lk, comp_on)
            except Exception as e:  # never lose a fit over an optional term
                info = {"error": f"{type(e).__name__}: {e}"}
            if info and isinstance(report.get(rid), dict):
                report[rid]["after"] = info
                changed |= bool(info.get("kept"))
        if changed:
            report["holdout"] = validate(m, ts, T, out, sun, Yv, sp_v, Lk, comp_on=comp_on)
    report["split"] = ts[split].isoformat() if 0 <= split < n else None  # trained before this, tested after
    # How sure each room's parameters are (for the model's scenarios: model.sample).
    unc = {}
    if paths and uncertainty:
        for rid, rm_ in m.rooms.items():
            try:
                u_ = room_uncertainty(rid, rm_, T, out, sun, Yv, Lk, splits[rid], comp_on)
            except Exception as e:  # never lose a fit over its error bars
                report.setdefault(rid, {})["unc_error"] = str(e) if isinstance(report.get(rid), dict) else None
                u_ = None
            if u_:
                unc[rid] = u_
    # Every room with enough held-out checks must beat "nothing changes"; at least one must have been checked. A room
    # whose sensor only just started may have none yet: the live accuracy gate (mpc.readiness) still covers it.
    hold = [v for v in report["holdout"].values() if v["n"] >= 5]
    usable = bool(m.rooms) and bool(hold) and all(
        v["model_rmse_F"] is not None and v["no_change_rmse_F"] is not None and v["model_rmse_F"] < v["no_change_rmse_F"]
        for v in hold)
    m.meta = {"fitted": datetime.now().astimezone().isoformat(timespec="seconds"), "usable": usable, "rows": n,
              "window_min": window, "from": ts[0].isoformat() if ts else None,
              "to": ts[-1].isoformat() if ts else None, "report": report, **({"uncertainty": unc} if unc else {})}
    if unc:
        # each room's unmeasured disturbance (doors, people) as a wandering process, for the planner's scenarios
        try:
            dists = _particles().fit_dists(m, rows)
            if dists:
                m.meta["disturbance"] = dists
        except Exception as e:  # noqa: BLE001 - never lose a fit over it
            report["disturbance_error"] = f"{type(e).__name__}: {e}"
    return m, report


def validate(m: hm.HouseModel, ts, T, out, sun, Y, split, L=None, horizon_min: int = 120, step_min: int = 5,
             every_min: int = 30, comp_on: list = None, train_span: bool = False, only: str = None):
    """2 h ahead on the held-out part with the units at their logged output: RMSE of the model vs 'nothing changes'.
    `train_span`: on each room's training part instead (what choose_pulse scores); `only`: report just that room."""
    errs = {r: [] for r in m.rooms}
    base = {r: [] for r in m.rooms}
    n = len(ts)
    splits = split if isinstance(split, dict) else {r: split for r in m.rooms}  # room -> first held-out minute
    MS = {r: mass_series(T[r], m.rooms[r].mass_tau_h) for r in m.rooms if m.rooms[r].mass_k}
    PS = {r: pulse_shapes(comp_on, rm_.leak_pulse_tau_h * 60) for r, rm_ in m.rooms.items()
          if comp_on is not None and rm_.leak_pulse and rm_.leak_pulse_tau_h > 0}
    lo = 0 if train_span else min(splits.values(), default=n)
    since_min = {}   # unit id -> per minute, minutes since it last ran (None before), for after-run leaks
    if any(rm_.leak_after for rm_ in m.rooms.values()):
        for u, ys in Y.items():
            s_, row = None, []
            for y in ys:
                s_ = 0 if (y and y > 0) else (None if s_ is None else s_ + 1)
                row.append(s_)
            since_min[u] = row
    for a in range(lo, n - horizon_min, every_min):
        start = {r: T[r][a] for r in m.rooms if T[r][a] is not None}  # rooms without a reading sit this one out
        if not start:
            continue
        cur = dict(start)
        masses = {r: v[a] for r, v in MS.items() if r in cur}
        for k in range(a, a + horizon_min, step_min):
            seg = slice(k, k + step_min)
            o = _mean(out[seg])
            y = {u: sum(Y[u][seg]) / step_min for u in Y}
            lk = {u: sum(v[seg]) / step_min for u, v in (L or {}).items()}
            d = hm.derivative(m, cur, o, hm.mean_sun(sun[seg]), y, lk, masses,
                              pulse={r: sum(v[seg]) / step_min for r, v in PS.items()} or None,
                              after={u: v[k] / 60 for u, v in since_min.items() if v[k] is not None} or None)
            masses = {r: hm.mass_step(m.rooms[r], v, cur[r], step_min / 60) for r, v in masses.items()}
            cur = {r: cur[r] + d.get(r, 0.0) * step_min / 60 for r in cur}
        z = a + horizon_min
        for r in start:
            in_span = (z <= splits.get(r, n)) if train_span else (a >= splits.get(r, n))
            if in_span and T[r][z] is not None and (only is None or r == only):
                errs[r].append(cur[r] - T[r][z])
                base[r].append(start[r] - T[r][z])

    def rmse(v):
        return round((sum(x * x for x in v) / len(v)) ** 0.5, 2) if v else None

    def bias(v):
        return round(sum(v) / len(v), 2) if v else None

    return {r: {"model_rmse_F": rmse(errs[r]), "model_bias_F": bias(errs[r]), "no_change_rmse_F": rmse(base[r]),
                "n": len(errs[r])} for r in m.rooms}


def layout_for(rooms: list, units: list, since: dict = None) -> dict:
    """Fit layout from the controller's config. Every room with a sensor is modelled, with every other such room as a
    possible neighbour and every unit as a possible influence (non-negative ridge sorts out which matter). A room that
    reads its own unit's sensor is modelled (its unit regulates on it) but isn't anyone's neighbour: it measures the
    unit's airflow, not a room. Unit sensor rooms are detected from the log. `since`: room id -> ISO time before
    which that room's readings are left out (its sensor was replaced or moved)."""
    unit_entity = {u.id: u.entity for u in units}
    sensed = [r for r in rooms if r.sensor]
    own = {r.id for r in sensed if r.sensor == unit_entity.get(r.unit)}
    lay = {"rooms": {}, "units": {}}
    for r in sensed:
        lay["rooms"][r.id] = {"units": [u.id for u in units],
                              "neighbors": [o.id for o in sensed if o.id != r.id and o.id not in own]}
        if (since or {}).get(r.id):
            lay["rooms"][r.id]["since"] = since[r.id]
    for u in units:
        lay["units"][u.id] = {"zone": [r.id for r in sensed if r.unit == u.id]}
    return lay


def backtest(m: hm.HouseModel, rows: list, horizons=(60, 120), every_min: int = 30, step_min: int = 5) -> dict:
    """The fitted model run over logged history: from the real readings every `every_min`, replay what the units, the
    weather and the sun did and predict each room `horizons` minutes ahead. -> {room: {"60": [[iso, F]], ...}}, each
    point at the time it's a prediction for, so it plots against the actual reading at that moment."""
    rooms, units = list(m.rooms), sorted({u for row in rows for u in row.get("units", {})})
    ts, T, out, sun, Y, _, F, Lk = series(rows, rooms, units, m.units)
    comp_on = comp_on_series(Y)
    Y = effective(Y, F, m)
    PS = {r: pulse_shapes(comp_on, rm_.leak_pulse_tau_h * 60) for r, rm_ in m.rooms.items()
          if rm_.leak_pulse and rm_.leak_pulse_tau_h > 0}
    res = {r: {str(h): [] for h in horizons} for r in rooms}
    hmax = max(horizons)
    MS = {r: mass_series(T[r], m.rooms[r].mass_tau_h) for r in rooms if m.rooms[r].mass_k}
    for a in range(0, len(ts) - hmax, every_min):
        cur = {r: T[r][a] for r in rooms if T[r][a] is not None}
        if not cur:
            continue
        masses = {r: v[a] for r, v in MS.items() if r in cur}
        for k in range(a, a + hmax, step_min):
            seg = slice(k, k + step_min)
            d = hm.derivative(m, cur, _mean(out[seg]), hm.mean_sun(sun[seg]), {u: sum(Y[u][seg]) / step_min for u in Y},
                              {u: sum(v[seg]) / step_min for u, v in Lk.items()}, masses,
                              pulse={r: sum(v[seg]) / step_min for r, v in PS.items()} or None)
            masses = {r: hm.mass_step(m.rooms[r], v, cur[r], step_min / 60) for r, v in masses.items()}
            cur = {r: cur[r] + d.get(r, 0.0) * step_min / 60 for r in cur}
            done = k + step_min - a
            if done in horizons:
                for r in cur:
                    res[r][str(done)].append([ts[a + done].isoformat(), round(cur[r], 2)])
    return res
