"""Is Bedroom 3's leak a heat pulse that dies out, INSTEAD of a constant leak? (small, leaky room: it warms fast and falls fast)

    ~/.local/share/room-climate-watch/venv/bin/python tools/fast_mass.py [--hours 40]

The model's leak is constant while the compressor runs; the one-step residuals say the real leak is ~0 after 25 min.
Causal replay of the real log with the leak replaced by: heat input A * exp(-t/tau) F/h, t the minutes since the compressor
started (A, tau varied), plus an optional share of the old constant leak. Chosen on the first 60% of the predictions,
scored on the last 40%. Nothing is written to the house.
"""
import argparse, math, os, sys
from datetime import datetime
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import comfort_fix as cf  # noqa: E402
import comfort_watch as w  # noqa: E402
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))
import model as hm  # noqa: E402

ROOM, STATE = "bedroom_3", {}
MODE = os.environ.get("MODE", "pulse")  # pulse: additive heat pulse in Bedroom 3 | unitboost: units deliver more right after the compressor starts


def init(model_dict, rows):
    STATE["m0"], STATE["rows"] = model_dict, rows


def evaluate(params):
    amp, tau_min, c_scale = params
    m = hm.HouseModel.from_dict(STATE["m0"])
    r = m.rooms[ROOM]
    r.leak = {u: v * c_scale for u, v in r.leak.items()}
    if MODE == "model_pulse":  # the model's own start-up pulse term (hm.step with a compressor run-time state)
        r.leak_pulse, r.leak_pulse_tau_h = amp, tau_min / 60
    rows = STATE["rows"]
    preds, errs, outdoor, last, starts, was_on, ton = [], [], None, None, [], False, 0
    for k_, row in enumerate(rows):
        outdoor = row.get("outdoor") if row.get("outdoor") is not None else outdoor
        sn = row.get("sun") or {}
        sun = hm.sun_from_irradiance(sn.get("elev"), sn.get("az"), sn.get("ghi"), sn.get("dni"), sn.get("dhi"))
        temps = {rid: v["temp"] for rid, v in (row.get("rooms") or {}).items() if v.get("temp") is not None}
        actual = {u: {"mode": x.get("state"), "setpoint": x.get("sp"), "running": x.get("action") in ("heating", "cooling"),
                      "fan": x.get("fan")} for u, x in (row.get("units") or {}).items() if x.get("state") not in (None, "unavailable")}
        now = datetime.fromisoformat(row["t"])
        on = any(a["running"] for a in actual.values())
        if on and not was_on:
            starts.append(now)
        was_on = on
        ton = ton + 1 if on else 0
        own = actual.get("minisplit_2") or {}
        gate = os.environ.get("GATE", "all")
        house = row.get("house")
        ok = {"all": True, "idle_heat": own.get("mode") == "heat" and not own.get("running"),
              "own_run": bool(own.get("running")), "own_run_heat": bool(own.get("running")) and own.get("mode") == "heat",
              "heat_mode": house == "heat", "cool_mode": house == "cool",
              "other_runs": any(a["running"] for u, a in actual.items() if u != "minisplit_2"),
              "cool_night": house == "cool" and not (sn.get("ghi") or 0) > 20,
              "cool_day": house == "cool" and (sn.get("ghi") or 0) > 20,
              "heat_night": house == "heat" and not (sn.get("ghi") or 0) > 20,
              "heat_day": house == "heat" and (sn.get("ghi") or 0) > 20}[gate]
        pulse = amp * math.exp(-ton / tau_min) if on and amp and ok else 0.0
        # unit-boost mode: every unit that is running delivers (1 + amp * exp(-t / tau)) x its steady effect, t = minutes
        # since the compressor started (amp here is the extra share at the start: 0 = none, 2 = triple)
        f = 1.0 + amp * math.exp(-ton / tau_min) if on else 1.0
        unit_boost = {rid: {u: f for u in m.units} for rid in m.rooms} if MODE == "unitboost" else None
        if actual:
            modes = {u: (x["mode"] if x["mode"] in ("heat", "cool") else "off") for u, x in actual.items()}
            sps = {u: x["setpoint"] for u, x in actual.items()}
            ran = {u: x["running"] for u, x in actual.items()}
            fans = {u: x["fan"] for u, x in actual.items()}
            for p in preds:
                span = (now - p["t"]).total_seconds() / 3600
                if span <= 0:
                    continue
                n = max(1, int(span * 60 / 2 + 0.999))
                for _ in range(n):
                    p["T"], _, _ = hm.step(m, p["T"], outdoor, sun, modes, sps, ran, span / n, p["l"], hold=True, fans=fans, masses=p["m"], offsets={ROOM: pulse} if MODE == "pulse" else None,
                                           effect_scale=unit_boost, comp=p.get("c") if MODE == "model_pulse" else None)
                p["t"] = now
                age = (now - p["t0"]).total_seconds() / 60
                for h in (30, 60, 120):
                    if h not in p["done"] and age >= h and ROOM in temps:
                        p["done"].add(h)
                        ev = any(p["t0"] < t0 <= now for t0 in starts[-6:])
                        errs.append((p["k0"], h, p["T"][ROOM] - temps[ROOM], p["s0"] - temps[ROOM], ev))
            preds[:] = [p for p in preds if len(p["done"]) < 3]
            if k_ % 20 == 0 and ROOM in temps:
                st = {rid: t for rid, t in temps.items() if rid in m.rooms}
                preds.append({"t0": now, "t": now, "k0": k_, "s0": st[ROOM], "T": dict(st), "done": set(), "l": {}, "m": {}, "c": {"h": ton / 60}})
    cut = int(len(rows) * 0.6)
    out = {}
    for part, sel in (("train", lambda k: k < cut), ("test", lambda k: k >= cut)):
        for h in (30, 60, 120):
            for tag, evsel in (("", lambda e: True), ("ev", lambda e: e)):
                v = [e for k, hh, e, _, ev in errs if hh == h and sel(k) and evsel(ev)]
                b = [z for k, hh, _, z, ev in errs if hh == h and sel(k) and evsel(ev)]
                out[f"{part}{tag}{h}"] = ((sum(x * x for x in v) / len(v)) ** 0.5 if v else float("nan"),
                                          (sum(x * x for x in b) / len(b)) ** 0.5 if b else float("nan"), len(v))
    return params, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=40)
    a = ap.parse_args()
    if os.environ.get("MODEL_FILE"):
        import json
        d = {"model": json.load(open(os.environ["MODEL_FILE"]))[os.environ.get("MODEL_KEY", "with pulse")]["model"]}
    else:
        d = cf.call({"type": "room_climate/model"})[0]
    rows = w.rows_since(a.hours)
    r0 = d["model"]["rooms"][ROOM]
    cur = (0.0, 10, 1.0)  # no pulse, the leak as fitted
    grid = ([(a_, t_, c) for a_ in (0.0, 2.0, 4.0, 8.0, 12.0) for t_ in (10, 16, 25) for c in (0.5, 1.0) if not (a_ == 0 and t_ != 10)] if MODE == "model_pulse" else
            [(a_, t_, c) for a_ in (4.0, 8.0, 12.0, 16.0, 20.0) for t_ in (8, 12, 16, 20, 25) for c in (0.0, 0.25, 0.5, 1.0)] if MODE == "pulse"
            else [(a_, t_, c) for a_ in (0.5, 1.0, 2.0, 3.0, 5.0) for t_ in (8, 12, 16, 20, 25) for c in (0.5, 1.0)]) + [cur]
    with Pool(10, initializer=init, initargs=(d["model"], rows)) as pool:
        res = pool.map(evaluate, grid)
    base = next(o for p, o in res if p == cur)
    print(f"Bedroom 3 from {len(rows)} min of the real log. model as fitted (constant leak)")
    print(f"current: train 60/120 {base['train60'][0]:.2f}/{base['train120'][0]:.2f}  test 60/120 {base['test60'][0]:.2f}/{base['test120'][0]:.2f}  | windows with a compressor start, test 60/120 {base['testev60'][0]:.2f}/{base['testev120'][0]:.2f}  ('nothing changes' {base['testev60'][1]:.2f}/{base['testev120'][1]:.2f})")
    print(" pulse F/h  decay min  old leak x |  train 60   120 |  test 60   120 | compressor-start windows, test 60  120")
    for p, o in sorted(res, key=lambda r: r[1]["train60"][0] + r[1]["train120"][0])[:12]:
        print(f"   {p[0]:5.1f}  {p[1]:6d}   {p[2]:7.2f}   |  {o['train60'][0]:5.2f} {o['train120'][0]:5.2f} |  {o['test60'][0]:5.2f} {o['test120'][0]:5.2f} |  {o['testev60'][0]:5.2f} {o['testev120'][0]:5.2f}")


if __name__ == "__main__":
    main()
