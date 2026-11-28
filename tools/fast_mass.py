"""Does a FAST thermal mass explain Bedroom 3's warm-then-fall swings after a compressor start?

    ~/.local/share/room-climate-watch/venv/bin/python tools/fast_mass.py [--hours 40]

The fitted model gives each room one slow mass state (time constants 0.5-8 h). A heat pulse that warms the air and
then relaxes within ~30 min needs a faster one. Causal replay of the real log with Bedroom 3's mass state varied
(time constant, coupling strength) and its leak scaled; the choice is made on the first 60% of the predictions and scored
on the last 40%. Nothing is written to the house.
"""
import argparse, os, sys
from datetime import datetime
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import comfort_fix as cf  # noqa: E402
import comfort_watch as w  # noqa: E402
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))
import model as hm  # noqa: E402

ROOM, STATE = "bedroom_3", {}


def init(model_dict, rows):
    STATE["m0"], STATE["rows"] = model_dict, rows


def evaluate(params):
    tau_h, k, c_scale = params
    m = hm.HouseModel.from_dict(STATE["m0"])
    r = m.rooms[ROOM]
    r.mass_tau_h, r.mass_k = tau_h, k
    r.leak = {u: v * c_scale for u, v in r.leak.items()}
    rows = STATE["rows"]
    preds, errs, outdoor, last, starts, was_on = [], [], None, None, [], False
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
                    p["T"], _, _ = hm.step(m, p["T"], outdoor, sun, modes, sps, ran, span / n, p["l"], hold=True, fans=fans, masses=p["m"])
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
                preds.append({"t0": now, "t": now, "k0": k_, "s0": st[ROOM], "T": dict(st), "done": set(), "l": {}, "m": {}})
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
    d = cf.call({"type": "room_climate/model"})[0]
    rows = w.rows_since(a.hours)
    r0 = d["model"]["rooms"][ROOM]
    cur = (r0["mass_tau_h"], r0["mass_k"], 1.0)
    grid = [(t, k, c) for t in (0.08, 0.17, 0.25, 0.5, 1.0) for k in (1.0, 3.0, 6.0, 12.0) for c in (1.0, 1.5, 2.0)] + [cur]
    with Pool(10, initializer=init, initargs=(d["model"], rows)) as pool:
        res = pool.map(evaluate, grid)
    base = next(o for p, o in res if p == cur)
    print(f"Bedroom 3 from {len(rows)} min of the real log. current fit: mass tau {cur[0]} h, k {cur[1]:.2f}")
    print(f"current: train 60/120 {base['train60'][0]:.2f}/{base['train120'][0]:.2f}  test 60/120 {base['test60'][0]:.2f}/{base['test120'][0]:.2f}  | windows with a compressor start, test 60/120 {base['testev60'][0]:.2f}/{base['testev120'][0]:.2f}  ('nothing changes' {base['testev60'][1]:.2f}/{base['testev120'][1]:.2f})")
    print(" mass tau(h)  k    leak x |  train 60   120 |  test 60   120 | compressor-start windows, test 60  120")
    for p, o in sorted(res, key=lambda r: r[1]["train60"][0] + r[1]["train120"][0])[:12]:
        print(f"   {p[0]:5.2f}  {p[1]:5.1f}  {p[2]:4.1f}  |  {o['train60'][0]:5.2f} {o['train120'][0]:5.2f} |  {o['test60'][0]:5.2f} {o['test120'][0]:5.2f} |  {o['testev60'][0]:5.2f} {o['testev120'][0]:5.2f}")


if __name__ == "__main__":
    main()
