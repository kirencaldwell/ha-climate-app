"""Does the fast achievable-error solver (balance.py) agree with what the house really did?

    python3 tools/achievable_check.py [--start 2026-11-26T06:00 --hours 6]

Replays a window from the mirrored minute logs: starts from the logged temperatures, uses the logged outdoor temperature, sun and
the logged targets and weights, solves for the best unit efforts on the fitted model, and compares the predicted per-room error
with the error the house actually had. A predicted error well below the real one means the planner (or the model) leaves
tracking on the table; close means the physics is the limit.
"""
import argparse, glob, gzip, json, math, os, sys
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))
import balance  # noqa: E402
import model as hm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--start", default="2026-11-26T06:00")
ap.add_argument("--hours", type=float, default=6)
ap.add_argument("--mode", default="auto")
a = ap.parse_args()
base = os.path.expanduser("~/.local/share/room-climate-watch/ha")
m = hm.HouseModel.from_dict(json.load(open(base + "/room_climate_model.json")))
cfg = json.load(open(base + "/.storage/room_climate"))
cfg = cfg.get("data", cfg)
unit_of = {r["id"]: r.get("unit") for r in cfg["rooms"]}
t0 = datetime.fromisoformat(a.start).astimezone()
t1 = t0 + timedelta(hours=a.hours)
rows = []
for f in sorted(glob.glob(base + "/room_climate_data/*")):
    day = os.path.basename(f)[:10]
    if not (t0.strftime("%Y-%m-%d") <= day <= t1.strftime("%Y-%m-%d")):
        continue
    for l in (gzip.open(f, "rt") if f.endswith(".gz") else open(f)):
        try:
            r = json.loads(l)
        except ValueError:
            continue
        tt = datetime.fromisoformat(r["t"])
        if t0 <= tt <= t1:
            rows.append((tt, r))
rows.sort(key=lambda x: x[0])
print(f"{len(rows)} minutes from {t0:%m-%d %H:%M} for {a.hours:g} h")


def at(t):
    return min(rows, key=lambda x: abs((x[0] - t).total_seconds()))[1]


def outdoor(t):
    return at(t).get("outdoor")


def sun(t):
    s = at(t).get("sun") or {}
    if "ghi" in s and s.get("elev") is not None:
        return hm.sun_from_irradiance(s["elev"], s.get("az"), s.get("ghi"), s.get("dni"), s.get("dhi"))
    return {}


first = rows[0][1]
temps0 = {rid: v["temp"] for rid, v in first["rooms"].items() if v.get("temp") is not None}
controlled = [r for r in temps0 if unit_of.get(r)]
units = list(m.units)


def tgt(t, room):
    return at(t)["rooms"][room]["target"]


def wt(t, room):
    return at(t)["rooms"][room].get("prio") or 1


best = None
for mode in (("heat", "cool") if a.mode == "auto" else (a.mode,)):
    p = balance.Problem(m, list(temps0), units, rows[0][0], a.hours, temps0, outdoor, sun, mode=mode)
    prep = balance.Prepared(p, wt, tgt, controlled)
    res = prep.solve()
    print(f"mode {mode}: predicted house error {res['house_error']}  effort {res['effort']}")
    if best is None or res["house_error"] < best["house_error"]:
        best, best_prep = res, prep
# the real thing
real = {}
for rid in controlled:
    es = []
    for tt, r in rows:
        v = r["rooms"].get(rid)
        if v and v.get("temp") is not None:
            es.append((v["temp"] - v["target"], v.get("prio") or 1))
    real[rid] = es
num = sum(w * e * e for es in real.values() for e, w in es)
den = sum(w for es in real.values() for _, w in es)
print(f"\nactual house error {math.sqrt(num / den):.2f}   predicted best {best['house_error']}\n")
print(f"{'room':16s} {'weight':>6s} {'allowed':>7s} | {'pred RMS':>8s} {'pred bias':>9s} | {'real RMS':>8s} {'real bias':>9s}")
for rid in controlled:
    es = [e for e, _ in real[rid]]
    if not es:
        continue
    pr = best["rooms"].get(rid, {})
    print(f"{rid:16s} {pr.get('weight', 0):6.1f} {pr.get('allowed', 0):7.2f} | {pr.get('rms', 0):8.2f} {pr.get('bias', 0):+9.2f} | "
          f"{math.sqrt(sum(e * e for e in es) / len(es)):8.2f} {sum(es) / len(es):+9.2f}")
