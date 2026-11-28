"""Is the model missing a start-up pulse? Bedroom 3's one-step residuals (real minus model, F/h) by minutes since the
compressor started, for minutes where its own unit idles in heat. Model re-started from the real temperatures every
minute, units/weather/sun replayed, so the residual is exactly what the model gets wrong about that minute.

    ~/.local/share/room-climate-watch/venv/bin/python tools/leak_residual.py [--hours 40]
"""
import argparse, os, sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import comfort_fix as cf  # noqa: E402
import comfort_watch as w  # noqa: E402
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))
import model as hm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--hours", type=float, default=40)
a = ap.parse_args()
m = hm.HouseModel.from_dict(cf.call({"type": "room_climate/model"})[0]["model"])
rows = w.rows_since(a.hours)
STEP = 5
bins, outdoor, ton, was_on = {}, None, 0, False
for k in range(len(rows) - STEP):
    r = rows[k]
    outdoor = r.get("outdoor") if r.get("outdoor") is not None else outdoor
    us = r.get("units") or {}
    on = any((x.get("action") in ("heating", "cooling")) for x in us.values())
    ton = ton + 1 if on else 0
    if not on or r.get("house") != "heat" or (us.get("minisplit_2") or {}).get("action") != "idle" or r.get("exp"):
        continue
    sn = r.get("sun") or {}
    sun = hm.sun_from_irradiance(sn.get("elev"), sn.get("az"), sn.get("ghi"), sn.get("dni"), sn.get("dhi"))
    temps = {rid: v["temp"] for rid, v in (r.get("rooms") or {}).items() if v.get("temp") is not None}
    nxt = rows[k + STEP]["rooms"].get("bedroom_3", {}).get("temp")
    if "bedroom_3" not in temps or nxt is None:
        continue
    actual = {u: {"mode": x.get("state"), "setpoint": x.get("sp"), "running": x.get("action") in ("heating", "cooling"), "fan": x.get("fan")}
              for u, x in us.items() if x.get("state") not in (None, "unavailable")}
    modes = {u: (x["mode"] if x["mode"] in ("heat", "cool") else "off") for u, x in actual.items()}
    T, lag, mass = dict(temps), {}, {}
    for _ in range(STEP):
        T, _, _ = hm.step(m, T, outdoor, sun, modes, {u: x["setpoint"] for u, x in actual.items()}, {u: x["running"] for u, x in actual.items()},
                          1 / 60, lag, hold=True, fans={u: x["fan"] for u, x in actual.items()}, masses=mass)
    res = (nxt - T["bedroom_3"]) * 60 / STEP
    meas = (nxt - temps["bedroom_3"]) * 60 / STEP
    bins.setdefault(min(ton // 10, 6) * 10, []).append((res, meas))
print("Bedroom 3, own unit idle in heat, compressor running")
print(" min since start    n   measured F/h   model misses by F/h (real - model)")
for kk, v in sorted(bins.items()):
    n = len(v)
    print(f"   {kk:3d}-{kk + 9:<3d}      {n:4d}    {sum(x for _, x in v) / n:+6.2f}          {sum(x for x, _ in v) / n:+6.2f}")
