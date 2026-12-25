"""The joint planner as a service on the mini PC: it follows the Green's minute log, runs the same planner code
(mpc.ShadowPlanner) on the same inputs, and records its plan next to the live one.

    ~/room-climate-watch/venv/bin/python tools/planner_service.py [--out DIR] [--once]

Inputs, all read-only:
  - the minute rows: `ssh green tail` of /config/room_climate_data/<today>.jsonl (temperatures, unit states, power and
    compressor speed, outdoor, sun, the live plan to compare with), every 60 s;
  - the thermal model (/config/room_climate_model.json) and, once at start, the live planner's saved state
    (.storage/room_climate_tracking: observer corrections and recent readings), so the two start from the same place;
  - rooms, units, settings and openings from room_climate/get (websocket, every 5 min);
  - the hourly outdoor forecast the Green logs in its rows (row["forecast"]).
Sun and forecast ahead: the Green's own (room_climate/planner_inputs, v0.51.0+); on an older Green, the latest logged
irradiance is held. At start it also takes the live planner's last plan and due changes, so the fees match.

Sending: only for units listed in the setting external_units, room_climate/external_plan after each plan. The Green uses
those decisions while they're fresh (external_stale_s) and falls back on its own planner otherwise; its cycling guard
applies either way. With external_units empty the service is a pure shadow.

Output: <out>/YYYY-MM-DD.jsonl, one line per plan: {"t", "ms", "svc": {run, next, cost, house}, "live": {...}, "agree"}.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))
sys.path.insert(0, os.path.expanduser("~/ha-climate-app/tools"))
import core, mpc, model as hm  # noqa: E402

GREEN = "green"
DATA = "/config/room_climate_data"
MODEL = "/config/room_climate_model.json"
TRACK = "/config/.storage/room_climate_tracking"


def ssh(cmd: str, timeout=60) -> str:
    return subprocess.run(["ssh", GREEN, cmd], capture_output=True, text=True, timeout=timeout, check=True).stdout


def ws(msg: dict):
    import comfort_fix as cf   # the websocket helper (reads the token itself; it's never printed)
    try:
        r = cf.call(msg)
    except SystemExit as e:   # comfort_fix exits on an error reply: make it an exception the caller can handle
        raise RuntimeError(f"{msg.get('type')} failed") from e
    return r[0] if isinstance(r, list) else r


def room_from(d: dict) -> core.Room:
    w = lambda v: int(float(v)) if float(v) == int(float(v)) else float(v)   # as __init__._weight
    pt = lambda s: datetime.fromisoformat(s) if s else None
    return core.Room(id=d["id"], name=d.get("name", d["id"]), unit=d.get("unit"), sensor=d.get("sensor"),
                     priority=w(d.get("priority", 3)), default_temp=float(d.get("default_temp", 68)),
                     schedule=[core.ScheduleEntry(list(e["days"]), e["start"], float(e["temp"])) for e in d.get("schedule", [])],
                     priority_schedule=[core.PriorityEntry(list(e["days"]), e["start"], w(e["priority"]))
                                        for e in d.get("priority_schedule", [])],
                     hold_temp=d.get("hold_temp"), hold_until=pt(d.get("hold_until")),
                     hold_priority=None if d.get("hold_priority") is None else w(d["hold_priority"]),
                     floor=int(d.get("floor", 1)), shape=d.get("shape", {}))


def unit_from(d: dict) -> core.Unit:
    return core.Unit(id=d["id"], entity=d["entity"], min_setpoint=float(d.get("min_setpoint", 61)),
                     max_setpoint=float(d.get("max_setpoint", 88)))


class Service:
    def __init__(self, out_dir: str):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.sh = mpc.ShadowPlanner()
        self.last_t = None
        self.cfg, self.cfg_at = None, 0.0
        self.model_sig = None
        self.forecast = None   # (fetched at, [(t, F)])
        self.sun_now = None    # (elev, az, ghi, dni, dhi) from the latest row
        self.lat = self.lon = None
        self.inputs, self.inputs_at, self.irr = None, 0.0, None
        self.sent_at = None

    # --- inputs ---
    def refresh_config(self, force=False):
        if not force and time.time() - self.cfg_at < 300:
            return
        self.cfg = ws({"type": "room_climate/get"})
        self.cfg_at = time.time()
        if self.lat is None:
            c = ws({"type": "get_config"})
            self.lat, self.lon = c.get("latitude"), c.get("longitude")

    def refresh_inputs(self, force=False):
        """The Green's hourly forecast and 15-min sunshine estimate (room_climate/planner_inputs, v0.51.0+)."""
        if not force and time.time() - self.inputs_at < 300:
            return
        self.inputs_at = time.time()
        try:
            d = ws({"type": "room_climate/planner_inputs"})
        except Exception as e:  # noqa: BLE001 - an older Green: keep the logged forecast and held sun
            self.inputs = None
            return
        p = datetime.fromisoformat
        self.inputs = d
        if d.get("forecast"):
            self.forecast = (p(d["forecast"]["at"]), [(p(x[0]), x[1]) for x in d["forecast"]["points"] if x[1] is not None])
        self.irr = None if not d.get("irr") else (p(d["irr"]["at"]), [(p(x[0]), *x[1:]) for x in d["irr"]["points"]])
        return d

    def seed_prev(self):
        """Start from the live planner's last plan and its due changes, so the hold and commitment fees match."""
        d = self.inputs or {}
        p = datetime.fromisoformat
        if d.get("prev"):
            self.sh.joint.prev = (p(d["prev"]["at"]), d["prev"]["mode"], d["prev"]["pattern"])
        self.sh.joint.due = {u: (lab, p(t)) for u, (lab, t) in (d.get("due") or {}).items()}
        if d.get("house") in ("heat", "cool", "off"):
            self.sh.jhouse = core.HouseState(d["house"], p(d["house_since"]) if d.get("house_since") else None)

    def irradiance_at(self, t):
        f = self.irr
        if f is None or datetime.now().astimezone() - f[0] > timedelta(hours=1):
            return None
        pts = f[1]
        for (ta, *a), (tb, *b) in zip(pts, pts[1:]):
            if ta <= t <= tb:
                w = (t - ta).total_seconds() / max(1.0, (tb - ta).total_seconds())
                return tuple(x + (y - x) * w for x, y in zip(a, b))
        return None

    def refresh_model(self):
        sig = ssh(f"stat -c %Y {MODEL}").strip()
        if sig != self.model_sig:
            m = hm.HouseModel.from_dict(json.loads(ssh(f"cat {MODEL}")))
            self.sh.set_model(m)
            self.model_sig = sig
            print("model loaded", m.meta.get("fitted"), flush=True)

    def load_state(self):
        d = json.loads(ssh(f"cat {TRACK}"))
        self.sh.load_state(d.get("data"), datetime.now().astimezone())
        print("planner state loaded from the Green", flush=True)

    def new_rows(self, n=180):
        f = ssh(f"ls {DATA}/*.jsonl | tail -1").strip()
        rows = []
        for line in ssh(f"tail -n {n} {f}").splitlines():
            line = line.strip()
            if not (line.startswith("{") and line.endswith("}")):
                continue
            try:
                r = json.loads(line, strict=False)
            except ValueError:
                continue
            t = datetime.fromisoformat(r["t"])
            if self.last_t is None or t > self.last_t:
                rows.append((t, r))
        return rows

    # --- one row ---
    def settings(self):
        return core.settings_from(self.cfg.get("settings"))

    def sun_at_fn(self):
        lat, lon, sv = self.lat, self.lon, self.sun_now

        def sun_at(t):
            irr = self.irradiance_at(t)
            if irr is not None and lat is not None:   # as the Green does it
                return hm.sun_from_irradiance(hm.sun_elevation(t, lat, lon), hm.sun_azimuth(t, lat, lon), *irr)
            if sv is None or lat is None:
                return hm.as_sun(0.0)
            elev0, _, ghi, dni, dhi = sv
            el, az = hm.sun_elevation(t, lat, lon), hm.sun_azimuth(t, lat, lon)
            k = 0.0 if el <= 0 else (math.sin(math.radians(el)) / max(0.05, math.sin(math.radians(max(elev0, 0.5)))))
            k = min(k, 3.0)
            return hm.sun_from_irradiance(el, az, (ghi or 0) * k, (dni or 0) * (1.0 if el > 0 else 0.0), (dhi or 0) * k)
        return sun_at

    def feed(self, t, r, plan=True):
        temps = {rid: v["temp"] for rid, v in (r.get("rooms") or {}).items() if v.get("temp") is not None}
        actual = {}
        for uid, u in (r.get("units") or {}).items():
            if u.get("state") in (None, "unavailable", "unknown"):
                continue
            actual[uid] = {"mode": u["state"], "running": u.get("action") in ("heating", "cooling"), "fan": u.get("fan"),
                           "temp": u.get("temp"), "setpoint": u.get("sp"), "power": u.get("power"), "freq": u.get("freq")}
        s = r.get("sun") or {}
        if s.get("elev") is not None:
            self.sun_now = (s["elev"], s.get("az"), s.get("ghi"), s.get("dni"), s.get("dhi"))
        if r.get("forecast"):
            pts = [(datetime.fromisoformat(p[0]), p[1]) for p in r["forecast"].get("pts", []) if p[1] is not None]
            self.forecast = (t, pts)
        outdoor = r.get("outdoor")
        if outdoor is None:
            outdoor = 50.0
        sun_at = self.sun_at_fn()
        st = self.settings()
        rooms = [room_from(d) for d in self.cfg["rooms"]]
        units = [unit_from(d) for d in self.cfg["units"]]
        self.sh.set_openings(self.cfg.get("openings", []), {x.id: x.unit for x in rooms}, t,
                             (st.opening_conf_floor, st.opening_conf_fresh, st.opening_conf_tau_h))
        self.sh.set_correct(st.observer_on)
        self.sh.observe(t, temps, actual, outdoor, sun_at(t))
        if not plan or not self.sh.due(t):
            return None
        fc = self.forecast
        ahead = outdoor if fc is None or t - fc[0] > timedelta(hours=3) else mpc.along(t, outdoor, fc[1])
        ctl = {u["id"]: u.get("control") for u in self.cfg["units"]}
        fixed = {u.id: (actual[u.id]["mode"], actual[u.id]["setpoint"]) for u in units
                 if ctl.get(u.id) == "thermostat" and u.id in actual}
        t0 = time.time()
        self.sh.run(t, rooms, units, temps, actual, ahead, sun_at, st, (), fixed, {})
        ms = round((time.time() - t0) * 1000)
        jf = self.sh.joint_fields()
        live = ((r.get("mpc") or {}).get("joint")) or {}
        rec = {"t": t.isoformat(), "ms": ms, "error": self.sh.jerror,
               "svc": None if jf is None else {k: jf[k] for k in ("house", "cost", "run", "next")},
               "live": {k: live.get(k) for k in ("house", "cost", "run", "next")}}
        if jf is not None and live.get("run"):
            rec["agree"] = {u: jf["run"].get(u) == live["run"].get(u) for u in live["run"]}
        ext = [x.strip() for x in (st.external_units or "").split(",") if x.strip()]
        dec = {u: {k: v for k, v in (self.sh.decision.get(u) or {}).items() if k in ("mode", "setpoint", "fan", "run", "hvac", "sleep")}
               for u in ext}
        dec = {u: d for u, d in dec.items() if d.get("mode") in ("heat", "cool", "off")}
        if dec and self.sh.jerror is None and jf is not None:
            try:
                ws({"type": "room_climate/external_plan", "decisions": dec, "at": t.isoformat(), "house": jf["house"],
                    "reason": (self.sh.live_reason or "") + " [mini PC]"})
                rec["sent"] = dec
                self.sent_at = time.time()
            except Exception as e:  # noqa: BLE001 - the Green falls back on its own plan once ours is stale
                rec["send_error"] = f"{type(e).__name__}: {e}"
        with open(os.path.join(self.out_dir, t.strftime("%Y-%m-%d") + ".jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    def warm_up(self):
        """Feed the last ~3 h of rows without planning, so the buffers match the live planner's."""
        f = ssh(f"ls {DATA}/*.jsonl | tail -1").strip()
        last_fc = ssh(f"grep '\"forecast\"' {f} | tail -1 || true").strip()   # it's logged hourly: get the latest one
        if last_fc.startswith("{"):
            r = json.loads(last_fc, strict=False)
            self.forecast = (datetime.fromisoformat(r["t"]),
                             [(datetime.fromisoformat(p[0]), p[1]) for p in r["forecast"].get("pts", []) if p[1] is not None])
        rows = self.new_rows(n=200)
        for t, r in rows[:-1]:
            self.feed(t, r, plan=False)
            self.last_t = t
        print(f"warmed up on {len(rows) - 1} rows", flush=True)

    def loop(self, once=False):
        while True:
            try:
                self.refresh_config()
                self.refresh_model()
                self.refresh_inputs()
                for t, r in self.new_rows():
                    rec = self.feed(t, r)
                    self.last_t = t
                    if rec is not None:
                        print(t.strftime("%H:%M"), rec["ms"], "ms", "svc", rec["svc"] and rec["svc"]["run"],
                              "live", rec["live"].get("run"), flush=True)
            except Exception:  # noqa: BLE001 - keep following; a missed minute is fine in shadow
                traceback.print_exc()
            if once:
                return
            time.sleep(60)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.expanduser("~/room-climate-watch/planner_service"))
    ap.add_argument("--once", action="store_true", help="one pass (for a test), then exit")
    a = ap.parse_args()
    svc = Service(a.out)
    svc.refresh_config(force=True)
    svc.refresh_model()
    svc.load_state()
    svc.refresh_inputs(force=True)
    svc.warm_up()
    svc.seed_prev()
    svc.loop(once=a.once)


if __name__ == "__main__":
    main()
