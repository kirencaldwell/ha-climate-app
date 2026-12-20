"""Replay the last 24 hours (or any window) with a version of the controller, for the debug site's Replay page.

Three runs over the same window, same weather, same starting temperatures:
  real    what really happened (from the minute log)
  follow  the simulated house (the fitted thermal model) driven by the commands the units really got: how far the
          simulation itself is from reality, and the fair baseline
  new     the simulated house run by the controller in --code (planner, steadying rules, cycling guard, the house's
          current settings, schedules and priorities)
"new" against "follow" is what the controller change did; "follow" against "real" is the simulation's own error.

    ~/room-climate-watch/venv/bin/python tools/replay_day.py [--code ~/ha-climate-v2] [--hours 24] [--end ISO] --out FILE
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.expanduser("~/.local/share/room-climate-watch")
DATA = os.path.join(BASE, "ha", "room_climate_data")
MODEL = os.path.join(BASE, "ha", "room_climate_model.json")
RUNNING = ("heating", "cooling", "drying")


def real_run(rows, rooms_cfg, start, end, every):
    """Metrics and a trace from the log itself, defined as the replay defines them."""
    unit_of = {r["id"]: r.get("unit") for r in rooms_cfg}
    trace, starts, was, since, short = [], {}, {}, {}, {}
    within_w = all_w = 0.0
    for r in rows:
        t = datetime.fromisoformat(r["t"])
        if t < start or t >= end:
            continue
        for rid, v in (r.get("rooms") or {}).items():
            p = v.get("prio") or 0
            if p >= 1 and unit_of.get(rid) and v.get("temp") is not None and v.get("target") is not None:
                all_w += p; within_w += p * (abs(v["temp"] - v["target"]) <= 1.0)
        for uid, u in (r.get("units") or {}).items():
            on = u.get("action") in RUNNING
            if uid in was and on != was[uid]:
                if on:
                    starts[uid] = starts.get(uid, 0) + 1
                elif uid in since and (t - since[uid]).total_seconds() < 15 * 60:
                    short[uid] = short.get(uid, 0) + 1     # a run under 15 min (the guard's minimum run)
                since[uid] = t
            was[uid] = on
            starts.setdefault(uid, 0); short.setdefault(uid, 0)
        m = int((t - start).total_seconds() // 60)
        if m % every == 0:
            trace.append({"t": r["t"],
                          "rooms": {rid: [v["temp"], v["target"]] for rid, v in (r.get("rooms") or {}).items()
                                    if v.get("temp") is not None and v.get("target") is not None},
                          "units": {uid: [u.get("state"), u.get("sp"), int(u.get("action") in RUNNING)]
                                    for uid, u in (r.get("units") or {}).items()}})
    return {"within": round(within_w / all_w, 3) if all_w else None, "starts": starts, "starts_total": sum(starts.values()),
            "short_runs": short, "trace": trace}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", default=os.path.expanduser("~/ha-climate-v2"), help="checkout whose controller to replay")
    ap.add_argument("--hours", type=float, default=24)
    ap.add_argument("--end", help="end of the window (local ISO); default: the last full 5 minutes in the log")
    ap.add_argument("--every", type=int, default=5, help="minutes between plans (live: 5)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=MODEL, help="house model JSON (default: the live one)")
    ap.add_argument("--runs", default="follow,new", help="which simulated runs")
    ap.add_argument("--set", action="append", default=[], help="override a setting for the simulated runs: name=JSON value")
    a = ap.parse_args()
    code = os.path.abspath(os.path.expanduser(a.code))
    sys.path.insert(0, os.path.join(code, "tools"))
    sys.path.insert(1, os.path.join(code, "custom_components", "room_climate"))
    sys.path.append(HERE)
    import learned_house as lh  # noqa: E402
    import model as hm  # noqa: E402
    import replay  # noqa: E402
    import comfort_fix  # noqa: E402  the debug site's websocket client: the house's live settings, rooms and units

    g = comfort_fix.call({"type": "room_climate/get"})[0]
    cfg = {"settings": g.get("settings") or {}, "rooms": g["rooms"], "units": g["units"]}
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg["settings"][k] = json.loads(v)
    L = lh.Log(lh.load_days(DATA))
    m = hm.HouseModel.from_dict(json.load(open(a.model)))
    tz = L.t0.tzinfo
    last = L.t0 + timedelta(minutes=L.n - 1)
    end = datetime.fromisoformat(a.end).replace(tzinfo=tz) if a.end else last.replace(minute=last.minute - last.minute % 5, second=0, microsecond=0)
    end = min(end, last)
    from zoneinfo import ZoneInfo
    end = end.astimezone(ZoneInfo("America/Los_Angeles"))
    start = end - timedelta(hours=a.hours)
    try:
        ver = subprocess.run(["git", "-C", code, "log", "-1", "--format=%h %s"], capture_output=True, text=True).stdout.strip()
    except OSError:
        ver = "?"
    out = {"made": datetime.now().astimezone().isoformat(), "start": start.isoformat(), "end": end.isoformat(), "code": ver,
           "code_path": code, "set": a.set, "model_fitted": m.fitted if hasattr(m, "fitted") else None,
           "rooms": [{"id": r["id"], "name": r.get("name"), "unit": r.get("unit")} for r in g["rooms"]],
           "units": [{"id": u["id"], "name": u.get("name")} for u in g["units"]]}
    rows = []
    d = start.date()
    while d <= end.date():
        p = os.path.join(DATA, f"{d}.jsonl")
        for fn in (p + ".gz", p):
            if os.path.exists(fn):
                import gzip
                with (gzip.open if fn.endswith(".gz") else open)(fn, "rt") as f:
                    for line in f:
                        try:
                            rows.append(json.loads(line))
                        except ValueError:
                            pass
        d += timedelta(days=1)
    rows = sorted({r["t"]: r for r in rows if "t" in r}.values(), key=lambda r: r["t"])
    out["real"] = real_run(rows, g["rooms"], start, end, 10)
    for name, follow in [(r, r == "follow") for r in a.runs.split(",")]:
        t0 = time.time()
        res = replay.run_night(L, m, cfg, start, a.hours, every_min=a.every, trace_every=10, follow=follow)
        res["seconds"] = round(time.time() - t0)
        out[name] = res
        print(f"{name}: within {res.get('within')} starts {res.get('starts_total')} short runs {sum(res['short_runs'].values())} "
              f"({res['seconds']} s)", flush=True)
    tmp = a.out + ".tmp"
    json.dump(out, open(tmp, "w"), default=str)
    os.replace(tmp, a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
