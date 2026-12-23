"""Closed-loop test of planning on expected cost: does planning over plausible houses beat planning on the one fitted
model, when the real house is not the fitted model?

Each draw makes a "real" house: the fitted model with its parameters drawn from the fit's widened uncertainty
(model.sample, the widening measured on held-out days by tools/uncertainty_lab.py), plus every room's unmeasured
disturbance wandering as fitted on the log (particles.py's process). Every controller faces the same drawn house, the
same logged weather and starting temperatures (tools/replay.run_night), so the differences are the controller's:

  today     the live planner on the fitted model with today's settings (gentle cap, leak scale, ...)
  plain     the same planner on the fitted model without the add-on rules (the gentle cap and the leak scale off)
  expected  the planner scoring each plan by its expected cost over k plausible houses (particles.ScenarioSource:
            draws from the same uncertainty, each room's disturbance from a Kalman filter on the readings), no add-on rules

The fan hold and the cycling guard stay as live for all three.

Run: ~/room-climate-watch/venv/bin/python tools/scenario_sim.py --data <dir> --model fit.json --config config.json \
        --train 2026-12-10 --cut 2026-12-17 --start 2026-12-18T21:00 --start 2026-12-19T21:00 --draws 6 [--jobs 4]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))
import learned_house as lh  # noqa: E402
import model as hm  # noqa: E402
import particles as pf  # noqa: E402
import replay  # noqa: E402
import uncertainty_lab as ul  # noqa: E402

WAKE = {"air_handler": (0.86, 20), "minisplit_1": (0.76, 19), "minisplit_2": (0.59, 7)}   # measured 12-22 (coupled.CoupledSim.wake)
NO_RULES = {"steady_units": "", "leak_room_scale": ""}
G = {}


def span(a):
    """The days the run needs: from the day before the disturbance's training start to the day after the last night."""
    from datetime import timedelta
    lo = (datetime.fromisoformat(a.train) - timedelta(days=1)).strftime("%Y-%m-%d")
    hi = max((datetime.fromisoformat(s) + timedelta(hours=a.hours + 24)).strftime("%Y-%m-%d") for s in a.start)
    return lo, hi


def init(a):
    G["a"] = a
    G["L"] = lh.Log(lh.load_days(a.data, *span(a)))
    G["m"] = hm.HouseModel.from_dict(json.load(open(a.model)))
    cfg = json.load(open(a.config)); G["cfg"] = cfg.get("data", cfg)
    G["dist"] = json.load(open(a.dist_json))


def one(job):
    a, L, m, cfg, dist = G["a"], G["L"], G["m"], G["cfg"], G["dist"]
    start, draw, variant = job
    st = datetime.fromisoformat(start)
    st = st.replace(tzinfo=L.t0.tzinfo) if st.tzinfo is None else st
    truth = hm.sample(m, random.Random(1000 + draw), a.inflate)
    plant = {r: (v["tau"], v["sigma"], v["mu"]["day"], v["mu"]["night"]) for r, v in dist.items()}
    kw = dict(truth=truth, plant_dist=plant, seed=draw, plant_wake=WAKE)
    extra = {}
    base = variant
    if "[" in variant:   # e.g. expected[joint_unit_start_cost=4]: the variant with settings changed
        base, rest = variant.split("[", 1)
        for kv in rest.rstrip("]").split(";"):
            k_, v_ = kv.split("=")
            extra[k_] = json.loads(v_)
    if "config" in extra:   # a different room configuration (schedules, priorities) for this variant
        cfg = json.load(open(extra.pop("config"))); cfg = cfg.get("data", cfg)
    if base == "today" and extra:
        kw["settings_over"] = extra
    elif base == "plain":
        kw["settings_over"] = {**NO_RULES, **extra}
    elif base in ("expected", "today+expected"):   # today+expected: the scenarios on top of today's rules
        kw["settings_over"] = {**NO_RULES, **extra} if base == "expected" else extra
        kw["scen"] = pf.ScenarioSource(m, k=a.k, inflate=a.inflate,
                                       dists={r: pf.Dist.from_dict(v) for r, v in dist.items()}, seed=draw)
    t0 = time.time()
    res = replay.run_night(L, m, cfg, st, a.hours, None, a.every, **kw)
    res["secs"] = round(time.time() - t0)
    return start, draw, variant, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--model", required=True); ap.add_argument("--config", required=True)
    ap.add_argument("--train", required=True, help="disturbance fitted on the log from here...")
    ap.add_argument("--cut", required=True, help="...to here (the model's fit cut: test nights after it)")
    ap.add_argument("--start", action="append", required=True); ap.add_argument("--hours", type=float, default=10)
    ap.add_argument("--draws", type=int, default=6); ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--inflate", type=float, default=1000.0); ap.add_argument("--every", type=int, default=15)
    ap.add_argument("--variants", default="today,plain,expected"); ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out")
    a = ap.parse_args()
    a.dist_json = (a.out or "/tmp/scenario_sim") + ".dist.json"
    L = lh.Log(lh.load_days(a.data, *span(a)))
    m = hm.HouseModel.from_dict(json.load(open(a.model)))
    tz = L.t0.tzinfo
    at = lambda s: int(((lambda d: d if d.tzinfo else d.replace(tzinfo=tz))(datetime.fromisoformat(s)) - L.t0).total_seconds() // 60)
    rooms, ts, Y = ul.misses(L, m, at(a.train), at(a.cut))
    dist = ul.fit_dist(L, rooms, ts, Y)
    json.dump(dist, open(a.dist_json, "w"))
    print("disturbance (tau h, sigma F/h, mean day/night):",
          {r: (v["tau"], v["sigma"], round(v["mu"]["day"], 2), round(v["mu"]["night"], 2)) for r, v in dist.items()}, flush=True)
    del L
    jobs = [(s, d, v) for s in a.start for d in range(a.draws) for v in a.variants.split(",")]
    out = []
    with ProcessPoolExecutor(a.jobs, initializer=init, initargs=(a,)) as ex:
        for s, d, v, res in ex.map(one, jobs):
            out.append({"start": s, "draw": d, "variant": v, **res})
            print(f"{s} draw {d} {v:9s} within {res['within']}  rms {res['comfort_rms_F']}  starts {res['starts_total']}  wakes {res.get('wakes')}  "
                  f"short runs {sum(res['short_runs'].values())}  energy {res['energy_unit_h']}  unserved p10 {res['unserved_p10_h']} h"
                  f"  ({res['secs']} s)", flush=True)
    variants = a.variants.split(",")
    print("\nmean over nights x draws (paired: every variant saw the same houses)")
    keys = [("within", "within +-1F share"), ("comfort_rms_F", "comfort RMS F"), ("starts_total", "unit starts"), ("wakes", "wakes from off"),
            ("short", "short runs"), ("energy_unit_h", "energy unit-h"), ("unserved_p10_h", "p10 unserved h")]
    for v in variants:
        rs = [r for r in out if r["variant"] == v]
        vals = {k: np.mean([(sum(r["short_runs"].values()) if k == "short" else r[k]) for r in rs]) for k, _ in keys}
        print(f"  {v:9s} " + "  ".join(f"{lab} {vals[k]:.3f}" for k, lab in keys))
    if "today" in variants:
        for v in variants:
            if v == "today":
                continue
            diffs = []
            for r in out:
                if r["variant"] != v:
                    continue
                b = next(x for x in out if x["variant"] == "today" and x["start"] == r["start"] and x["draw"] == r["draw"])
                diffs.append(r["within"] - b["within"])
            print(f"  {v} - today, within: mean {np.mean(diffs):+.3f}, better in {sum(d > 0 for d in diffs)}/{len(diffs)}")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
