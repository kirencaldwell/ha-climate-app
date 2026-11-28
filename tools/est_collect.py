"""Ground truth for the achievable-error estimator: run the real planner (the joint planner with the observer, as live) in the
disturbed simulator and record what it actually achieved per room, with the inputs the estimator needs to predict it.

    python3 tools/est_collect.py [--n 48] [--hours 12] [--workers 9] [--out reviews/estimator/runs.jsonl] [--seed 1]

Each draw: a plant that differs from the planner's model (sim/disturbed.py), random weather, a start time somewhere in the day,
and in half the draws random per-room weight multipliers (the estimator has to predict what moving a weight does). Results are
appended to the output file as JSON lines; a rerun skips draws already there.
"""
import argparse, json, math, os, random, sys, time
from datetime import datetime, timedelta
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))
import coupled  # noqa: E402
import core  # noqa: E402
import disturbed  # noqa: E402
import monte_carlo as mc  # noqa: E402

CFG = None
STARTS = ["05:00", "11:00", "17:00", "21:00"]


def load_cfg():
    p = os.path.expanduser("~/.local/share/room-climate-watch/ha/.storage/room_climate")
    if not os.path.exists(p):
        p = os.path.join(HERE, "..", "reviews", "config_now.json")
    c = json.load(open(p))
    return c.get("data", c)


VARIANT = "joint+obs"


def draw_job(i, seed, hours, tag="", pair=False):
    rng = random.Random(seed * 7919 + i)
    day = rng.choice([19, 20, 23, 24, 25, 26, 27, 30])
    hh, mm = rng.choice(STARTS).split(":")
    start = datetime(2026, 11 if day >= 19 else 12, day, int(hh), int(mm)).astimezone()
    mult = {}
    if (tag == "mix") if pair else (i % 2):
        for rid in ("living_room", "dining_area", "kitchen", "bedroom_1", "bedroom_2", "primary_bedroom", "bedroom_3"):
            mult[rid] = round(math.exp(rng.uniform(math.log(0.25), math.log(4))), 2)
    return {"i": i, "seed": seed, "start": start.isoformat(), "hours": hours, "mult": mult, "tag": tag, "variant": VARIANT}


def run_job(job):
    cfg = load_cfg()
    i, seed, hours = job["i"], job["seed"], job["hours"]
    rng = random.Random(seed * 1000 + i)
    d = disturbed.draw(rng, 1.0)
    nominal = coupled.the_house()
    truth = disturbed.perturbed_truth(nominal, d)
    rooms, units = coupled.rooms_units_from_config(cfg, nominal)
    for r in rooms:
        m = job["mult"].get(r.id, 1.0)
        if m != 1.0:
            r.priority = max(core.MIN_PRIORITY, min(core.MAX_PRIORITY, r.priority * m))
            for e in r.priority_schedule:
                e.priority = max(core.MIN_PRIORITY, min(core.MAX_PRIORITY, e.priority * m))
    settings = coupled.settings_from_config(cfg)
    t0 = datetime.fromisoformat(job["start"])
    wmean = rng.uniform(40, 55)
    w = coupled.Weather(t0, int(hours / 24) + 2, mean=wmean, seed=seed * 1000 + i)
    init = {r: 66.5 + rng.uniform(-1.0, 1.0) for r in truth.rooms}
    sim = disturbed.DisturbedSim(truth, t0, w, d, seed=seed * 1000 + i, temps=dict(init))
    ctl = mc.controller(job.get("variant", "joint+obs"), rooms, units, nominal, truth, settings)
    log = []
    t = time.time()
    warm = job.get("warm_hours", 0)
    corr = None
    if warm:                                         # let the planner's observer learn the plant first, then score the next `hours`
        coupled.run(truth, rooms, units, ctl, t0, warm / 24, w, settings, log=[], sim=sim)
        obs = getattr(ctl, "observer", None)
        corr = obs.corrections() if obs else None
        init = {r: sim.temps[r] for r in sim.temps}
        t0 = sim.now
    coupled.run(truth, rooms, units, ctl, t0, hours / 24, w, settings, log=log, sim=sim)
    scored = [r for r in rooms if r.unit is not None and r.id in truth.rooms]
    real = {}
    num = den = 0.0
    series = {r.id: [] for r in scored}
    for k, row in enumerate(log):
        tt = datetime.fromisoformat(row["t"])
        for r in scored:
            v = row["rooms"][r.id]
            e = v["temp"] - v["target"]
            wgt = core.room_priority(r, tt)
            num += wgt * e * e
            den += wgt
            if k % 15 == 14:
                series[r.id].append(round(v["temp"], 2))
    for r in scored:
        es = [row["rooms"][r.id]["temp"] - row["rooms"][r.id]["target"] for row in log]
        real[r.id] = {"rms": round(math.sqrt(sum(e * e for e in es) / len(es)), 3), "bias": round(sum(es) / len(es), 3),
                      "worst": round(max(es, key=abs), 3)}
    return {**job, "start0": job["start"], "start": t0.isoformat(), "corr": corr, "weather_mean": wmean, "init": init, "real": real, "house": round(math.sqrt(num / den), 3), "series": series,
            "seconds": round(time.time() - t, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--hours", type=float, default=12)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--offset", type=int, default=0, help="first draw index (to split a run across machines)")
    ap.add_argument("--warm-hours", type=float, default=0, help="run this long first so the planner's observer has learned the plant; score the following --hours")
    ap.add_argument("--variant", default="joint+obs", help='planner variant, e.g. "joint+obs:unit_start_cost=4.5/compressor_start_cost=12.0"')
    ap.add_argument("--pairs", action="store_true", help="each draw twice on the same plant: weights as scheduled (base) and random multipliers (mix)")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "reviews", "estimator", "runs.jsonl"))
    a = ap.parse_args()
    global VARIANT
    VARIANT = a.variant
    done = set()
    if os.path.exists(a.out):
        done = {(json.loads(l)["seed"], json.loads(l)["i"], json.loads(l).get("tag", "")) for l in open(a.out) if l.strip()}
    tags = ("base", "mix") if a.pairs else ("",)
    jobs = [draw_job(i, a.seed, a.hours, tag, a.pairs) for i in range(a.offset, a.offset + a.n) for tag in tags
            if (a.seed, i, tag) not in done]
    for j in jobs:
        j["warm_hours"] = a.warm_hours
    print(f"{len(jobs)} draws to run, {a.workers} workers", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool, open(a.out, "a") as f:
        for k, r in enumerate(pool.imap_unordered(run_job, jobs), 1):
            f.write(json.dumps(r) + "\n"); f.flush()
            print(f"  {k}/{len(jobs)} ({time.time() - t0:.0f}s) house error {r['house']}", flush=True)


if __name__ == "__main__":
    main()
