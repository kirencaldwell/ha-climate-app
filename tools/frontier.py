"""The dynamic trade-off between rooms: what does improving Bedroom 3 cost the rest of the house, with real dynamics?

    ~/.local/share/room-climate-watch/analysis-venv/bin/python tools/frontier.py CONFIG.json [--n 24] [--workers 9]

Weights are the exchange rate: Bedroom 3 = W, Primary bedroom = 5, each main-floor room = 1, held for the whole 15 h run
(17:00 to 08:00: the evening, the night and the morning ramp) on the limit-cycle simulation (a leak that spikes as the
compressor starts, a poorly heated kitchen, cold nights; sim/disturbed.py). Under the hood a weight w means an allowable
error 1/sqrt(w) F (weight 5 -> 0.45 F, weight 1 -> 1 F): the planner minimises the squared error in units of that allowance.
Controllers: the coordinate-descent planner and the joint run/fan planner, each given the TRUE plant (the best that
planner can do, so the frontier is the house's and not the model's), and the realistic planner (nominal model + observer +
switch gate). Same plants, weather and starts across weights. Results: reviews/frontier.jsonl and reviews/frontier.pdf.
"""
import argparse, json, math, os, random, statistics, sys, time
from datetime import datetime
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))
import coupled  # noqa: E402
import core  # noqa: E402
import disturbed  # noqa: E402
import monte_carlo as mc  # noqa: E402

VARIANTS = ("oracle", "joint-oracle", "all")
WEIGHTS = (0.5, 1, 2, 5, 10, 25, 100)
MAIN = ("kitchen", "living_room", "dining_area", "bedroom_1", "bedroom_2")


def allowable_error(w: float) -> float:
    """Weight -> the error (F) that costs as much as 1 F does at weight 1."""
    return 1.0 / math.sqrt(w)


def run(job):
    cfg, variant, W, i, hours, start = job
    weights = {r: 1.0 for r in MAIN}
    weights.update({"primary_bedroom": 5.0, "bedroom_3": float(W)})
    core.room_priority = lambda room, now: weights.get(room.id, 1.0)  # continuous weights for the planner and the scoring
    rng = random.Random(7000 + i)
    d = disturbed.draw(rng, 1.0)
    d.leak_mult, d.leak_boost, d.leak_tau_min = rng.uniform(2.2, 3.0), rng.uniform(0.8, 1.5), rng.uniform(15, 30)
    d.kitchen_gain, d.b1_evening = rng.uniform(0.3, 0.5), rng.uniform(0.5, 1.5)
    nominal = coupled.the_house()
    truth = disturbed.perturbed_truth(nominal, d)
    rooms, units = coupled.rooms_units_from_config(cfg, nominal)
    settings = coupled.settings_from_config(cfg)
    t0 = datetime.fromisoformat(start)
    w = coupled.Weather(t0, 2, mean=rng.uniform(42, 48), seed=7000 + i)
    sim = disturbed.DisturbedSim(truth, t0, w, d, seed=7000 + i, temps={r: 66.5 + rng.uniform(-0.8, 0.8) for r in truth.rooms})
    ctl = mc.Tap(mc.controller(variant, rooms, units, nominal, truth, settings))
    log = []
    t = time.time()
    res = coupled.run(truth, rooms, units, ctl, t0, hours / 24, w, settings, log=log, sim=sim)
    night = [r for r in log if r["t"][11:13] >= "21" or r["t"][11:13] < "07"] or log
    err = {}
    for r in night:
        for rid, v in r["rooms"].items():
            err.setdefault(rid, []).append(v["temp"] - v["target"])
    rms = lambda xs: math.sqrt(sum(x * x for x in xs) / len(xs))
    sw, chatter, worst6 = mc.switch_stats(ctl.modes)
    out = {"variant": variant, "W": W, "i": i, "seconds": round(time.time() - t, 1),
           "b3_rms": rms(err["bedroom_3"]), "b3_max": max(err["bedroom_3"]), "b3_out_share": sum(1 for x in err["bedroom_3"] if abs(x) > 1.5) / len(err["bedroom_3"]),
           "prim_rms": rms(err["primary_bedroom"]),
           "main_mean_abs": statistics.mean(statistics.mean(abs(x) for x in err[r]) for r in MAIN),
           "kitchen_mean": statistics.mean(err["kitchen"]),
           "per_room_rms": {r: rms(v) for r, v in err.items()},
           "weighted_rms": math.sqrt(sum(weights.get(r, 1.0) * statistics.mean(x * x for x in v) for r, v in err.items()) / sum(weights.get(r, 1.0) for r in err)),
           "switches": sw, "starts": res["compressor_starts"]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--start", default="2026-10-19T17:00:00-07:00")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "reviews", "frontier.jsonl"))
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    cfg = cfg.get("data", cfg)
    done = set()
    if os.path.exists(a.out):
        done = {(r["variant"], r["W"], r["i"]) for r in map(json.loads, open(a.out)) }
    jobs = [(cfg, v, W, i, 15, a.start) for i in range(a.n) for W in WEIGHTS for v in VARIANTS if (v, W, i) not in done]
    jobs.sort(key=lambda j: (j[1] != "joint-oracle",))  # the slow ones first
    print(f"{len(jobs)} runs ({len(done)} done) on {a.workers} workers", file=sys.stderr, flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool, open(a.out, "a") as f:
        for k, r in enumerate(pool.imap_unordered(run, jobs), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if k % 20 == 0:
                print(f"  {k}/{len(jobs)} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
