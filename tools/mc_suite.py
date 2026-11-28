"""The whole controller analysis in one parallel run: every experiment's jobs go into one pool (longest first, so
the cores stay busy), each result is appended to a JSON-lines file the moment it finishes, and a rerun skips jobs
already there (so an interrupted run resumes, and a change to one experiment only recomputes that one).

    python3 tools/mc_suite.py CONFIG.json [--workers 10] [--out reviews/suite/results.jsonl] [--only general,cycle]

Then: ~/.local/share/room-climate-watch/analysis-venv/bin/python tools/mc_report.py   (builds the PDF)

Experiments (tag):
  general  random disturbances of the size seen in the real logs, 15 h from 17:00 (see sim/disturbed.py)
  cycle    disturbances built to provoke the heat/cool limit cycle
  tune     the joint planner's cycling charges, with a perfect model (to isolate the planner from model error)
  margin   how fast the observer learns (stability margin), on the cycle scenario
  long     72 h on the cycle scenario: drift and bursts of switching
  trace    three draws kept as time series, for the example figures
"""
import argparse, json, os, sys, time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import monte_carlo as mc  # noqa: E402

CONTROLLERS = ["today", "base", "naive", "offs", "gain", "gate", "all", "all+leak", "oracle", "joint", "joint+obs",
               "joint-oracle"]
SUITE = [
    dict(tag="general", n=28, hours=15, cycle=False, seed=1, variants=CONTROLLERS),
    dict(tag="cycle", n=28, hours=15, cycle=True, seed=2, variants=CONTROLLERS),
    dict(tag="tune", n=16, hours=15, cycle=False, seed=3, variants=[
        "joint-oracle:unit_start_cost=0.15/compressor_start_cost=0.4", "joint-oracle:unit_start_cost=0.6/compressor_start_cost=1.6",
        "joint-oracle:unit_start_cost=1.5/compressor_start_cost=4.0", "joint-oracle:unit_start_cost=3.0/compressor_start_cost=8.0",
        "today", "oracle"]),
    dict(tag="margin", n=12, hours=15, cycle=True, seed=5, variants=[
        "all:noise=0.05", "all:noise=0.2", "all", "all:noise=3.2", "all:forget_h=2", "all:forget_h=48",
        "all:scale_std=1.0", "all:scale_std=0.1"]),
    dict(tag="long", n=8, hours=72, cycle=True, seed=7, variants=["today", "base", "all", "joint+obs"]),
    dict(tag="trace", n=3, hours=15, cycle=True, seed=2, trace=True, variants=["today", "base", "all", "joint+obs"]),
]


def cost(tag_job):
    tag, job = tag_job
    c = 21.0 if job[2].startswith("joint") else 12.0
    return c * job[4] / 15.0


def run(item):
    tag, job = item
    r = mc.run_one(job)
    r["tag"] = tag
    r["key"] = f"{tag}|{job[1]}|{job[2]}"
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "reviews", "suite", "results.jsonl"))
    ap.add_argument("--only")
    ap.add_argument("--start", default="2026-10-19T17:00:00-07:00")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    cfg = cfg.get("data", cfg)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            done = {json.loads(x)["key"] for x in f if x.strip()}
    only = set(a.only.split(",")) if a.only else None
    jobs = []
    for ex in SUITE:
        if only and ex["tag"] not in only:
            continue
        for i in range(ex["n"]):
            for v in ex["variants"]:
                key = f"{ex['tag']}|{i}|{v}"
                if key in done:
                    continue
                jobs.append((ex["tag"], (cfg, i, v, ex["seed"], ex["hours"], 1.0, a.start, ex["cycle"], ex.get("trace", False))))
    jobs.sort(key=cost, reverse=True)
    print(f"{len(jobs)} jobs to run ({len(done)} already done), {a.workers} workers", file=sys.stderr, flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool, open(a.out, "a") as f:
        for k, r in enumerate(pool.imap_unordered(run, jobs, chunksize=1), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if k % 20 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} jobs, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
