import json, os, sys
import numpy as np
sys.argv = [sys.argv[0]] + sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import est_lab as L
from multiprocessing import Pool
import coupled

def main():
    design = L.DESIGNS[sys.argv[1] if len(sys.argv) > 1 else "band"]
    runs = [json.loads(l) for l in open(os.path.join(L.HERE, "..", "reviews", "estimator", "runs.jsonl")) if l.strip()]
    cfg = json.load(open(os.path.expanduser("~/.local/share/room-climate-watch/ha/.storage/room_climate"))); cfg = cfg.get("data", cfg)
    with Pool(9, initializer=L._init, initargs=(cfg,)) as pool:
        preds = pool.map(L._work, [(r, design) for r in runs])
    rooms = sorted({k for r in runs for k in r["real"]})
    print(f"{'room':16s} {'mean real':>9s} {'mean pred':>9s} {'bias':>6s} {'RMSE':>6s} {'corr':>5s}  {'real^2-pred^2 (mean)':>20s}")
    for rid in rooms:
        pr = np.array([p[0][rid]["rms"] for r, p in zip(runs, preds) if rid in p[0]])
        rl = np.array([r["real"][rid]["rms"] for r, p in zip(runs, preds) if rid in p[0]])
        print(f"{rid:16s} {rl.mean():9.2f} {pr.mean():9.2f} {(pr-rl).mean():+6.2f} {np.sqrt(((pr-rl)**2).mean()):6.2f} {np.corrcoef(pr,rl)[0,1]:5.2f}  {(rl**2-pr**2).mean():20.2f}")
    # by weight regime and start time
    import collections
    by = collections.defaultdict(list)
    for r, p in zip(runs, preds):
        by[r["start"][11:16]].append((r["house"], p[1]))
    print("\nhouse error by start time: real vs predicted")
    for k, v in sorted(by.items()):
        print(" ", k, "n=%d real %.2f pred %.2f" % (len(v), np.mean([a for a, _ in v]), np.mean([b for _, b in v])))


if __name__ == '__main__':
    main()
