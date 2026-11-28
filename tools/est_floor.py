"""Does adding a per-room error floor (disturbances nobody can predict) improve the estimator? Cross-validated: fit the floor on
half the draws, score on the other half."""
import json, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import est_lab as L


def main():
    path = sys.argv[1]
    design = L.DESIGNS[sys.argv[2] if len(sys.argv) > 2 else "band"]
    runs = [json.loads(l) for l in open(path) if l.strip()]
    cfg = json.load(open(os.path.expanduser("~/.local/share/room-climate-watch/ha/.storage/room_climate"))); cfg = cfg.get("data", cfg)
    with Pool(9, initializer=L._init, initargs=(cfg,)) as pool:
        preds = pool.map(L._work, [(r, design) for r in runs])
    rooms = sorted({k for r in runs for k in r["real"]})
    rows = []   # (run index, room, pred, real)
    for k, (r, p) in enumerate(zip(runs, preds)):
        for rid, v in r["real"].items():
            if rid in p[0]:
                rows.append((k, rid, p[0][rid]["rms"], v["rms"]))
    def evaluate(fit_idx, test_idx, use_floor):
        floor = {}
        for rid in rooms:
            d = [(rl ** 2 - pr ** 2) for k, r2, pr, rl in rows if r2 == rid and k in fit_idx]
            floor[rid] = max(0.0, float(np.mean(d))) if d else 0.0
        err = []
        for k, rid, pr, rl in rows:
            if k in test_idx:
                p2 = np.sqrt(pr ** 2 + (floor[rid] if use_floor else 0.0))
                err.append(p2 - rl)
        return np.array(err), floor
    idx = np.arange(len(runs))
    a, b = set(idx[::2]), set(idx[1::2])
    e0 = np.concatenate([evaluate(a, b, False)[0], evaluate(b, a, False)[0]])
    e1a, fa = evaluate(a, b, True); e1b, fb = evaluate(b, a, True)
    e1 = np.concatenate([e1a, e1b])
    print(f"room RMS error: RMSE without floor {np.sqrt((e0**2).mean()):.3f} (bias {e0.mean():+.3f}), with a cross-validated floor {np.sqrt((e1**2).mean()):.3f} (bias {e1.mean():+.3f})")
    print("floors (F^2) fitted on all draws:", {k: round(v, 2) for k, v in evaluate(set(idx), set(idx), True)[1].items()})


if __name__ == "__main__":
    main()
