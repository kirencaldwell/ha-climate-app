"""How well does the estimator predict WHEN in the window each room's error occurs (the mixing board's per-block view)?
Compares predicted and realized per-room RMS error in consecutive blocks of the window, from est_collect's recorded 15-minute temperatures."""
import json, os, sys
from datetime import datetime, timedelta
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import est_lab as L, balance, core, coupled
from multiprocessing import Pool


def work(args):
    job, block_h, obs = args
    cfg, nom = _C
    rooms, units = coupled.rooms_units_from_config(cfg, nom)
    for r in rooms:
        m = job["mult"].get(r.id, 1.0)
        if m != 1.0:
            r.priority = max(core.MIN_PRIORITY, min(core.MAX_PRIORITY, r.priority * m))
            for e in r.priority_schedule:
                e.priority = max(core.MIN_PRIORITY, min(core.MAX_PRIORITY, e.priority * m))
    byid = {r.id: r for r in rooms}
    settings = coupled.settings_from_config(cfg)
    t0 = datetime.fromisoformat(job["start"])
    w = coupled.Weather(datetime.fromisoformat(job.get("start0", job["start"])), int((job["hours"] + job.get("warm_hours", 0)) / 24) + 2,
                        mean=job["weather_mean"], seed=job["seed"] * 1000 + job["i"])
    ctrl = [r.id for r in rooms if r.unit is not None and r.id in nom.rooms]
    corr = (job.get("corr") or {}) if obs else {}
    est, res = balance.best_mode(nom, list(job["init"]), [u.id for u in units], t0, job["hours"], job["init"], w.outdoor, w.sun,
                                 lambda t, r: core.room_priority(byid[r], t), lambda t, r: core.target_temp(byid[r], t), ctrl, settings,
                                 offsets=corr.get("offsets"), effect_scale=corr.get("effect_scale"), block_min=30)
    out = []
    nblk = int(job["hours"] // block_h)
    for rid, series in job["series"].items():
        if rid not in res["series"]:
            continue
        real = np.array([t - core.target_temp(byid[rid], t0 + timedelta(minutes=15 * (k + 1))) for k, t in enumerate(series)])
        pred = np.array([e for _, e, _ in res["series"][rid]])
        n = min(len(real), len(pred))
        per = int(block_h * 4)
        for b in range(nblk):
            lo, hi = b * per, min(n, (b + 1) * per)
            if hi - lo >= per // 2:
                out.append((rid, b, float(np.sqrt((pred[lo:hi] ** 2).mean())), float(np.sqrt((real[lo:hi] ** 2).mean())),
                            float(np.corrcoef(pred[lo:hi], real[lo:hi])[0, 1]) if np.std(pred[lo:hi]) > 1e-6 and np.std(real[lo:hi]) > 1e-6 else float("nan")))
    return out


_C = None


def init(cfg):
    global _C
    _C = (cfg, coupled.the_house())


def main():
    path = sys.argv[1]; obs = len(sys.argv) > 2 and sys.argv[2] == "obs"; block_h = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
    runs = [json.loads(l) for l in open(path) if l.strip()]
    cfg = json.load(open(os.path.expanduser("~/.local/share/room-climate-watch/ha/.storage/room_climate"))); cfg = cfg.get("data", cfg)
    with Pool(9, initializer=init, initargs=(cfg,)) as pool:
        res = pool.map(work, [(r, block_h, obs) for r in runs])
    rows = [x for r in res for x in r]
    p = np.array([x[2] for x in rows]); q = np.array([x[3] for x in rows])
    cs = np.array([x[4] for x in rows]); cs = cs[~np.isnan(cs)]
    print(f"{len(rows)} room-blocks of {block_h:g} h: predicted vs real RMS error: RMSE {np.sqrt(((p - q) ** 2).mean()):.2f} F, corr {np.corrcoef(p, q)[0, 1]:.2f}, "
          f"bias {np.mean(p - q):+.2f}; within-block shape (signed error over time) mean corr {cs.mean():.2f}")


if __name__ == "__main__":
    main()
