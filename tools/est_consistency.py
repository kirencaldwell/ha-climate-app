"""Does balance.py (pure Python, what Home Assistant runs) agree with the numpy laboratory design it was ported from, and how long does it take?"""
import json, os, sys, time
from datetime import datetime
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import est_lab as L
import balance, core, coupled


def main():
    runs = [json.loads(l) for l in open(os.path.join(L.HERE, "..", "reviews", "estimator", "pairs_all.jsonl")) if l.strip()][:int(sys.argv[1]) if len(sys.argv) > 1 else 6]
    cfg = json.load(open(os.path.expanduser("~/.local/share/room-climate-watch/ha/.storage/room_climate"))); cfg = cfg.get("data", cfg)
    nominal = coupled.the_house()
    dd = []
    for job in runs:
        rooms, units = coupled.rooms_units_from_config(cfg, nominal)
        for r in rooms:
            m = job["mult"].get(r.id, 1.0)
            if m != 1.0:
                r.priority = max(core.MIN_PRIORITY, min(core.MAX_PRIORITY, r.priority * m))
                for e in r.priority_schedule:
                    e.priority = max(core.MIN_PRIORITY, min(core.MAX_PRIORITY, e.priority * m))
        byid = {r.id: r for r in rooms}
        settings = coupled.settings_from_config(cfg)
        t0 = datetime.fromisoformat(job["start"])
        w = coupled.Weather(t0, int(job["hours"] / 24) + 2, mean=job["weather_mean"], seed=job["seed"] * 1000 + job["i"])
        controlled = [r.id for r in rooms if r.unit is not None and r.id in nominal.rooms]
        t = time.time()
        e, res = balance.best_mode(nominal, list(job["init"]), [u.id for u in units], t0, job["hours"], job["init"], w.outdoor, w.sun,
                                   lambda tt, r: core.room_priority(byid[r], tt), lambda tt, r: core.target_temp(byid[r], tt), controlled, settings, block_min=30)
        dt = time.time() - t
        ro, house, mode = L.predict(job, L.DESIGNS["band"], nominal, cfg, None)
        diffs = [abs(res["rooms"][r]["rms"] - ro[r]["rms"]) for r in ro if r in res["rooms"]]
        dd.append(max(diffs))
        print(f"draw {job['i']:3d} {job['tag']:4s} pure-python {dt:5.1f}s mode {res['mode']}/{mode}  house {res['house_error']:.2f} vs numpy {house:.2f}   max room diff {max(diffs):.2f}")
    print("worst room difference over all draws:", round(max(dd), 2))


if __name__ == "__main__":
    main()
