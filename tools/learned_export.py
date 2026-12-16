"""Export the learned house model (pickle from tools/learned_house.py --save) to the JSON that
custom_components/room_climate/learned.py evaluates in pure Python, and check both give the same predictions.

Run (mini PC): ~/room-climate-watch/venv/bin/python tools/learned_export.py model.pkl room_climate_learned.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np


def trees_of(est) -> dict:
    trees = []
    for it in est._predictors:
        nd = it[0].nodes
        leaf = nd["is_leaf"].astype(bool)
        trees.append({"f": [int(-1 if lf else f) for f, lf in zip(nd["feature_idx"], leaf)],
                      "t": [float(x) for x in nd["num_threshold"]],   # full precision: logged values sit right on the bin edges
                      "l": [int(x) for x in nd["left"]], "r": [int(x) for x in nd["right"]],
                      "m": [int(x) for x in nd["missing_go_to_left"]],
                      "v": [round(float(x), 7) if lf else 0.0 for x, lf in zip(nd["value"], leaf)]})
    return {"base": float(np.ravel(est._baseline_prediction)[0]), "trees": trees}


def main():
    src, dst = sys.argv[1], sys.argv[2]
    import pickle
    M = pickle.load(open(src, "rb"))
    d = {"rooms": M["rooms"], "units": M["units"], "blocks": len(M["room_models"]),
         "unit_models": [trees_of(m) for m in M["unit_models"]],
         # the hybrid's trees only correct its linear part: under another name, so a learned.py from before it refuses the file
         ("room_trees" if M.get("linear") else "room_models"): [trees_of(m) for m in M["room_models"]],
         "meta": {"exported": time.strftime("%Y-%m-%dT%H:%M:%S"), **M.get("meta", {})}}
    if M.get("leak"):
        d["leak"] = True   # the room models also read the shared-compressor leak (learned.py adds it when this is set)
    if M.get("wx"):   # the 6 h history window and the plan's weather (learned_house.wx_feats; learned.py builds the same live)
        import learned_house as lh_
        d["wx"] = {"lags": list(lh_.HIST_LAGS), "hours": lh_.HIST_HOURS, "sun": list(lh_.SUNK)}
    if M.get("linear"):
        d["linear"] = [[{"i": [int(q) for q in np.flatnonzero(np.abs(c) > 1e-9)], "c": [float(v) for v in c[np.abs(c) > 1e-9]], "b": float(b0)}
                        for c, b0 in zip(C, b)] for C, b in M["linear"]]
    room = d.get("room_models") or d["room_trees"]
    with open(dst, "w") as f:
        json.dump(d, f, separators=(",", ":"))
    print(f"wrote {dst}: {os.path.getsize(dst) / 1024:.0f} KiB, "
          f"{sum(len(m['trees']) for m in d['unit_models'] + room)} trees")

    # check: the pure-Python trees give the sklearn predictions on random inputs
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "custom_components", "room_climate"))
    import learned
    rng = np.random.default_rng(0); worst = 0.0
    for est, js in list(zip(M["unit_models"], d["unit_models"])) + list(zip(M["room_models"], room)):
        nf = est.n_features_in_
        X = rng.normal(0, 3, size=(200, nf)); X[:, :] += rng.choice([0, 1, 65], size=(1, nf))
        p0 = est.predict(X); t = learned.Trees(js)
        p1 = np.array([t.predict(list(x)) for x in X])
        worst = max(worst, float(np.max(np.abs(p0 - p1))))
    print(f"largest difference sklearn vs pure Python: {worst:.2e} F")
    if worst > 1e-3:
        raise SystemExit("the pure-Python model does not match: not pushing")
    if "--push" in sys.argv:
        # to the Green, to a temp name then moved into place; the integration notices the new file within 5 minutes
        import subprocess
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import ha_sync
        dest = "/config/room_climate_learned.json"
        raw = open(dst, "rb").read()
        if len(raw) > 12_000_000:
            raise SystemExit("model file is over 12 MB: refusing")
        subprocess.run(ha_sync.SSH + [f"cat > {dest}.tmp && mv {dest}.tmp {dest}"], input=raw, check=True, timeout=180)
        print(f"pushed {len(raw) / 1024:.0f} KiB to the Green; it loads it within 5 minutes")


if __name__ == "__main__":
    main()
