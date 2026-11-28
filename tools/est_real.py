"""The estimator against the real house: replay windows from the mirrored minute logs. For each window: start from the logged
temperatures, use the logged outdoor temperature, sun, targets and weights and the fitted model, predict each room's RMS error
with the chosen design, and compare with what the house really did.

    python3 tools/est_real.py [--hours 6] [--step 3] [--from 2026-11-12] [--design band]
"""
import argparse, glob, gzip, json, math, os, sys
from datetime import datetime, timedelta
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import est_lab as L
import core, model as hm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=6)
    ap.add_argument("--step", type=float, default=3)
    ap.add_argument("--from", dest="since", default="2026-11-12")
    ap.add_argument("--design", default="band")
    ap.add_argument("--offsets", action="store_true", help="add the planner's learned per-room drift offsets (F/h) to the model")
    ap.add_argument("--skip", default="living_room", help="rooms to leave out of the summary (e.g. a contaminated sensor)")
    a = ap.parse_args()
    base = os.path.expanduser("~/.local/share/room-climate-watch/ha")
    m = hm.HouseModel.from_dict(json.load(open(base + "/room_climate_model.json")))
    cfg = json.load(open(base + "/.storage/room_climate")); cfg = cfg.get("data", cfg)
    unit_of = {r["id"]: r.get("unit") for r in cfg["rooms"]}
    settings = core.settings_from(cfg.get("settings")) if hasattr(core, "settings_from") else core.Settings()
    rows = []
    for f in sorted(glob.glob(base + "/room_climate_data/*")):
        if os.path.basename(f)[:10] < a.since:
            continue
        for l in (gzip.open(f, "rt") if f.endswith(".gz") else open(f)):
            try:
                rows.append(json.loads(l))
            except ValueError:
                pass
    rows.sort(key=lambda r: r["t"])
    times = [datetime.fromisoformat(r["t"]) for r in rows]
    design = L.DESIGNS[a.design]
    OFFS = None
    if a.offsets:
        tr = json.load(open(os.path.join(os.environ.get('CLAUDE_JOB_DIR', ''), 'tmp', 'tracking.json')))
        OFFS = (tr.get('data', tr).get('observer') or {}).get('offsets')
        print('offsets F/h:', {k: round(v, 2) for k, v in OFFS.items()})
    out = []
    t = times[0].replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    end = times[-1] - timedelta(hours=a.hours)
    import bisect
    def row_at(tt):
        i = bisect.bisect_left(times, tt)
        return rows[min(i, len(rows) - 1)]
    while t <= end:
        i0, i1 = bisect.bisect_left(times, t), bisect.bisect_left(times, t + timedelta(hours=a.hours))
        seg = rows[i0:i1]
        if len(seg) < a.hours * 60 * 0.9:
            t += timedelta(hours=a.step); continue
        first = seg[0]
        T0 = {rid: v["temp"] for rid, v in first["rooms"].items() if v.get("temp") is not None and rid in m.rooms}
        controlled = [r for r in T0 if unit_of.get(r)]
        if len(controlled) < 5 or any(v.get("prio") is None for v in first["rooms"].values() if v.get("temp") is not None and v.get("target") is not None and False):
            t += timedelta(hours=a.step); continue
        def outdoor(tt): return row_at(tt).get("outdoor")
        def sun(tt):
            s = row_at(tt).get("sun") or {}
            return hm.sun_from_irradiance(s["elev"], s.get("az"), s.get("ghi"), s.get("dni"), s.get("dhi")) if s.get("elev") is not None and "ghi" in s else {}
        # targets and weights as logged
        class R:  # minimal stand-ins for core.room_priority / target_temp
            pass
        tg = {}; wt = {}
        for rr in seg:
            tt = datetime.fromisoformat(rr["t"])
            for rid in controlled:
                v = rr["rooms"].get(rid, {})
                tg[(rid, tt)] = v.get("target"); wt[(rid, tt)] = v.get("prio") or 1
        keys = sorted({k[1] for k in tg})
        best = None
        for mode in ("heat", "cool"):
            lab = L.Lab(m, list(T0), list(m.units), T0, t, a.hours, outdoor, sun, mode, design["block"], use_mass=design.get("mass", True), offsets=OFFS)
            ci = [lab.rooms.index(r) for r in controlled if r in lab.rooms]
            S = len(lab.times)
            W = np.zeros((S, len(ci))); TG = np.zeros((S, len(ci))); BL = np.zeros((S, len(ci))); AB = np.zeros((S, len(ci)))
            for si, tt in enumerate(lab.times):
                nearest = min(keys, key=lambda k: abs((k - tt).total_seconds()))
                for c, i in enumerate(ci):
                    rid = lab.rooms[i]
                    w = wt[(rid, nearest)]
                    W[si, c] = core.error_weight(w, settings.allowable_ref_f)
                    TG[si, c] = tg[(rid, nearest)]
                    bl, ab = core.room_band(w, settings)
                    BL[si, c], AB[si, c] = (bl * design.get("band_scale", 1.0), ab * design.get("band_scale", 1.0)) if design["dead_band"] else (0.0, 0.0)
            aa, T = L.solve(lab, ci, W, TG, BL, AB, settings.warm_weight, design["smooth"], design["effort"], 8)
            E = T[:, ci] - TG
            J = float((W * E * E).sum())
            if best is None or J < best[0]:
                best = (J, lab, ci, W, E, mode)
        J, lab, ci, W, E, mode = best
        rec = {"t": t.isoformat(), "mode": mode, "pred": {}, "real": {}}
        for c, i in enumerate(ci):
            rid = lab.rooms[i]
            rec["pred"][rid] = float(np.sqrt((E[:, c] ** 2).mean()))
            es = [rr["rooms"][rid]["temp"] - rr["rooms"][rid]["target"] for rr in seg if rr["rooms"].get(rid, {}).get("temp") is not None]
            rec["real"][rid] = float(np.sqrt(np.mean(np.square(es)))) if es else None
        rec["pred_house"] = float(np.sqrt((W * E * E).sum() / W.sum()))
        num = den = 0.0
        for rr in seg:
            for rid in controlled:
                v = rr["rooms"].get(rid, {})
                if v.get("temp") is not None and v.get("target") is not None:
                    w = v.get("prio") or 1
                    num += w * (v["temp"] - v["target"]) ** 2; den += w
        rec["real_house"] = math.sqrt(num / den)
        out.append(rec)
        t += timedelta(hours=a.step)
    print(f"{len(out)} windows of {a.hours:g} h since {a.since}, design {a.design}")
    skip = set(a.skip.split(","))
    print(f"{'room':16s} {'real mean':>9s} {'pred mean':>9s} {'bias':>6s} {'RMSE':>6s} {'corr':>5s}")
    for rid in sorted({k for r in out for k in r["pred"]}):
        pr = np.array([r["pred"][rid] for r in out if rid in r["pred"] and r["real"].get(rid) is not None])
        rl = np.array([r["real"][rid] for r in out if rid in r["pred"] and r["real"].get(rid) is not None])
        print(f"{rid:16s} {rl.mean():9.2f} {pr.mean():9.2f} {(pr-rl).mean():+6.2f} {np.sqrt(((pr-rl)**2).mean()):6.2f} {np.corrcoef(pr,rl)[0,1]:5.2f}{'   (left out of the summary)' if rid in skip else ''}")
    hp = np.array([r["pred_house"] for r in out]); hr = np.array([r["real_house"] for r in out])
    print(f"house error: real mean {hr.mean():.2f}, predicted {hp.mean():.2f}, RMSE {np.sqrt(((hp-hr)**2).mean()):.2f}, corr {np.corrcoef(hp,hr)[0,1]:.2f}")
    json.dump(out, open(os.path.join(L.HERE, "..", "reviews", "estimator", "real_windows.json"), "w"))


if __name__ == "__main__":
    main()
