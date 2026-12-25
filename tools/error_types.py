"""Nightly: what kind of error is each room's model making? (mini PC; nothing is written to the house)

    ~/room-climate-watch/venv/bin/python tools/error_types.py [--days 14] [--model model.json] [--logdir DIR] [--out DIR]

New data should improve a model unless (1) the model lacks a cause, (2) the data is bad or the house changed, or (3) the
data carries no new information. This scores each room on those, from 20-minute windows of the model's own prediction
(the units as they really ran, the readings at each window's start), so model development goes where the error is:

- noise_Fph: the spread of the error rate (F/h) left once the structured parts below are taken out.
- missing structure: held-out R^2 (time-blocked, 4 folds) of the error rate on inputs the model doesn't use (time of day,
  sun, wind, outdoor, door schedule / sensor, the unit's setpoint gap, the air handler, each neighbour's difference).
  Above ~0.1: a cause is missing; `top` names the inputs that carry it.
- changed: the error's mean over the last 3 days against the days before, in units of its day-to-day spread (|z| > 2:
  the house or a sensor changed; `bias_by_day` shows when).
- bad data: minutes with a stuck sensor (no change for 3 h while a unit serving it ran), jumps > 1.5 F in a minute,
  missing readings.
- uninformative: for a room with its own unit, how predictable the unit running is from how far the room is below
  target (|r| near 1: the controller only ever runs it when cold, so its strength and the room's loss can't be told
  apart) and the share of windows where the unit ran while the room was not cold or idled while it was (the windows
  that separate them).
Writes <out>/error_types_<date>.json and prints a summary; --out defaults to ~/room-climate-watch/error_types.
"""
import argparse, glob, gzip, json, math, os, sys
from datetime import datetime, timedelta

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))
import model as hm  # noqa: E402

WIN = 20  # minutes


def load_rows(logdir, days):
    files = sorted(glob.glob(os.path.join(logdir, "20*.jsonl*")))[-(days + 1):]
    rows = []
    for f in files:
        with (gzip.open if f.endswith(".gz") else open)(f, "rt") as fh:
            rows += [json.loads(x, strict=False) for x in fh if x.startswith("{") and x.rstrip().endswith("}")]
    rows.sort(key=lambda r: r["t"])
    cut = (datetime.fromisoformat(rows[-1]["t"]) - timedelta(days=days)).isoformat()
    return [r for r in rows if r["t"] >= cut]


def fetch_logs(logdir, days):
    """Mirror the last days of minute logs from the Green (ssh green) into logdir."""
    os.makedirs(logdir, exist_ok=True)
    import subprocess
    names = subprocess.run(["ssh", "green", "ls /config/room_climate_data/"], capture_output=True, text=True, timeout=60).stdout.split()
    names = sorted(n for n in names if n.startswith("20") and ".jsonl" in n)[-(days + 1):]
    for n in names:
        dst = os.path.join(logdir, n)
        if os.path.exists(dst) and n.endswith(".gz"):
            continue
        with open(dst + ".part", "wb") as fh:
            subprocess.run(["ssh", "green", f"cat /config/room_climate_data/{n}"], stdout=fh, timeout=300, check=True)
        os.replace(dst + ".part", dst)
        plain = dst[:-3] if dst.endswith(".gz") else None
        if plain and os.path.exists(plain):
            os.remove(plain)


def windows(m, rows):
    """Every WIN minutes: (start row index, {room: error rate F/h}, features)."""
    out = []
    outdoor = None
    for i0 in range(0, len(rows) - WIN, WIN):
        r0 = rows[i0]
        temps = {rid: v["temp"] for rid, v in (r0.get("rooms") or {}).items() if v.get("temp") is not None and rid in m.rooms}
        if len(temps) < 3:
            continue
        start = dict(temps)
        lag, mass, comp = {}, {}, {"h": 0.0, "since": {}}
        ok = True
        for j in range(i0, i0 + WIN):
            r = rows[j]
            outdoor = r.get("outdoor") if r.get("outdoor") is not None else outdoor
            if outdoor is None:
                ok = False
                break
            sn = r.get("sun") or {}
            sun = hm.sun_from_irradiance(sn.get("elev"), sn.get("az"), sn.get("ghi"), sn.get("dni"), sn.get("dhi"))
            us = {u: x for u, x in (r.get("units") or {}).items() if x.get("state") not in (None, "unavailable")}
            modes = {u: (x.get("state") if x.get("state") in ("heat", "cool") else "off") for u, x in us.items()}
            sps = {u: x.get("sp") for u, x in us.items()}
            ran = {u: x.get("action") in ("heating", "cooling") for u, x in us.items()}
            fans = {u: x.get("fan") for u, x in us.items()}
            temps, _, _ = hm.step(m, temps, outdoor, sun, modes, sps, ran, 1 / 60, lag, hold=True, fans=fans, masses=mass, comp=comp)
        if not ok:
            continue
        r1 = rows[i0 + WIN]
        dt = (datetime.fromisoformat(r1["t"]) - datetime.fromisoformat(r0["t"])).total_seconds() / 3600
        if not (0.25 <= dt <= 0.5):
            continue   # a gap in the log
        err = {}
        for rid in start:
            real = ((r1.get("rooms") or {}).get(rid) or {}).get("temp")
            if real is not None:
                err[rid] = (real - temps[rid]) / dt
        out.append((i0, err))
    return out


def features(rows, i0, rid, room_unit, nbrs):
    r = rows[i0]
    t = datetime.fromisoformat(r["t"])
    h = t.hour + t.minute / 60
    sn = r.get("sun") or {}
    wt = r.get("weather") or {}
    rooms = r.get("rooms") or {}
    me = (rooms.get(rid) or {}).get("temp")
    u = ((r.get("units") or {}).get(room_unit) or {}) if room_unit else {}
    ah = ((r.get("units") or {}).get("air_handler") or {})
    seg = rows[i0:i0 + WIN]
    f = {"hour_sin": math.sin(h / 24 * 2 * math.pi), "hour_cos": math.cos(h / 24 * 2 * math.pi),
         "night_door": 1.0 if (h >= 20 or h < 6) else 0.0,
         "ghi": (sn.get("ghi") or 0) / 500, "wind": (wt.get("wind") or 0) / 10, "outdoor": ((r.get("outdoor") or 50) - 50) / 10,
         "unit_gap": ((u.get("sp") or me or 0) - (me or 0)) if u.get("state") == "heat" else 0.0,
         "unit_ran": sum(1 for x in seg if ((x.get("units") or {}).get(room_unit) or {}).get("action") == "heating") / WIN if room_unit else 0.0,
         "ah_ran": sum(1 for x in seg if ((x.get("units") or {}).get("air_handler") or {}).get("action") == "heating") / WIN}
    op = r.get("op")
    if isinstance(op, dict):
        for k, v in op.items():
            if rid in k:
                f["door_sensor"] = float(v) if isinstance(v, (int, float)) else (1.0 if str(v) in ("open", "on", "wide") else 0.0)
    for nb in nbrs:
        tn = (rooms.get(nb) or {}).get("temp")
        f["d_" + nb] = ((tn - me) / 5) if (tn is not None and me is not None) else 0.0
    return f


def cv_r2(X, y, folds=4, lam=3.0):
    n = len(y)
    if n < 40:
        return float("nan"), None
    idx = np.array_split(np.arange(n), folds)
    pred = np.zeros(n)
    for f in idx:
        tr = np.setdiff1d(np.arange(n), f)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Z = (X[tr] - mu) / sd
        A = Z.T @ Z + lam * np.eye(X.shape[1])
        w = np.linalg.solve(A, Z.T @ (y[tr] - y[tr].mean()))
        pred[f] = ((X[f] - mu) / sd) @ w + y[tr].mean()
    r2 = 1 - np.mean((y - pred) ** 2) / np.var(y)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(X.shape[1]), Z.T @ (y - y.mean()))
    return r2, w


def bad_data(rows, rid, room_unit):
    vals = [((r.get("rooms") or {}).get(rid) or {}).get("temp") for r in rows]
    missing = sum(1 for v in vals if v is None)
    jumps = sum(1 for a, b in zip(vals, vals[1:]) if a is not None and b is not None and abs(b - a) > 1.5)
    stuck, run_, ran_in = 0, 0, False
    for k in range(1, len(vals)):
        if vals[k] is not None and vals[k] == vals[k - 1]:
            run_ += 1
            ran_in |= bool(room_unit) and ((rows[k].get("units") or {}).get(room_unit) or {}).get("action") == "heating"
        else:
            if run_ >= 180 and ran_in:
                stuck += run_
            run_, ran_in = 0, False
    return {"missing_min": missing, "jumps": jumps, "stuck_min": stuck}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--model", help="model JSON (default: the live fitted model over the websocket)")
    ap.add_argument("--logdir", default=os.path.expanduser("~/room-climate-watch/logs"))
    ap.add_argument("--fetch", action="store_true", help="first mirror the last days of logs from the Green into --logdir")
    ap.add_argument("--config", help="room config JSON (rooms' units and neighbours); default: over the websocket")
    ap.add_argument("--out", default=os.path.expanduser("~/room-climate-watch/error_types"))
    a = ap.parse_args()
    if a.fetch:
        fetch_logs(a.logdir, a.days)
    if a.model:
        md = json.load(open(a.model))
    else:
        sys.path.insert(0, HERE)
        import comfort_fix as cf
        md = cf.call({"type": "room_climate/model"})[0]["model"]
    m = hm.HouseModel.from_dict(md)
    if a.config:
        cfg = json.load(open(a.config)); cfg = cfg.get("data", cfg)
        units = {r["id"]: r.get("unit") for r in cfg["rooms"]}
    else:
        sys.path.insert(0, HERE)
        import comfort_fix as cf
        units = {r["id"]: r.get("unit") for r in cf.state()["rooms"]}
    rows = load_rows(a.logdir, a.days)
    W = windows(m, rows)
    day0 = datetime.fromisoformat(rows[-1]["t"]).date()
    report = {"made": datetime.now().astimezone().isoformat(timespec="minutes"), "days": a.days, "windows": len(W),
              "data_from": rows[0]["t"], "data_to": rows[-1]["t"], "rooms": {}}
    for rid, rm in m.rooms.items():
        idx = [(i0, e[rid]) for i0, e in W if rid in e]
        if len(idx) < 60:
            continue
        nbrs = [j for j, c in rm.coupling.items() if c > 0] or [j for j in m.rooms if j != rid][:3]
        unit = units.get(rid)
        F = [features(rows, i0, rid, unit, nbrs) for i0, _ in idx]
        keys = sorted(set().union(*F))
        X = np.array([[f.get(k, 0.0) for k in keys] for f in F])
        y = np.array([e for _, e in idx])
        y = np.clip(y, -15, 15)
        r2, w = cv_r2(X, y)
        resid = y.copy()
        if w is not None and r2 == r2 and r2 > 0:
            mu, sd = X.mean(0), X.std(0) + 1e-9
            resid = y - (((X - mu) / sd) @ w + y.mean())
        top = []
        if w is not None:
            top = [keys[k] for k in np.argsort(-np.abs(w))[:3]]
        # changed: daily means
        by_day = {}
        for (i0, e) in idx:
            d = rows[i0]["t"][:10]
            by_day.setdefault(d, []).append(e)
        days = sorted(by_day)
        dm = [float(np.mean(by_day[d])) for d in days]
        z = float("nan")
        if len(dm) >= 7:
            recent, before = dm[-3:], dm[:-3]
            spread = np.std(before) if len(before) > 1 else float("nan")
            z = (np.mean(recent) - np.mean(before)) / (spread / math.sqrt(3) + 1e-9) if spread == spread else float("nan")
        # uninformative
        info = None
        if unit:
            ran = X[:, keys.index("unit_ran")] if "unit_ran" in keys else None
            cold = []
            for i0, _ in idx:
                v = (rows[i0].get("rooms") or {}).get(rid) or {}
                cold.append((v.get("target") or v.get("temp") or 0) - (v.get("temp") or 0))
            cold = np.array(cold)
            if ran is not None and ran.std() > 0 and cold.std() > 0:
                r = float(np.corrcoef(ran, cold)[0, 1])
                sep = float(np.mean(((ran > 0.2) & (cold < 0)) | ((ran < 0.05) & (cold > 1.0))))
                info = {"run_vs_cold_r": round(r, 2), "separating_share": round(sep, 3)}
        bad = bad_data(rows, rid, unit)
        flags = []
        if r2 == r2 and r2 > 0.1:
            flags.append("missing structure: " + ", ".join(top))
        if z == z and abs(z) > 2:
            flags.append(f"changed (z {z:+.1f})")
        if bad["stuck_min"] > 60 or bad["jumps"] > 5 or bad["missing_min"] > 0.05 * len(rows):
            flags.append("bad data")
        if info and (abs(info["run_vs_cold_r"]) > 0.6 or info["separating_share"] < 0.05):
            flags.append("uninformative")
        report["rooms"][rid] = {
            "rmse_Fph": round(float(np.sqrt(np.mean(y ** 2))), 2), "bias_Fph": round(float(y.mean()), 2),
            "noise_Fph": round(float(resid.std()), 2),
            "missing_structure_r2": None if r2 != r2 else round(float(r2), 3), "top_inputs": top,
            "changed_z": None if z != z else round(float(z), 1), "bias_by_day": {d: round(v, 2) for d, v in zip(days, dm)},
            "bad_data": bad, "informative": info, "flags": flags or ["noise only"]}
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"error_types_{day0}.json")
    json.dump(report, open(path, "w"), indent=1)
    print(f"{len(W)} windows of {WIN} min, {report['data_from'][:16]} .. {report['data_to'][:16]} -> {path}")
    print(f"{'room':16s} {'rmse':>5s} {'bias':>5s} {'noise':>5s} {'R2 miss':>7s} {'chg z':>6s}  flags")
    for rid, v in report["rooms"].items():
        r2s = "-" if v["missing_structure_r2"] is None else f"{v['missing_structure_r2']:.2f}"
        zs = "-" if v["changed_z"] is None else f"{v['changed_z']:+.1f}"
        print(f"{rid:16s} {v['rmse_Fph']:5.2f} {v['bias_Fph']:+5.2f} {v['noise_Fph']:5.2f} {r2s:>7s} {zs:>6s}  {'; '.join(v['flags'])}")


if __name__ == "__main__":
    main()
