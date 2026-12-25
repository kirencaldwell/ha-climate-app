"""Run the planner's observer (observer.py) over the real minute log with the live fitted model, and print what it learns.

    ~/.local/share/room-climate-watch/venv/bin/python tools/observer_replay.py [--hours 48]

Reads the log over SSH (as comfort_watch.py does) and the fitted model over the websocket (as comfort_fix.py does), so
it needs that venv. Nothing is written or sent to the house.
"""
import argparse, os, sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import comfort_fix as cf  # noqa: E402  (re-execs under the watcher's venv if websockets is missing)
import comfort_watch as w  # noqa: E402
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))  # appended: its select.py must not shadow stdlib select
import model as hm  # noqa: E402
import observer  # noqa: E402


def local_rows(logdir: str, hours: float) -> list:
    import glob, gzip, json
    from datetime import timedelta
    newest = []
    for f in sorted(glob.glob(os.path.join(logdir, "20*.jsonl*"))):
        newest.append(f)
    rows = []
    for f in newest[-(int(hours // 24) + 2):]:
        op = gzip.open if f.endswith(".gz") else open
        with op(f, "rt") as fh:
            rows += [json.loads(x) for x in fh if x.startswith("{")]
    rows.sort(key=lambda r: r["t"])
    cut = (datetime.fromisoformat(rows[-1]["t"]) - timedelta(hours=hours)).isoformat()
    return [r for r in rows if r["t"] >= cut]


def pick(c: dict, rooms):
    if not rooms:
        return c
    keep = set(rooms.split(","))
    return {k: {r: v for r, v in by.items() if r in keep} for k, by in c.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=48)
    ap.add_argument("--every", type=int, default=180, help="print corrections every N minutes")
    ap.add_argument("--score", action="store_true", help="score corrected vs raw predictions at 30/60/120 min (causal)")
    ap.add_argument("--zone-only", action="store_true", help="a room's gains are learned for its own unit only")
    ap.add_argument("--scale-std", type=float, default=0.5)
    ap.add_argument("--offset-std", type=float, default=0.4)
    ap.add_argument("--d-max", type=float, default=1.5)
    ap.add_argument("--forget-h", type=float, default=12.0)
    ap.add_argument("--noise", type=float, default=0.8)
    ap.add_argument("--no-offsets", action="store_true")
    ap.add_argument("--no-effect", action="store_true")
    ap.add_argument("--no-leak", action="store_true")
    ap.add_argument("--quiet", action="store_true", help="only the summary line")
    ap.add_argument("--logdir", help="read the minute logs from this local folder (all days in range) instead of over SSH")
    ap.add_argument("--corr-rooms", help="comma list: apply corrections to these rooms only when scoring")
    ap.add_argument("--model", help="a model JSON file instead of the live fitted model")
    ap.add_argument("--set", action="append", default=[], help="unit.attr=val override on the model, e.g. minisplit_2.k1=0.1")
    ap.add_argument("--split", action="store_true", help="drift from quiet windows only, gains from run windows only")
    ap.add_argument("--quiet-after", type=float, default=40.0)
    a = ap.parse_args()
    import json
    md = json.load(open(a.model)) if a.model else cf.call({"type": "room_climate/model"})[0]["model"]
    for kv in a.set:
        k, v = kv.split("=")
        uid, attr = k.split(".", 1)
        md["units"][uid][attr] = float(v)
    m = hm.HouseModel.from_dict(md)
    rows = local_rows(a.logdir, a.hours) if a.logdir else w.rows_since(a.hours)
    obs = observer.Observer(scale_std=a.scale_std, offset_std=a.offset_std, d_max=a.d_max, forget_h=a.forget_h, noise=a.noise,
                            offsets_on=not a.no_offsets, effect_on=not a.no_effect, leak_on=not a.no_leak,
                            split=a.split, quiet_after_min=a.quiet_after)
    if a.zone_only:
        obs.zones = {r["id"]: r.get("unit") for r in cf.state()["rooms"] if r.get("unit")}
    outdoor = None
    scored = []  # open predictions: {"t0", "raw", "cor", "corr", ...}
    sit = {}  # Davis's Room: (situation, horizon) -> [(raw_err, corrected_err)]
    errs = {}  # (room, horizon) -> [(raw_err, corrected_err, nochange_err)]
    for k, r in enumerate(rows):
        outdoor = r.get("outdoor") if r.get("outdoor") is not None else outdoor
        sn = r.get("sun") or {}
        sun = hm.sun_from_irradiance(sn.get("elev"), sn.get("az"), sn.get("ghi"), sn.get("dni"), sn.get("dhi"))
        temps = {rid: v["temp"] for rid, v in (r.get("rooms") or {}).items() if v.get("temp") is not None}
        actual = {u: {"mode": x.get("state"), "setpoint": x.get("sp"), "running": x.get("action") in ("heating", "cooling"),
                      "fan": x.get("fan")} for u, x in (r.get("units") or {}).items() if x.get("state") not in (None, "unavailable")}
        now = datetime.fromisoformat(r["t"])
        if a.score and actual:
            modes = {u: (x["mode"] if x["mode"] in ("heat", "cool") else "off") for u, x in actual.items()}
            sps = {u: x["setpoint"] for u, x in actual.items()}
            ran = {u: x["running"] for u, x in actual.items()}
            fans = {u: x["fan"] for u, x in actual.items()}
            for p in scored:
                span = (now - p["t"]).total_seconds() / 3600
                if span <= 0:
                    continue
                n = max(1, int(span * 60 / 2 + 0.999))
                for _ in range(n):
                    p["raw"], _, _ = hm.step(m, p["raw"], outdoor, sun, modes, sps, ran, span / n, p["l1"], hold=True,
                                             fans=fans, masses=p["m1"])
                    p["cor"], _, _ = hm.step(m, p["cor"], outdoor, sun, modes, sps, ran, span / n, p["l2"], hold=True,
                                             fans=fans, masses=p["m2"], **p["corr"])
                p["t"] = now
                p["ran"].update(u for u, on in ran.items() if on)
                age = (now - p["t0"]).total_seconds() / 60
                for h in (30, 60, 120):
                    if h not in p["done"] and age >= h:
                        p["done"].add(h)
                        for rid, real in temps.items():
                            if rid in p["start"]:
                                errs.setdefault((rid, h), []).append((p["raw"][rid] - real, p["cor"][rid] - real,
                                                                      p["start"][rid] - real))
                                if rid == "bedroom_3":
                                    tag = "ran" if "minisplit_2" in p["ran"] else ("quiet" if p["q0"] else "after-run")
                                    sit.setdefault((tag, h), []).append((p["raw"][rid] - real, p["cor"][rid] - real))
            scored[:] = [p for p in scored if len(p["done"]) < 3]
            if k % 10 == 0 and temps:
                st = {rid: t for rid, t in temps.items() if rid in m.rooms}
                scored.append({"t0": now, "t": now, "start": dict(st), "raw": dict(st), "cor": dict(st), "done": set(), "ran": set(), "q0": "minisplit_2" in obs.last_run and now - obs.last_run["minisplit_2"] >= obs.quiet_after,
                               "l1": {}, "l2": {}, "m1": {}, "m2": {}, "corr": pick(obs.corrections(), a.corr_rooms)})
        obs.update(m, now, temps, actual, outdoor, sun, None, {})
        if not a.score and k % a.every == 0 and k:
            st = obs.to_state()
            es = {f"{rid}/{u}": s for rid, by in st["effect_scale"].items() for u, s in by.items()}
            print(r["t"][5:16], "offsets", {k_: v for k_, v in st["offsets"].items() if abs(v) >= 0.1},
                  "| leak", st["leak_scale"], "| effect", {k_: v for k_, v in es.items() if abs(v - 1) >= 0.1}, flush=True)
    if a.score:
        half = len(rows) // 2
        print(f"\nroom            horizon   rmse raw -> corrected   (nothing changes)    [predictions started in the 2nd half only count when --late]")
        tot = {}
        for (rid, h), v in sorted(errs.items()):
            n = len(v)
            r_ = (sum(x * x for x, _, _ in v) / n) ** 0.5
            c_ = (sum(y * y for _, y, _ in v) / n) ** 0.5
            b_ = (sum(z * z for _, _, z in v) / n) ** 0.5
            tot.setdefault(h, []).append((r_, c_, b_))
            if not a.quiet and (h == 120 or h == 60):
                print(f"  {rid:16s} {h:4d} min   {r_:5.2f} -> {c_:5.2f} {'better' if c_ < r_ else 'worse '}   ({b_:5.2f})  n={n}")
        if a.quiet:
            b3 = {h: [(rid, x, y) for (rid, hh), vv in errs.items() if rid == "bedroom_3" and hh == h for x, y in [((sum(q * q for q, _, _ in vv) / len(vv)) ** 0.5, (sum(q * q for _, q, _ in vv) / len(vv)) ** 0.5)]] for h in (60, 120)}
            kit = {h: ((sum(q * q for q, _, _ in errs[("kitchen", h)]) / len(errs[("kitchen", h)])) ** 0.5, (sum(q * q for _, q, _ in errs[("kitchen", h)]) / len(errs[("kitchen", h)])) ** 0.5) for h in (60, 120)}
            print(f"B3 120min {b3[120][0][1]:.2f}->{b3[120][0][2]:.2f} | kitchen 120min {kit[120][0]:.2f}->{kit[120][1]:.2f} | " + " | ".join(
                f"mean@{h} {sum(x for x, _, _ in v) / len(v):.3f}->{sum(y for _, y, _ in v) / len(v):.3f}" for h, v in sorted(tot.items())))
            return
        print("\nDavis's Room by situation (pred - real): rmse raw -> corrected, mean raw -> corrected")
        for (tag, h), v in sorted(sit.items()):
            n = len(v)
            print(f"  {tag:10s} {h:4d} min  rmse {(sum(x*x for x, _ in v)/n)**.5:5.2f} -> {(sum(y*y for _, y in v)/n)**.5:5.2f}"
                  f"   bias {sum(x for x, _ in v)/n:+5.2f} -> {sum(y for _, y in v)/n:+5.2f}  n={n}")
        for h, v in sorted(tot.items()):
            print(f"  mean over rooms @ {h:3d} min: raw {sum(x for x, _, _ in v) / len(v):.3f}  corrected {sum(y for _, y, _ in v) / len(v):.3f}  nothing-changes {sum(z for _, _, z in v) / len(v):.3f}")
    st = obs.to_state()
    print("\nfinal corrections after", len(rows), "minutes:")
    print(" offsets (F/h):", st["offsets"])
    print(" leak scale:", st["leak_scale"])
    for rid, by in sorted(st["effect_scale"].items()):
        print(f" effect scale {rid}:", by)


if __name__ == "__main__":
    main()
