"""Numbers from the real house for the controller report: reads the minute log over SSH and the fitted model over the
websocket (so run it with the watcher's venv), writes reviews/suite/real_data.json.

    ~/.local/share/room-climate-watch/venv/bin/python tools/real_data_figs.py [--hours 40]

  observer   causal scoring of the planner's observer on the real log: predictions 30/60/120 min ahead, raw model vs
             model with the corrections learned from earlier data only, vs "nothing changes"
  leak       Bedroom 3's warming rate while its own unit idles in heat and the compressor runs, by minutes since the
             compressor started
  units      each unit's fitted output rule (k0, k1, ymin, fan scales)
"""
import argparse, gzip, json, os, sys
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import comfort_fix as cf  # noqa: E402  (re-execs under the watcher's venv if websockets is missing)
import comfort_watch as w  # noqa: E402
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))  # appended: select.py must not shadow stdlib
import model as hm  # noqa: E402
import observer  # noqa: E402

CONFIGS = {"shipped": {}, "with leak scale": {"leak_on": True}, "drift only": {"effect_on": False, "leak_on": False},
           "gains only": {"offsets_on": False, "leak_on": False}}


def score(m, rows, kw):
    obs = observer.Observer(**kw)
    outdoor, scored, errs = None, [], {}
    for k, r in enumerate(rows):
        outdoor = r.get("outdoor") if r.get("outdoor") is not None else outdoor
        sn = r.get("sun") or {}
        sun = hm.sun_from_irradiance(sn.get("elev"), sn.get("az"), sn.get("ghi"), sn.get("dni"), sn.get("dhi"))
        temps = {rid: v["temp"] for rid, v in (r.get("rooms") or {}).items() if v.get("temp") is not None}
        actual = {u: {"mode": x.get("state"), "setpoint": x.get("sp"), "running": x.get("action") in ("heating", "cooling"),
                      "fan": x.get("fan")} for u, x in (r.get("units") or {}).items() if x.get("state") not in (None, "unavailable")}
        now = datetime.fromisoformat(r["t"])
        if actual:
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
                    p["raw"], _, _ = hm.step(m, p["raw"], outdoor, sun, modes, sps, ran, span / n, p["l1"], hold=True, fans=fans, masses=p["m1"])
                    p["cor"], _, _ = hm.step(m, p["cor"], outdoor, sun, modes, sps, ran, span / n, p["l2"], hold=True, fans=fans,
                                             masses=p["m2"], **p["corr"])
                p["t"] = now
                age = (now - p["t0"]).total_seconds() / 60
                for h in (30, 60, 120):
                    if h not in p["done"] and age >= h:
                        p["done"].add(h)
                        for rid, real in temps.items():
                            if rid in p["start"]:
                                errs.setdefault((rid, h), []).append((p["raw"][rid] - real, p["cor"][rid] - real, p["start"][rid] - real))
            scored[:] = [p for p in scored if len(p["done"]) < 3]
            if k % 10 == 0 and temps:
                st = {rid: t for rid, t in temps.items() if rid in m.rooms}
                scored.append({"t0": now, "t": now, "start": dict(st), "raw": dict(st), "cor": dict(st), "done": set(),
                               "l1": {}, "l2": {}, "m1": {}, "m2": {}, "corr": obs.corrections()})
        obs.update(m, now, temps, actual, outdoor, sun, None, {})
    out = {}
    for (rid, h), v in errs.items():
        n = len(v)
        out.setdefault(rid, {})[str(h)] = {
            "raw": (sum(x * x for x, _, _ in v) / n) ** 0.5, "corrected": (sum(y * y for _, y, _ in v) / n) ** 0.5,
            "nochange": (sum(z * z for _, _, z in v) / n) ** 0.5, "n": n}
    return out


def leak_bins(hours_back=5):
    now = datetime.now().astimezone()
    rows = []
    for k in range(hours_back):
        day = (now - timedelta(days=k)).strftime("%Y-%m-%d")
        raw = w.ssh(f"cat {w.LOGDIR}/{day}.jsonl 2>/dev/null || cat {w.LOGDIR}/{day}.jsonl.gz 2>/dev/null")
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        rows += [json.loads(x) for x in raw.decode().splitlines() if x.startswith("{")]
    rows.sort(key=lambda r: r["t"])
    pw = lambda r: max([x for k, x in (r.get("extra") or {}).items() if k.endswith("input_power") and isinstance(x, (int, float))] or [0])
    b3 = lambda r: (r["rooms"].get("bedroom_3") or {}).get("temp")
    ton, bins = 0, {}
    for i in range(len(rows) - 5):
        r = rows[i]
        if r.get("exp"):
            ton = 0
            continue
        on = pw(r) > 400
        ton = ton + 1 if on else 0
        if not on or r.get("house") != "heat" or (r["units"]["minisplit_2"].get("action") or "") != "idle":
            continue
        a, b = b3(r), b3(rows[i + 5])
        if a is None or b is None:
            continue
        bins.setdefault(min(ton // 10, 6) * 10, []).append(((b - a) * 12, pw(r)))
    return [{"t_on_min": k, "n": len(v), "rate_f_per_h": sum(x for x, _ in v) / len(v), "power_w": sum(p for _, p in v) / len(v)}
            for k, v in sorted(bins.items())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=40)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "reviews", "suite", "real_data.json"))
    a = ap.parse_args()
    d = cf.call({"type": "room_climate/model"})[0]
    m = hm.HouseModel.from_dict(d["model"])
    rows = w.rows_since(a.hours)
    res = {"hours": a.hours, "rows": len(rows), "fit": d["fits"][-1]["fitted"],
           "observer": {name: score(m, rows, kw) for name, kw in CONFIGS.items()},
           "leak": leak_bins(),
           "leak_model_f_per_h_full_drive": {rid: r["leak"] for rid, r in d["model"]["rooms"].items() if r.get("leak") and any(abs(v) > 0.5 for v in r["leak"].values())},
           "units": {u: {"k0": v["k0"], "k1": v["k1"], "ymin": v["ymin"], "fan_scale": v["fan_scale"]} for u, v in d["model"]["units"].items()}}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
