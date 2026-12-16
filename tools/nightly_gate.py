"""The nightly promotion gate: may a freshly trained learned house model replace the one the Green plans with?

    python tools/nightly_gate.py --candidate cand.json --champion live.json --data <room_climate_data> \
        --model room_climate_model.json --config room_climate_config.json --since 2026-12-15T04:15 [--out gate.json]

Three checks, all on data the candidate never trained on (it is trained with --cut-at = the champion's training end, so
both are scored on the same unseen hours):

1. Scoreboard: 2 h rollouts every 30 min with the commands really sent; per room x horizon (30/60/120 min) x day/night:
   RMSE, bias, and MASE (RMSE over "nothing changes"). Champion, candidate, nothing-changes, and the thermal model.
2. What-if signs: from logged states, each unit forced through RUN (heat, setpoint well above its reading), IDLE (heat,
   setpoint well below: it can't run, but the shared compressor's leak can reach it) and OFF, everything else as logged.
   Running must warm the unit's own rooms; idling must not cool them relative to off; the warming must not shrink
   between 1 h and 2 h. A model the planner asks "what if" must get these right whatever its RMSE.
3. Closed-loop replay (tools/replay.py): the real planner over the last night with each model, the house played by the
   thermal model and the Green's cycling guard in between: comfort, compressor starts, short runs, unserved
   priority-10 rooms.

Promotion rule (all must hold): at 2 h, no room worse than the champion by more than ROOM_TOL and the house average no
worse; every room's |bias| within BIAS_MAX or no worse than the champion's; MASE < 1 at 2 h in every room; no what-if
sign violations beyond SIGN_MAX; replay: no more compressor starts or short runs than the champion, comfort no worse by
more than COMFORT_TOL, unserved priority-10 time no worse by more than UNSERVED_TOL. A room is judged only with
MIN_N forecasts. Nothing here sends anything anywhere: it writes a verdict that ml_train_local acts on.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timedelta

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))
import learned_house as lh  # noqa: E402
import replay  # noqa: E402
import core, learned, model as hm  # noqa: E402

ROOM_TOL = 0.05        # F: a room may be this much worse at 2 h (noise between two fits of the same recipe)
BIAS_MAX = 0.3         # F at 2 h
SIGN_MAX = 0.0         # share of what-if checks that may fail
SIGN_TOL = 0.05        # F: "warmer" means by at least this; "not cooler" allows this much
COMFORT_TOL = 0.05     # F weighted RMS
UNSERVED_TOL = 0.25    # h
MIN_N = 12             # forecasts before a room is judged
HEAT, OFF = 0, 4


def _rmse(v):
    v = [x for x in v if x == x]
    return math.sqrt(sum(x * x for x in v) / len(v)) if v else None


def scoreboard(L, models: dict, lo: int, hi: int, physics=None, every=30) -> dict:
    """models: name -> learned.LearnedHouse. -> {name: {room: {"30"/"60"/"120": {"rmse", "bias", "n", "day", "night"}}}}
    plus "nothing" (and "physics" with a thermal model)."""
    nr = len(L.rooms)
    err, fails, last_err = {}, {}, {}
    aligned = {name: lh.align(L, lm.rooms, lm.units) for name, lm in models.items()}
    hmod = None
    if physics is not None:
        hmod = physics
    for i in range(max(lo, 400), min(hi, L.n - lh.HORIZON - 3), every):
        if np.isnan(L.out[i:i + lh.HORIZON]).any() or (L.mode[i:i + lh.HORIZON + 3] < 0).any() or np.isnan(L.T[i, :nr]).all():
            continue
        night = not (7 <= (L.t0 + timedelta(minutes=i)).hour < 21)
        nudged = bool(np.abs(L.X[i:i + lh.HORIZON]).max() > 0) if hasattr(L, "X") else False
        preds = {}
        for name, lm in models.items():
            A = aligned[name]
            try:
                args, kw = lh.green_inputs(A, i)
                p = lm.rollout(*args, **kw)
            except Exception as e:  # noqa: BLE001 - a model that can't predict here scores nothing here
                fails[name] = fails.get(name, 0) + 1
                last_err[name] = f"{type(e).__name__}: {e}"
                continue
            idx = {r: k for k, r in enumerate(A.rooms)}   # back to the log's room order
            preds[name] = [[p[s_][idx[r]] if r in idx else float("nan") for r in L.rooms] for s_ in range(lh.NB)]
        preds["nothing"] = [list(L.T[i])] * lh.NB
        if hmod is not None:
            try:
                ph = lh.physics_rollout(L, i, hm, hmod, lh.NB)
                preds["physics"] = [[float(v) for v in ph[s_]] for s_ in range(lh.NB)]
            except Exception:  # noqa: BLE001
                pass
        for name, p in preds.items():
            for h in (30, 60, 120):
                s_ = h // 15 - 1
                for k, r in enumerate(L.rooms):
                    y = L.T[i + h, k]
                    v = p[s_][k] if k < len(p[s_]) else float("nan")
                    if y == y and v == v:
                        err.setdefault(name, {}).setdefault(r, {}).setdefault(h, []).append((v - y, night, nudged))
    out = {}
    for name, by in err.items():
        out[name] = {}
        for r, hs in by.items():
            out[name][r] = {}
            for h, e in hs.items():
                v = [x for x, _, _ in e]
                nv = [x for x, _, q in e if q]
                out[name][r][str(h)] = {"rmse": _rmse(v), "bias": sum(v) / len(v), "n": len(v),
                                        "day": _rmse([x for x, n, _ in e if not n]), "night": _rmse([x for x, n, _ in e if n]),
                                        "nudged": _rmse(nv), "n_nudged": len(nv)}
    for name, n in fails.items():
        out.setdefault("_failures", {})[name] = {"n": n, "last": last_err[name]}
    return out


def own_rooms(cfg, L):
    by = {}
    for d in cfg["rooms"]:
        if d.get("unit") and d["id"] in L.rooms:
            by.setdefault(d["unit"], []).append(L.rooms.index(d["id"]))
    return by


def sign_checks(L, lm, cfg, lo: int, hi: int, every=120) -> dict:
    """What-if signs on logged states between minutes lo and hi. -> {"checks", "violations", "rate", "examples", "cross"}."""
    L = lh.align(L, lm.rooms, lm.units)
    own = own_rooms(cfg, L)
    nu = len(L.units)
    checks, bad, examples, cross = 0, 0, [], {}
    for i in range(max(lo, 400), min(hi, L.n - lh.HORIZON - 3), every):
        if np.isnan(L.out[i:i + lh.HORIZON]).any() or np.isnan(L.T[i, len(L.rooms):]).any():
            continue
        for j, u in enumerate(L.units):
            ks = [k for k in own.get(u, []) if L.T[i, k] == L.T[i, k]]
            if not ks:
                continue
            rd = L.T[i, len(L.rooms) + j]
            rd = float(np.nanmean(L.T[i, ks])) if rd != rd else float(rd)

            def plan_with(cmd):
                return [[cmd if q == j else (int(L.mode[i + s_ * lh.STEP + 2, q]), float(L.sp[i + s_ * lh.STEP + 2, q])
                                             if L.sp[i + s_ * lh.STEP + 2, q] == L.sp[i + s_ * lh.STEP + 2, q] else None, 1.0)
                         for q in range(nu)] for s_ in range(lh.NB)]
            res = {}
            for name, cmd in (("run", (HEAT, rd + 6.0, 1.0)), ("idle", (HEAT, max(55.0, rd - 8.0), 1.0)), ("off", (OFF, None, 1.0))):
                args, kw = lh.green_inputs(L, i, plan=plan_with(cmd))
                try:
                    res[name] = lm.rollout(*args, **kw)
                except Exception as e:  # noqa: BLE001
                    res = None
                    examples.append(f"{u} at {(L.t0 + timedelta(minutes=i)):%m-%d %H:%M}: rollout failed: {e}")
                    break
            if res is None:
                continue
            own_mean = lambda p, s_: sum(p[s_][k] for k in ks) / len(ks)
            run1, run2 = own_mean(res["run"], 3) - own_mean(res["off"], 3), own_mean(res["run"], 7) - own_mean(res["off"], 7)
            idle2 = own_mean(res["idle"], 7) - own_mean(res["off"], 7)
            if any(v != v for v in (run1, run2, idle2)):   # a room without a reading: nothing to check here
                continue
            when = f"{(L.t0 + timedelta(minutes=i)):%m-%d %H:%M}"
            for ok, what in ((run2 >= SIGN_TOL, f"{u} RUN vs OFF at 2 h: own rooms {run2:+.2f} F"),
                             (idle2 >= -SIGN_TOL, f"{u} IDLE vs OFF at 2 h: own rooms {idle2:+.2f} F"),
                             (run2 >= run1 - SIGN_TOL, f"{u} RUN effect shrinks 1 h -> 2 h: {run1:+.2f} -> {run2:+.2f} F")):
                checks += 1
                if not ok:
                    bad += 1
                    if len(examples) < 12:
                        examples.append(f"{when} {what}")
            # how much running this unit warms each other room vs its own (reported, not gated: the leak is real)
            other = [(r, res["run"][7][k] - res["off"][7][k]) for k, r in enumerate(L.rooms)
                     if k not in ks and res["run"][7][k] == res["run"][7][k] and res["off"][7][k] == res["off"][7][k]]
            if other:
                r_max, v_max = max(other, key=lambda x: x[1])
                c = cross.setdefault(u, {"own": [], "most": {}})
                c["own"].append(run2); c["most"].setdefault(r_max, []).append(v_max)
    for u, c in cross.items():
        c["own"] = round(sum(c["own"]) / len(c["own"]), 2)
        c["most"] = {r: round(sum(v) / len(v), 2) for r, v in c["most"].items()}
    return {"checks": checks, "violations": bad, "rate": (bad / checks) if checks else None, "examples": examples, "cross": cross}


def decide(board, signs, rep, champion="champion", candidate="candidate") -> tuple:
    """The promotion rule. -> (pass, [reasons it failed], [notes])."""
    fails, notes = [], []
    cand, champ = board.get(candidate, {}), board.get(champion, {})
    f_ = (board.get("_failures") or {}).get(candidate)
    if f_:
        fails.append(f"the candidate failed {f_['n']} forecasts ({f_['last']})")
    if not cand:
        fails.append("the candidate has no scores")
    nothing = board.get("nothing", {})
    c_sq = h_sq = n_all = 0.0
    for r, by in cand.items():
        c = by.get("120")
        if not c or c["n"] < MIN_N:
            continue
        h = (champ.get(r) or {}).get("120")
        z = (nothing.get(r) or {}).get("120")
        if h and h["n"] >= MIN_N:
            c_sq += c["rmse"] ** 2 * c["n"]; h_sq += h["rmse"] ** 2 * h["n"]; n_all += c["n"]
            if c["rmse"] > h["rmse"] + ROOM_TOL:
                fails.append(f"{r}: 2 h RMSE {c['rmse']:.2f} vs champion {h['rmse']:.2f}")
            if abs(c["bias"]) > BIAS_MAX and abs(c["bias"]) > abs(h["bias"]) + ROOM_TOL:
                fails.append(f"{r}: 2 h bias {c['bias']:+.2f} (champion {h['bias']:+.2f})")
        elif abs(c["bias"]) > BIAS_MAX:
            fails.append(f"{r}: 2 h bias {c['bias']:+.2f}")
        if z and z["rmse"] and c["rmse"] >= z["rmse"]:
            fails.append(f"{r}: no better than nothing-changes at 2 h ({c['rmse']:.2f} vs {z['rmse']:.2f})")
    if n_all:
        hc, hh = math.sqrt(c_sq / n_all), math.sqrt(h_sq / n_all)
        notes.append(f"house 2 h RMSE: candidate {hc:.2f}, champion {hh:.2f}")
        if hc > hh + 1e-6:
            fails.append(f"house 2 h error {hc:.2f} worse than the champion's {hh:.2f}")
    if not champ:
        notes.append("no champion scores: judged against nothing-changes and the bias bound only")
    if signs is not None:
        if signs["checks"] == 0:
            fails.append("no what-if checks could run")
        elif signs["rate"] > SIGN_MAX:
            fails.append(f"what-if signs: {signs['violations']} of {signs['checks']} wrong ({'; '.join(signs['examples'][:3])})")
    if rep:
        c, h = rep.get(candidate), rep.get(champion)
        if c and h:
            if c["starts_total"] > h["starts_total"]:
                fails.append(f"replay: {c['starts_total']} compressor starts vs champion {h['starts_total']}")
            if sum(c["short_runs"].values()) > sum(h["short_runs"].values()):
                fails.append(f"replay: more short runs ({sum(c['short_runs'].values())} vs {sum(h['short_runs'].values())})")
            if c["comfort_rms_F"] is not None and h["comfort_rms_F"] is not None and c["comfort_rms_F"] > h["comfort_rms_F"] + COMFORT_TOL:
                fails.append(f"replay: comfort {c['comfort_rms_F']:.2f} vs champion {h['comfort_rms_F']:.2f} F")
            if c["unserved_p10_h"] > h["unserved_p10_h"] + UNSERVED_TOL:
                fails.append(f"replay: priority-10 rooms unserved {c['unserved_p10_h']} h vs champion {h['unserved_p10_h']} h")
            if c["plan_failures"] > h["plan_failures"]:
                fails.append(f"replay: {c['plan_failures']} failed plans")
        elif c is None:
            fails.append("replay: the candidate couldn't be replayed")
    return not fails, fails, notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True); ap.add_argument("--champion")
    ap.add_argument("--data", required=True); ap.add_argument("--model"); ap.add_argument("--config", required=True)
    ap.add_argument("--since", required=True, help="score from here (local ISO): the champion's training end")
    ap.add_argument("--night", help="start of the night to replay (local ISO); default the last 21:00 with 10 h of log after it")
    ap.add_argument("--no-replay", action="store_true"); ap.add_argument("--out")
    a = ap.parse_args()
    t0 = time.time()
    L = lh.Log(lh.load_days(a.data))
    cfg = json.load(open(a.config)); cfg = cfg.get("data", cfg)
    tz = L.t0.tzinfo
    since = datetime.fromisoformat(a.since); since = since.replace(tzinfo=tz) if since.tzinfo is None else since
    lo, hi = int((since - L.t0).total_seconds() // 60), L.n
    models = {"candidate": learned.LearnedHouse(json.load(open(a.candidate)))}
    if a.champion:
        models["champion"] = learned.LearnedHouse(json.load(open(a.champion)))
    m = hm.HouseModel.from_dict(json.load(open(a.model))) if a.model else None
    board = scoreboard(L, models, lo, hi, physics=m)
    signs = sign_checks(L, models["candidate"], cfg, max(400, L.n - 7 * 1440), L.n)
    rep = None
    if not a.no_replay and m is not None:
        if a.night:
            night = datetime.fromisoformat(a.night); night = night.replace(tzinfo=tz) if night.tzinfo is None else night
        else:
            end = L.t0 + timedelta(minutes=L.n - 1)
            night = (end - timedelta(hours=10)).replace(hour=21, minute=0, second=0, microsecond=0)
            while night + timedelta(hours=10) > end:
                night -= timedelta(days=1)
        rep = {"night": night.isoformat(), "physics": replay.run_night(L, m, cfg, night, 10, None)}
        for name, lm in models.items():
            try:
                rep[name] = replay.run_night(L, m, cfg, night, 10, lm)
            except Exception as e:  # noqa: BLE001
                rep[name + "_error"] = f"{type(e).__name__}: {e}"
    ok, fails, notes = decide(board, signs, rep)
    res = {"at": datetime.now(tz).isoformat(), "since": since.isoformat(), "pass": ok, "fails": fails, "notes": notes,
           "board": board, "signs": signs, "replay": rep, "seconds": round(time.time() - t0)}
    print(("PASS" if ok else "FAIL") + (": " + "; ".join(fails) if fails else ""), flush=True)
    for name in ("candidate", "champion", "physics", "nothing"):
        by = board.get(name)
        if by:
            vals = [v["120"]["rmse"] for v in by.values() if "120" in v and v["120"]["n"] >= MIN_N]
            print(f"  {name:9s} 2 h RMSE by room: " + "  ".join(f"{r} {v['120']['rmse']:.2f}" for r, v in sorted(by.items())
                                                             if "120" in v and v["120"]["n"] >= MIN_N), flush=True)
    print(f"  what-if: {signs['violations']} of {signs['checks']} wrong; cross: {json.dumps(signs['cross'])}", flush=True)
    if rep:
        for k, v in rep.items():
            if isinstance(v, dict):
                print(f"  replay {k}: comfort {v['comfort_rms_F']} starts {v['starts_total']} short runs {sum(v['short_runs'].values())} "
                      f"unserved p10 {v['unserved_p10_h']} h energy {v['energy_unit_h']}", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
