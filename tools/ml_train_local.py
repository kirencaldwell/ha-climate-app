"""Train the ML correction on this machine from the logs mirrored off the Home Assistant Green.

    ~/.local/share/room-climate-watch/analysis-venv/bin/python tools/ml_train_local.py [--sync] [--eval-days 2]

1. --sync: tools/ha_sync.py pulls new logs and the live planner's ML rows from the Green.
2. Training rows = the live rows (the Green's planner logs one per completed prediction; out-of-sample by construction)
   plus, for earlier days, rows rebuilt here from the minute logs: for each day D the physics model is refitted on the days
   before D and replayed over D (ml_benchmark.fit_day / dataset_day; cached under the work directory, one new day a day).
3. Fit the correction (mlmodel.train: the pure-Python ridge the Green can run) and save it with a report.
4. Walk-forward score on the latest complete days (models trained only on the days before): physics alone, + ridge, and,
   if scikit-learn is installed, + trees and trees alone, so we see whether a heavier learner is worth deploying.

Work directory: ~/.local/share/room-climate-watch/ml  (corrector.json, report.json, history.jsonl, ode.json, bootstrap/).
Nothing is sent to the Green.
"""
import argparse, glob, gzip, json, os, sys, time
from datetime import datetime
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))  # appended: select.py must not shadow stdlib
import ha_sync  # noqa: E402
import local_fit as lf  # noqa: E402
import ml_benchmark as mb  # noqa: E402
import ml_pure  # noqa: E402
import mlmodel  # noqa: E402

MIRROR = os.path.expanduser("~/.local/share/room-climate-watch/ha")
WORK = os.path.expanduser("~/.local/share/room-climate-watch/ml")


def read_logs(d):
    rows = []
    for p in sorted(glob.glob(os.path.join(d, "room_climate_data", "*.jsonl*"))):
        raw = gzip.open(p, "rt").read() if p.endswith(".gz") else open(p).read()
        for x in raw.splitlines():
            if x.startswith("{"):
                try:
                    rows.append(json.loads(x))
                except ValueError:  # a line half-written when the file was copied (today's log is still growing)
                    pass
    rows.sort(key=lambda r: r["t"])
    return rows


def read_jsonl(p):
    if not os.path.exists(p):
        return []
    out = []
    for line in open(p):
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def export_hgb(model, X):
    """A fitted HistGradientBoostingRegressor as mlmodel.Trees (pure Python), checked against scikit-learn on a sample."""
    import numpy as np
    trees = []
    for it in model._predictors:
        for tp in it:
            n = tp.nodes
            trees.append({"f": n["feature_idx"].astype(int).tolist(), "t": [float(x) for x in n["num_threshold"]],
                          "l": n["left"].astype(int).tolist(), "r": n["right"].astype(int).tolist(),
                          "leaf": n["is_leaf"].astype(int).tolist(), "v": [float(x) for x in n["value"]]})
    out = mlmodel.Trees(float(np.ravel(model._baseline_prediction)[0]), trees)
    idx = np.random.RandomState(0).choice(len(X), min(400, len(X)), replace=False)
    diff = max(abs(out.predict([float(v) for v in X[i]]) - float(model.predict(X[i:i + 1])[0])) for i in idx)
    assert diff < 1e-6, f"exported trees differ from scikit-learn by {diff}"
    return out


def build_blend(rows, pure, corrector, weight=0.5):
    """The deployable blend: the ridge correction + trees fitted on every pure row (all days), half and half."""
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingRegressor
    rooms = sorted({r[1] for r in rows} | {r[1] for v in pure.values() for r in v})
    oh = {q: [1.0 if q == x else 0.0 for x in rooms] for q in rooms}
    trees = {}
    for h in mlmodel.HORIZONS:
        pr = [r for v in pure.values() for r in mlmodel.pad(v) if r[2] == h]
        if len(pr) < 300:
            continue
        X = np.array([r[4][1:] + oh[r[1]] for r in pr])
        gb = HistGradientBoostingRegressor(max_depth=3, max_iter=120, learning_rate=0.05, l2_regularization=5.0,
                                           min_samples_leaf=30, random_state=0).fit(X, np.array([r[3] for r in pr]))
        trees[h] = export_hgb(gb, X)
    return mlmodel.MLBlend(rooms, corrector, trees, weight, nf=mlmodel.NF) if trees else None


def rmse(v):
    return (sum(x * x for x in v) / len(v)) ** 0.5 if v else float("nan")


def evaluate(rows, eval_days, pure=None):
    """Walk-forward: for each of the latest complete days, train on the rows before it, score on it. `pure`: {day: rows}
    for every day in the log (ml_pure): "trees (all days)" is trained on those, which need no out-of-sample physics."""
    try:
        import numpy as np
        from sklearn.ensemble import HistGradientBoostingRegressor
    except ImportError:
        np = None
    days = sorted({r[0][:10] for r in rows})[-(eval_days + 1):-1] if len(rows) else []  # latest day may be incomplete
    err = {k: {h: [] for h in mlmodel.HORIZONS} for k in ("nothing", "physics", "+ ridge", "+ trees", "trees", "trees (all days)", "blend")}
    for day in days:
        tr = [r for r in rows if r[0][:10] < day]
        te = [r for r in rows if r[0][:10] == day]
        c = mlmodel.train(tr)
        for h in mlmodel.HORIZONS:
            Xtr = [r[4] for r in tr if r[2] == h]
            rooms = sorted({r[1] for r in rows})
            oh = lambda room: [1.0 if room == q else 0.0 for q in rooms]
            if np is not None and len(Xtr) > 300:
                Xa = np.array([r[4] + oh(r[1]) for r in tr if r[2] == h])
                res = np.array([r[3] - r[4][0] for r in tr if r[2] == h])
                gb = dict(max_depth=3, max_iter=120, learning_rate=0.05, l2_regularization=5.0, min_samples_leaf=30, random_state=0)
                tres = HistGradientBoostingRegressor(**gb).fit(Xa, res)
                tpure = HistGradientBoostingRegressor(**gb).fit(Xa[:, 1:], np.array([r[3] for r in tr if r[2] == h]))
            else:
                tres = tpure = None
            tall = None
            if np is not None and pure:
                prows = [r for d_, v in pure.items() if d_ < day for r in mlmodel.pad(v) if r[2] == h]  # every earlier day, no physics needed
                if len(prows) > 300:
                    Xp = np.array([r[4] + oh(r[1]) for r in prows])[:, 1:]
                    gb2 = dict(max_depth=3, max_iter=120, learning_rate=0.05, l2_regularization=5.0, min_samples_leaf=30, random_state=0)
                    tall = HistGradientBoostingRegressor(**gb2).fit(Xp, np.array([r[3] for r in prows]))
            for r in te:
                if r[2] != h:
                    continue
                y, f = r[3], r[4]
                err["nothing"][h].append(-y)
                err["physics"][h].append(f[0] - y)
                err["+ ridge"][h].append(f[0] + (c.correct(r[1], h, f) if c else 0.0) - y)
                if tres is not None:
                    x = np.array([f + oh(r[1])])
                    err["+ trees"][h].append(f[0] + float(tres.predict(x)[0]) - y)
                    err["trees"][h].append(float(tpure.predict(x[:, 1:])[0]) - y)
                if tall is not None:
                    xa = np.array([f + oh(r[1])])[:, 1:]
                    pt = float(tall.predict(xa)[0])
                    err["trees (all days)"][h].append(pt - y)
                    err["blend"][h].append(0.5 * (f[0] + (c.correct(r[1], h, f) if c else 0.0)) + 0.5 * pt - y)
    return days, {k: {str(h): rmse(v) for h, v in d.items()} for k, d in err.items() if any(d[h] for h in d)}, \
        {str(h): len(err["physics"][h]) for h in mlmodel.HORIZONS}


def starts_ok(starts, min_starts=4, share=0.6):
    """Does the model know the heaters work? For every unit with enough held-out heating starts that really warmed its room by 0.5 F or
    more in an hour, it must predict at least `share` of that. A model that doesn't leaves rooms cold: heating looks useless to the
    planner (12-11: the Primary bedroom). -> (ok, what failed)."""
    bad = [f"{u}: {v['room']} really {v['real']:+.2f} F in an hour, predicted {v['learned']:+.2f}" for u, v in (starts or {}).items()
           if v["starts"] >= min_starts and v["real"] >= 0.5 and not v["learned"] >= share * v["real"]]
    return not bad, "; ".join(bad)


def learned_nightly(force=False, dry=False):
    """The learned house model the planner predicts with (learned.py), promoted only through the nightly gate
    (tools/nightly_gate.py):

    1. Fetch the live model (the champion) and the room config from the Green.
    2. Train a candidate on the log up to the champion's training end (at least 1 day and at most 3 days before the log
       ends), so both are scored on the same hours neither has seen.
    3. The gate: scoreboard per room (vs champion, nothing-changes, the thermal model), what-if signs, closed-loop replay of
       last night. Plus the old check that it knows what the heaters do (starts_ok).
    4. Only if all pass: train on everything, stamp the verdict into the file (the Green loads only a passed model) and
       push; the Green keeps the file it replaces as .prev. --push-force skips the verdict (stamped as forced)."""
    import subprocess
    from datetime import timedelta
    py, data = sys.executable, os.path.join(MIRROR, "room_climate_data")
    common = [os.path.join(HERE, "learned_house.py"), "--data", data, "--trees", "60", "--lr", "0.2", "--leak", "--wx"]
    out = {}
    try:
        champ, cfgp = os.path.join(WORK, "champion.json"), os.path.join(WORK, "room_climate_config.json")
        r = subprocess.run(ha_sync.SSH + ["cat /config/room_climate_learned.json"], capture_output=True, timeout=180)
        have_champ = r.returncode == 0 and r.stdout.startswith(b"{")
        if have_champ:
            open(champ, "wb").write(r.stdout)
        r = subprocess.run(ha_sync.SSH + ["cat /config/.storage/room_climate"], capture_output=True, timeout=60, check=True)
        open(cfgp, "wb").write(r.stdout)
        days = sorted(glob.glob(os.path.join(data, "*.jsonl*")))
        last = None
        for x in reversed(read_logs_tail(days[-1])):
            last = datetime.fromisoformat(x["t"]); break
        cm = (json.load(open(champ)).get("meta") or {}).get("trained_until") if have_champ else None
        cut = datetime.fromisoformat(cm) if cm else last - timedelta(days=2)
        cut = min(max(cut, last - timedelta(days=3)), last - timedelta(days=1))
        out["since"] = cut.isoformat()
        rep, epk, ejs = (os.path.join(WORK, n) for n in ("learned_report.json", "learned_eval.pkl", "learned_eval.json"))
        subprocess.run([py] + common + ["--cut-at", cut.isoformat(), "--report", rep, "--save", epk], check=True,
                       capture_output=True, text=True, timeout=5400)
        subprocess.run([py, os.path.join(HERE, "learned_export.py"), epk, ejs], check=True, capture_output=True, text=True, timeout=600)
        full = json.load(open(rep))
        out["held_out"] = full["rmse_F"]; out["starts"] = full.get("starts")
        s_ok, s_bad = starts_ok(full.get("starts"))
        gate = os.path.join(WORK, "gate.json")
        cmd = [py, os.path.join(HERE, "nightly_gate.py"), "--candidate", ejs, "--data", data, "--config", cfgp, "--since", cut.isoformat(),
               "--model", os.path.join(MIRROR, "room_climate_model.json"), "--out", gate] + (["--champion", champ] if have_champ else [])
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=5400)
        print(r.stdout.strip()[-3000:], flush=True)
        g = json.load(open(gate))
        if not s_ok:
            g["pass"] = False; g.setdefault("fails", []).append(f"underrates the heating ({s_bad})")
        if force and not g["pass"]:
            g["notes"] = g.get("notes", []) + ["forced by the owner (--push-force) despite: " + "; ".join(g.get("fails", []))]
            g["pass"] = True
        json.dump(g, open(gate, "w"), indent=1, default=str)
        out["gate"] = {"pass": g["pass"], "fails": g.get("fails"), "notes": g.get("notes"), "signs": {k: g["signs"].get(k) for k in ("checks", "violations")},
                       "replay": {k: {q: v.get(q) for q in ("comfort_rms_F", "starts_total", "unserved_p10_h")} for k, v in (g.get("replay") or {}).items()
                                  if isinstance(v, dict)}}
        if not g["pass"]:
            out["push"] = "not pushed: the gate failed it: " + "; ".join(g.get("fails", []))
            print(out["push"], flush=True)
            return out
        if dry:
            out["push"] = "dry run: passed, not trained on everything or pushed"
            print(out["push"], flush=True)
            return out
        pk, js = os.path.join(WORK, "learned.pkl"), os.path.join(WORK, "room_climate_learned.json")
        subprocess.run([py] + common + ["--test-days", "0", "--save", pk], check=True, capture_output=True, text=True, timeout=5400)
        r = subprocess.run([py, os.path.join(HERE, "learned_export.py"), pk, js, "--gate", gate, "--push"], capture_output=True, text=True, timeout=600)
        out["push"] = (r.stdout + r.stderr).strip()[-400:]
        print("learned push:", out["push"], flush=True)
    except Exception as e:  # noqa: BLE001 - never stop the rest of the nightly job
        out["error"] = f"{type(e).__name__}: {e}"
        print("learned house model failed:", out["error"], flush=True)
    return out


def residual_nightly():
    """The learned residual on the thermal model (residual.py): trained on all but the last 2 days, scored on them, pushed.
    It only reaches the planner if the owner sets residual_mode "on" (default "shadow": computed and shown)."""
    import subprocess
    py, data = sys.executable, os.path.join(MIRROR, "room_climate_data")
    rep, js = os.path.join(WORK, "residual_report.json"), os.path.join(WORK, "room_climate_residual.json")
    out = {}
    try:
        subprocess.run([py, os.path.join(HERE, "residual_house.py"), "--data", data, "--model", os.path.join(MIRROR, "room_climate_model.json"),
                        "--save", js, "--report", rep], check=True, capture_output=True, text=True, timeout=3600)
        r = json.load(open(rep))
        out["house"] = r.get("house"); out["kept"] = [k for k, v in r["rooms"].items() if v.get("kept")]
        raw = open(js, "rb").read()
        dest = "/config/room_climate_residual.json"
        subprocess.run(ha_sync.SSH + [f"cat > {dest}.tmp && mv {dest}.tmp {dest}"], input=raw, check=True, timeout=120)
        out["push"] = "pushed"
        print(f"residual: physics {r['house']['physics']}, + residual {r['house']['with_residual']}; kept {out['kept']}; pushed", flush=True)
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
        print("residual failed:", out["error"], flush=True)
    return out


def weekly_proposals(force=False):
    """Mondays (or --proposals): draft experiments for the next agreed experiment day from the latest gate verdict, into
    ~/.local/share/room-climate-watch/ml/proposals.md. Drafts only: nothing runs without the owner's OK, and Bedroom 3 is
    occupied (only in-tolerance tests there, and only with a fresh OK)."""
    if not force and datetime.now().weekday() != 0:
        return None
    try:
        g = json.load(open(os.path.join(WORK, "gate.json")))
    except (OSError, ValueError):
        return None
    lines = [f"# Experiment proposals, {datetime.now():%Y-%m-%d}", "",
             "Drafts from the last nightly gate. Nothing runs without the owner's OK; Bedroom 3 only within tolerance and with a fresh OK.", ""]
    cand = (g.get("board") or {}).get("candidate") or {}
    worst = sorted(((v["120"]["rmse"], r, v["120"]) for r, v in cand.items() if "120" in v and v["120"]["n"] >= 12), reverse=True)[:3]
    for rm, r, v in worst:
        dn = ""
        if v.get("day") and v.get("night"):
            dn = f" (day {v['day']:.2f}, night {v['night']:.2f})"
        lines.append(f"- {r}: 2 h error {rm:.2f} F{dn}, bias {v['bias']:+.2f}.")
    sg = g.get("signs") or {}
    if sg.get("violations"):
        lines += ["", f"What-if signs: {sg['violations']} of {sg['checks']} wrong, e.g. " + "; ".join(sg.get("examples", [])[:3])]
    cross = sg.get("cross") or {}
    lines += ["", "Proposed tests (each about 2 h, at a time the rooms involved are unoccupied or within tolerance):"]
    lines.append("1. Leak, Bedroom 3: air handler steady for 2 h, Bedroom 3's unit alternating OFF and IDLE (heat, low setpoint) in "
                 "30-min blocks. Measures the leak gain the planner relies on. Comfort cost: Bedroom 3 may drift up to ~1 F. Needs the owner's OK.")
    if "air_handler" in cross:
        lines.append(f"2. Air handler step: from rest, one steady 60-min run in the afternoon, everything else off. The model says it "
                     f"warms its rooms {cross['air_handler']['own']:+.2f} F in 2 h and most elsewhere {cross['air_handler']['most']}.")
    lines.append("3. Primary unit: two 45-min runs at different setpoints (+2 and +4 F over the room), the air handler off. "
                 "Separates the unit's own effect from the shared compressor's.")
    nud = sum(v["120"].get("n_nudged", 0) for v in cand.values() if "120" in v)
    lines += ["", f"Nudged forecasts so far: {nud} (the exploration nudge is {'on' if nud else 'off or new'})."]
    path = os.path.join(WORK, "proposals.md")
    open(path, "w").write("\n".join(lines) + "\n")
    print(f"experiment proposals written to {path}", flush=True)
    return path


def read_logs_tail(path, n=50):
    """The last rows of one day's log (the newest timestamp)."""
    raw = gzip.open(path, "rt").read() if path.endswith(".gz") else open(path).read()
    rows = []
    for x in raw.splitlines()[-n:]:
        if x.startswith("{"):
            try:
                rows.append(json.loads(x))
            except ValueError:
                pass
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync", action="store_true")
    ap.add_argument("--eval-days", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--push", action="store_true", help="send the blend to the Green if it beats physics at every horizon")
    ap.add_argument("--push-force", action="store_true", help="send it whatever the walk-forward says")
    ap.add_argument("--learned-dry-run", action="store_true", help="only the learned model's gate, nothing pushed, then stop")
    a = ap.parse_args()
    if a.learned_dry_run:
        print(json.dumps(learned_nightly(dry=True), indent=1, default=str)[:4000])
        return
    t0 = time.time()
    if a.sync:
        sys.argv = [sys.argv[0]]
        ha_sync.main()
    os.makedirs(os.path.join(WORK, "bootstrap"), exist_ok=True)
    cfg = json.load(open(os.path.join(MIRROR, ".storage", "room_climate")))
    cfg = cfg.get("data", cfg)
    layout = lf.layout_from_config(cfg)
    logs = read_logs(MIRROR)
    dates = sorted({r["t"][:10] for r in logs})
    counts = {d: sum(1 for r in logs if r["t"][:10] == d) for d in dates}
    live = read_jsonl(os.path.join(MIRROR, "room_climate_ml_rows.jsonl"))
    first_live = min((r[0][:10] for r in live), default=None)
    today = datetime.now().astimezone().strftime("%Y-%m-%d")
    # rebuilt rows for the complete days before the live rows begin (the first two days have no history to fit on)
    days = [d for d in dates[2:] if counts[d] >= 1000 and d < today and (first_live is None or d < first_live)]
    ode_path = os.path.join(WORK, "ode.json")
    models = json.load(open(ode_path)) if os.path.exists(ode_path) else {}
    boot = {d: os.path.join(WORK, "bootstrap", f"{d}.json") for d in days}
    todo = [d for d in days if not os.path.exists(boot[d])]
    if todo:
        need_fit = [d for d in todo if d not in models]
        with Pool(min(a.workers, max(1, len(need_fit))), initializer=mb.init, initargs=(logs, layout, models)) as pool:
            for d, md in pool.imap_unordered(mb.fit_day, need_fit):
                models[d] = md
                json.dump(models, open(ode_path, "w"))
                print(f"  physics model fitted on the days before {d} ({time.time() - t0:.0f}s)", flush=True)
        with Pool(min(a.workers, len(todo)), initializer=mb.init, initargs=(logs, layout, models)) as pool:
            for d, rws in pool.imap_unordered(mb.dataset_day, todo):
                json.dump([[iso, rid, h, y, f] for rid, h, y, f, iso in rws], open(boot[d], "w"))
                print(f"  {d}: {len(rws)} rebuilt rows ({time.time() - t0:.0f}s)", flush=True)
    rows = []
    for d in days:
        rows += json.load(open(boot[d]))
    n_boot = len(rows)
    rows += live
    mlmodel.pad(rows)  # rows from before the inlet features existed get 0 there
    print(f"training rows: {n_boot} rebuilt from {len(days)} day(s) + {len(live)} live", flush=True)
    c = mlmodel.train(rows)
    report = {"at": datetime.now().astimezone().isoformat(timespec="seconds"), "rows_rebuilt": n_boot, "rows_live": len(live),
              "days_rebuilt": days, "first_live_day": first_live}
    if c is not None:
        json.dump({**c.to_dict(), "trained_on_rows": len(rows), "at": report["at"]}, open(os.path.join(WORK, "corrector.json"), "w"))
        report["enabled"] = {k: v for k, v in c.enabled.items()}
        report["held_out_rmse_physics_vs_corrected"] = c.report
        print(f"corrector: enabled for {sum(c.enabled.values())} of {len(c.enabled)} room/horizon pairs", flush=True)
    else:
        print("not enough rows yet for a correction", flush=True)
    model_path = os.path.join(MIRROR, "room_climate_model.json")
    pure = {}
    if os.path.exists(model_path):
        pure_days = [d for d in dates if counts[d] >= 1000 and d < today]
        pure = ml_pure.rows(logs, json.load(open(model_path)), layout, pure_days, a.workers, os.path.join(WORK, "pure"))
        report["rows_pure"] = sum(len(v) for v in pure.values())
        print(f"pure rows (no physics prediction needed): {report['rows_pure']} from {len(pure)} day(s)", flush=True)
    ev_days, rm, n = evaluate(rows, a.eval_days, pure)
    report["walk_forward"] = {"days": ev_days, "rmse_F": rm, "n": n}
    for k, v in rm.items():
        print(f"  {k:10s}" + "".join(f"{v[str(h)]:8.3f}" for h in mlmodel.HORIZONS), flush=True)
    print(f"  (rmse F at {', '.join(str(h) for h in mlmodel.HORIZONS)} min over {ev_days}, n={n})", flush=True)
    # the deployable blend (needs the pure rows and the ridge correction), and whether to send it to the Green
    blend = build_blend(rows, pure, c) if (pure and c is not None) else None
    if blend is not None:
        bp = os.path.join(WORK, "blend.json")
        json.dump(blend.to_dict(), open(bp, "w"))
        wf = rm.get("blend"), rm.get("physics")
        better = bool(wf[0] and wf[1] and all(wf[0][str(h)] < 0.97 * wf[1][str(h)] for h in mlmodel.HORIZONS))
        report["blend"] = {"file": bp, "kb": round(os.path.getsize(bp) / 1024), "beats_physics_by_3pct_everywhere": better}
        print(f"blend saved ({report['blend']['kb']} KiB); beats physics by 3% at every horizon in the walk-forward: {better}", flush=True)
        if (a.push and better) or a.push_force:
            import subprocess
            r = subprocess.run([sys.executable, os.path.join(HERE, "ml_push.py"), bp], capture_output=True, text=True, timeout=300)
            report["blend"]["push"] = (r.stdout + r.stderr).strip()[-400:]
            print("push:", report["blend"]["push"], flush=True)
        elif a.push:
            print("not pushed: the walk-forward does not show it clearly better", flush=True)
    if a.push or a.push_force:
        report["learned"] = learned_nightly(a.push_force)
        report["residual"] = residual_nightly()
        report["proposals"] = weekly_proposals()
    json.dump(report, open(os.path.join(WORK, "report.json"), "w"), indent=1)
    with open(os.path.join(WORK, "history.jsonl"), "a") as f:
        f.write(json.dumps({k: report[k] for k in ("at", "rows_rebuilt", "rows_live", "walk_forward")}) + "\n")
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
