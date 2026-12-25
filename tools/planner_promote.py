"""Hand units from the Green's planner to the mini PC planner (tools/planner_service.py) one at a time, when it has
earned it, and hand one back by itself if it does worse. Runs every 15 min (climate-planner-promote.timer).

    ~/room-climate-watch/venv/bin/python tools/planner_promote.py [--dry-run]   one check (what the timer runs)
    ... planner_promote.py status                                            where each unit stands, and why
    ... planner_promote.py clear UNIT                                        allow a rolled-back unit to be tried again
    ... planner_promote.py pause | resume                                    stop / restart promotions (rollbacks still run)
    ... planner_promote.py rollback UNIT                                     hand a unit back to the Green now

Order: minisplit_1 (Primary), then air_handler (first floor), then minisplit_2 (Davis's Room, occupied, last).

A unit is handed over (its id added to the setting external_units; no restart) only when all of these hold:
  - 10:00-15:00 local, and the previous unit in the order has run on the mini PC 48 h without a rollback;
  - the Green has room_climate/planner_inputs (v0.51.0+) and the unit is under model control;
  - the service planned for 24 h: at least 250 plans, under 2 % with errors, the newest under 10 min old;
  - over those 24 h its first-block choice for the unit matched the Green's (same class: off/sleep alike, setpoints
    within one step, 1.5 F) in at least 85 % of plans;
  - every room the unit serves that the house cares about (priority >= 1) is inside its band now.
A unit on the mini PC is handed back (removed from external_units, held until `clear`) if:
  - the service has sent nothing for it for 60 min (the Green already falls back after external_stale_s), or
  - a room it serves sat past its hard limit for 30 min, or
  - after 3 h on the mini PC, its rooms' time out of band since the handover beats the worst of the same clock hours on
    the 7 days before by more than 0.5 h, or its compressor starts beat the worst of those days by more than 2.
Every move is logged (planner_service/promote.jsonl), added to tools/updates.json, and a rollback is queued to the
user's phone (attention queue, key climate:planner-<unit>).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))
sys.path.insert(0, os.path.expanduser("~/ha-climate-app/tools"))
import core  # noqa: E402

ORDER = ["minisplit_1", "air_handler", "minisplit_2"]
SVC_DIR = os.path.expanduser("~/room-climate-watch/planner_service")
STATE = os.path.join(SVC_DIR, "promote_state.json")
LOG = os.path.join(SVC_DIR, "promote.jsonl")
UPDATES = os.path.expanduser("~/ha-climate-app/tools/updates.json")
DATA = "/config/room_climate_data"

WINDOW = (10, 15)            # local hours a handover may happen in
SETTLE_H = 48                # the previous unit's clean run before the next one goes
MIN_PLANS, MAX_ERR_FRAC, MAX_AGE_MIN = 250, 0.02, 10
MIN_AGREE = 0.85
STALE_ROLLBACK_MIN = 60
HARD_MIN = 30
EVAL_AFTER_H, OUT_MARGIN_H, STARTS_MARGIN = 3, 0.5, 2


def now():
    return datetime.now().astimezone()


def ws(msg):
    import comfort_fix as cf   # reads the token itself; it's never printed
    try:
        r = cf.call(msg)
    except SystemExit as e:   # comfort_fix exits on an error reply: make it an exception the caller can handle
        raise RuntimeError(f"{msg.get('type')} failed") from e
    return r[0] if isinstance(r, list) else r


def ssh(cmd, timeout=120):
    return subprocess.run(["ssh", "green", cmd], capture_output=True, timeout=timeout, check=True).stdout


def load_state():
    try:
        return json.load(open(STATE))
    except (OSError, ValueError):
        return {"units": {}, "paused": False}


def save_state(s):
    os.makedirs(SVC_DIR, exist_ok=True)
    tmp = STATE + ".tmp"
    json.dump(s, open(tmp, "w"), indent=1)
    os.replace(tmp, STATE)


def log(event, **kw):
    rec = {"t": now().isoformat(timespec="seconds"), "event": event, **kw}
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


# --- the Green's minute rows ---
def rows_between(t0, t1):
    """Rows from t0 to t1 (local), read from the Green: .jsonl for today, .jsonl.gz before."""
    out = []
    d = t0.date()
    while d <= t1.date():
        name = f"{DATA}/{d.isoformat()}.jsonl"
        try:
            raw = ssh(f"if [ -f {name} ]; then cat {name}; elif [ -f {name}.gz ]; then cat {name}.gz; fi")
        except subprocess.CalledProcessError:
            raw = b""
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        for line in raw.decode(errors="replace").splitlines():
            line = line.strip()
            if not (line.startswith("{") and line.endswith("}")):
                continue
            try:
                r = json.loads(line, strict=False)
                t = datetime.fromisoformat(r["t"])
            except (ValueError, KeyError):
                continue
            if t0 <= t <= t1:
                out.append((t, r))
        d += timedelta(days=1)
    return out


def unit_rooms(cfg, uid):
    return [r["id"] for r in cfg["rooms"] if r.get("unit") == uid and r.get("sensor")]


def window_stats(rows, rooms, uid, settings):
    """(hours any cared-about room of the unit sat out of band, compressor starts of the unit, longest stretch in minutes
    a room sat past its hard limit)."""
    out_min, starts, was_on, hard_run, hard_max = 0, 0, None, 0, 0
    for t, r in rows:
        bad = hard = False
        for rid in rooms:
            v = (r.get("rooms") or {}).get(rid) or {}
            temp, tgt, w = v.get("temp"), v.get("target"), v.get("prio")
            if temp is None or tgt is None or w is None:
                continue
            lo, hi = core.hard_limits(w, settings)
            hard |= temp < lo or temp > hi
            if w >= 1 and not core.dont_care(w):
                bl, ab = core.room_band(w, settings)
                bad |= temp < tgt - bl or temp > tgt + ab
        out_min += bad
        hard_run = hard_run + 1 if hard else 0
        hard_max = max(hard_max, hard_run)
        on = ((r.get("units") or {}).get(uid) or {}).get("action") in ("heating", "cooling")
        starts += bool(on and was_on is False)
        was_on = on
    return out_min / 60.0, starts, hard_max


# --- the service's records ---
def svc_records(since):
    recs = []
    d = since.date()
    while d <= now().date():
        p = os.path.join(SVC_DIR, d.isoformat() + ".jsonl")
        if os.path.exists(p):
            for line in open(p):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if datetime.fromisoformat(r["t"]) >= since:
                    recs.append(r)
        d += timedelta(days=1)
    return recs


def label_class(lab):
    if lab in (None, "off", "sleep"):
        return ("off", 0.0)
    if lab.startswith("sp@"):
        try:
            return ("sp", float(lab[3:]))
        except ValueError:
            pass
    return (lab, 0.0)


def same_class(a, b):
    ca, cb = label_class(a), label_class(b)
    return ca[0] == cb[0] and abs(ca[1] - cb[1]) <= 1.5


def external_units(settings):
    return [x.strip() for x in (settings.external_units or "").split(",") if x.strip()]


def set_external(units_now):
    ws({"type": "room_climate/set_settings", "settings": {"external_units": ",".join(units_now)}})


def note_update(title, why, changes):
    try:
        d = json.load(open(UPDATES))
        d.insert(0, {"version": "planner", "deployed": now().strftime("%Y-%m-%d %H:%M"), "title": title, "why": why,
                     "changes": changes, "expect": [], "charts": ["comfort", "starts"]})
        json.dump(d, open(UPDATES, "w"), indent=1)
    except (OSError, ValueError) as e:
        print("updates.json not updated:", e)


def tell_user(uid, title, steps):
    try:
        sys.path.insert(0, os.path.expanduser("~/ha-tools/attention"))
        import attention
        attention.add(title, steps=steps, minutes=5, due=now().date().isoformat(), key=f"climate:planner-{uid}")
    except Exception as e:  # noqa: BLE001 - the log still has it
        print("attention queue not reached:", e)


# --- the checks ---
def promote_check(uid, cfg, settings, st, t):
    """[] when the unit may be handed over now, else the reasons it may not."""
    why = []
    if not (WINDOW[0] <= t.hour < WINDOW[1]):
        why.append(f"outside {WINDOW[0]}:00-{WINDOW[1]}:00")
    u = next((x for x in cfg["units"] if x["id"] == uid), None)
    if u is None or u.get("control") != "model":
        why.append("not under model control")
    i = ORDER.index(uid)
    if i > 0:
        prev = st["units"].get(ORDER[i - 1]) or {}
        if prev.get("status") != "external" or (t - datetime.fromisoformat(prev["since"])).total_seconds() < SETTLE_H * 3600:
            why.append(f"{ORDER[i - 1]} hasn't run {SETTLE_H} h on the mini PC yet")
    try:
        ws({"type": "room_climate/planner_inputs"})
    except Exception:  # noqa: BLE001
        why.append("the Green has no room_climate/planner_inputs (needs v0.51.0)")
    recs = svc_records(t - timedelta(hours=24))
    if len(recs) < MIN_PLANS:
        why.append(f"only {len(recs)} service plans in 24 h (needs {MIN_PLANS})")
    if recs:
        errs = sum(1 for r in recs if r.get("error") or r.get("send_error"))
        if errs > MAX_ERR_FRAC * len(recs):
            why.append(f"{errs} of {len(recs)} service plans had errors")
        age = (t - datetime.fromisoformat(recs[-1]["t"])).total_seconds() / 60
        if age > MAX_AGE_MIN:
            why.append(f"the service's newest plan is {age:.0f} min old")
        pairs = [(r["svc"]["run"].get(uid), (r["live"].get("run") or {}).get(uid)) for r in recs
                 if r.get("svc") and r.get("live") and (r["live"].get("run") or {}).get(uid) is not None]
        agree = sum(same_class(a, b) for a, b in pairs) / len(pairs) if pairs else 0.0
        if agree < MIN_AGREE:
            why.append(f"agrees with the Green on {uid} in {agree:.0%} of {len(pairs)} plans (needs {MIN_AGREE:.0%})")
    last = rows_between(t - timedelta(minutes=5), t)
    if last:
        _, r = last[-1]
        for rid in unit_rooms(cfg, uid):
            v = (r.get("rooms") or {}).get(rid) or {}
            temp, tgt, w = v.get("temp"), v.get("target"), v.get("prio")
            if None in (temp, tgt, w) or w < 1 or core.dont_care(w):
                continue
            bl, ab = core.room_band(w, settings)
            if not (tgt - bl <= temp <= tgt + ab):
                why.append(f"{rid} out of band now ({temp:.1f} F, target {tgt:.1f})")
    else:
        why.append("no recent row from the Green")
    return why


def rollback_check(uid, cfg, settings, info, t):
    """None if the unit is doing fine on the mini PC, else why to hand it back."""
    since = datetime.fromisoformat(info["since"])
    recs = svc_records(t - timedelta(minutes=STALE_ROLLBACK_MIN))
    if (t - since).total_seconds() > STALE_ROLLBACK_MIN * 60 and not any(uid in (r.get("sent") or {}) for r in recs):
        return f"the mini PC planner sent nothing for {uid} in {STALE_ROLLBACK_MIN} min"
    t0 = max(since, t - timedelta(hours=24))
    rows = rows_between(t0, t)
    rooms = unit_rooms(cfg, uid)
    out_h, starts, hard_max = window_stats(rows, rooms, uid, settings)
    if hard_max >= HARD_MIN:
        return f"a room on {uid} sat past its hard limit for {hard_max} min"
    if (t - since).total_seconds() < EVAL_AFTER_H * 3600:
        return None
    base = info.get("baseline")
    if not base or base.get("from") != t0.isoformat():
        b = [window_stats(rows_between(t0 - timedelta(days=d), t - timedelta(days=d)), rooms, uid, settings) for d in range(1, 8)]
        base = {"from": t0.isoformat(), "out_h": [round(x[0], 2) for x in b], "starts": [x[1] for x in b]}
        info["baseline"] = base
    if out_h > max(base["out_h"]) + OUT_MARGIN_H:
        return f"{out_h:.1f} h out of band since the handover vs at most {max(base['out_h']):.1f} h the same hours the 7 days before"
    if starts > max(base["starts"]) + STARTS_MARGIN:
        return f"{starts} compressor starts since the handover vs at most {max(base['starts'])} the same hours the 7 days before"
    info["last_eval"] = {"t": t.isoformat(timespec="seconds"), "out_h": round(out_h, 2), "starts": starts}
    return None


def do_rollback(uid, why, st, settings, t):
    ext = [x for x in external_units(settings) if x != uid]
    set_external(ext)
    st["units"][uid] = {"status": "held", "since": t.isoformat(), "why": why}
    log("rollback", unit=uid, why=why)
    note_update(f"{uid} handed back to the Green's planner", why, [f"external_units = '{','.join(ext)}'"])
    tell_user(uid, f"Climate: {uid} went back to the Green's planner",
              f"The mini PC planner was doing worse: {why}. Nothing to do unless you want it retried: ask Claude to "
              f"run tools/planner_promote.py clear {uid}.")


def run(dry=False):
    t = now()
    st = load_state()
    cfg = ws({"type": "room_climate/get"})
    settings = core.settings_from(cfg.get("settings"))
    ext = external_units(settings)
    # rollbacks first
    for uid in ext:
        info = st["units"].setdefault(uid, {"status": "external", "since": t.isoformat()})
        why = rollback_check(uid, cfg, settings, info, t)
        if why:
            if dry:
                print("would roll back", uid, why)
            else:
                do_rollback(uid, why, st, settings, t)
                ext = [x for x in ext if x != uid]
    # then at most one promotion
    if not st.get("paused"):
        for uid in ORDER:
            info = st["units"].get(uid) or {}
            if uid in ext or info.get("status") == "held":
                continue
            why = promote_check(uid, cfg, settings, st, t)
            st["units"].setdefault(uid, {"status": "shadow"})["waiting"] = why
            if dry:
                print(uid, "waiting:" if why else "ready", "; ".join(why))
            if not why:
                if dry:
                    print("would hand over", uid)
                else:
                    set_external(ext + [uid])
                    st["units"][uid] = {"status": "external", "since": t.isoformat()}
                    log("handover", unit=uid)
                    note_update(f"{uid} handed to the mini PC planner", "It planned in shadow for 24 h and agreed with the Green; "
                                "the Green's planner keeps running as the fallback.", [f"external_units = '{','.join(ext + [uid])}'"])
            break   # only the next unit in the order is considered
    if not dry:
        save_state(st)
    return st


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="check", choices=["check", "status", "clear", "pause", "resume", "rollback"])
    ap.add_argument("unit", nargs="?")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.cmd == "check":
        run(a.dry_run)
    elif a.cmd == "status":
        st = load_state()
        print("paused" if st.get("paused") else "active")
        for uid in ORDER:
            print(uid, json.dumps(st["units"].get(uid) or {"status": "shadow"}))
    elif a.cmd in ("pause", "resume"):
        st = load_state()
        st["paused"] = a.cmd == "pause"
        save_state(st)
        log(a.cmd)
    elif a.cmd == "clear":
        st = load_state()
        st["units"].pop(a.unit, None)
        save_state(st)
        log("clear", unit=a.unit)
    elif a.cmd == "rollback":
        st = load_state()
        cfg = ws({"type": "room_climate/get"})
        do_rollback(a.unit, "asked by hand", st, core.settings_from(cfg.get("settings")), now())
        save_state(st)


if __name__ == "__main__":
    main()
