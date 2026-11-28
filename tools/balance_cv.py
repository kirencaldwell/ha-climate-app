"""Offline smoke test of the integration's balance code (Manager._balance_run / _balance_calibrate_run) with stand-ins for Home
Assistant, on the real model and the mirrored minute logs. Prints what the mixing board would show."""
import glob, gzip, importlib, importlib.abc, importlib.machinery, json, os, sys, time
from datetime import datetime, timedelta
from unittest.mock import MagicMock


class Fake(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name == "homeassistant" or name.startswith("homeassistant.") or name == "voluptuous":
            return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        m = MagicMock(name=spec.name); m.__path__ = []; m.__spec__ = spec; m.__name__ = spec.name
        return m

    def exec_module(self, module):
        pass


sys.meta_path.insert(0, Fake())
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
pkg = importlib.import_module("custom_components.room_climate")
from custom_components.room_climate import core, datalog, model as hm  # noqa: E402

pkg.dt_util.parse_datetime = lambda s: datetime.fromisoformat(s) if s else None
pkg.dt_util.now = lambda: datetime.now().astimezone()
base = os.path.expanduser("~/.local/share/room-climate-watch/ha")
m = hm.HouseModel.from_dict(json.load(open(base + "/room_climate_model.json")))
cfg = json.load(open(base + "/.storage/room_climate")); cfg = cfg.get("data", cfg)
rows = list(datalog.read_rows(base + "/room_climate_data", (datetime.now() - timedelta(days=int(os.environ.get('DAYS', '10')))).strftime("%Y-%m-%d")))
last = rows[-1]
now = datetime.fromisoformat(last["t"])
mgr = object.__new__(pkg.Manager)
mgr.data = cfg
rooms = [pkg._room_from_dict(r) for r in cfg["rooms"]]
temps = {rid: v["temp"] for rid, v in last["rooms"].items() if v.get("temp") is not None}
tracking = json.load(open(os.path.join(os.environ.get("CLAUDE_JOB_DIR", ""), "tmp", "tracking.json"))) if os.path.exists(os.path.join(os.environ.get("CLAUDE_JOB_DIR", ""), "tmp", "tracking.json")) else {}
obs = (tracking.get("data", tracking).get("observer") or {})
sun = last.get("sun") or {}
ctx = {"model": m, "rooms": rooms, "units": [u["id"] for u in cfg["units"]], "temps": temps, "offsets": obs.get("offsets"),
       "effect_scale": obs.get("effect_scale"), "outdoor": lambda t: last.get("outdoor"),
       "sun": lambda t: hm.sun_from_irradiance(sun["elev"], sun.get("az"), sun.get("ghi"), sun.get("dni"), sun.get("dhi")) if sun.get("elev") is not None else {},
       "settings": core.settings_from(cfg.get("settings")), "now": now}

import math
import numpy as np
# collect (room, predicted, real) per window with the production code path, remembering window order
from custom_components.room_climate import balance
captured = []
orig = balance.calibrate
balance.calibrate = lambda pairs: captured.append(pairs) or orig(pairs)
t0 = time.time()
mgr._balance_calibrate_run(ctx, rows)
pairs = captured[0]
print(f"{len(pairs['house'])} windows in {time.time() - t0:.1f}s")
rooms_all = pairs["rooms"]; house_all = pairs["house"]
nr = len(rooms_all)
def fold_idx(n, f, folds=4):
    return range(n * f // folds, n * (f + 1) // folds)
# rooms list is ordered by window; per-window room count is fixed-ish: split by blocks of the list
errs_raw, errs_cal = [], []
for f in range(4):
    test = set(fold_idx(nr, f)); train = [x for i, x in enumerate(rooms_all) if i not in test]
    htest = set(fold_idx(len(house_all), f)); htrain = [x for i, x in enumerate(house_all) if i not in htest]
    cal = orig({"rooms": train, "house": htrain})
    for i in test:
        rid, p, q = rooms_all[i]
        if rid == "living_room":
            continue
        c = cal["rooms"].get(rid) or cal["pooled"]
        errs_raw.append(p - q); errs_cal.append(math.sqrt(c["a"] * p * p + c["f"]) - q)
e0, e1 = np.array(errs_raw), np.array(errs_cal)
print(f"per-room RMS error, living room left out: raw RMSE {np.sqrt((e0**2).mean()):.3f} (bias {e0.mean():+.3f}) -> calibrated {np.sqrt((e1**2).mean()):.3f} (bias {e1.mean():+.3f})")
h0, h1 = [], []
for f in range(4):
    test = set(fold_idx(len(house_all), f)); train = [x for i, x in enumerate(house_all) if i not in test]
    k = sum(p * q for p, q in train) / sum(p * p for p, _ in train)
    for i in test:
        p, q = house_all[i]; h0.append(p - q); h1.append(k * p - q)
h0, h1 = np.array(h0), np.array(h1)
real_h = np.array([q for _, q in house_all])
print(f"house error (mean real {real_h.mean():.2f}): raw RMSE {np.sqrt((h0**2).mean()):.3f} (bias {h0.mean():+.3f}) -> calibrated {np.sqrt((h1**2).mean()):.3f} (bias {h1.mean():+.3f})")
