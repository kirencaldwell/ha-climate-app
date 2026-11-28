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
rows = list(datalog.read_rows(base + "/room_climate_data", (datetime.now() - timedelta(days=4)).strftime("%Y-%m-%d")))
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
t0 = time.time()
cal = mgr._balance_calibrate_run(ctx, rows)
print(f"calibration from {cal['windows']} windows in {time.time() - t0:.1f}s: house scale {cal['house_scale']}, pooled {cal['pooled']}")
print({r: v for r, v in cal["rooms"].items()})
mgr.data = dict(cfg, balance_cal=(None if os.environ.get("NOCAL") else cal))
for mult in (None, {"living_room": 4.0}):
    t0 = time.time()
    out = mgr._balance_run(ctx, 8.0, mult, 0.0)
    print(f"\n8 h from {now:%m-%d %H:%M}, mix {mult}: {time.time() - t0:.2f}s  mode {out['mode']}  house error {out['house_error']} (physics bound {out['house_bound']})"
          + (f" -> with the mix {out['custom_house_error']}" if mult else ""))
    for rid, v in out["rooms"].items():
        print(f"  {v['name']:16s} weight {v['weight']:5.1f} allowed {v['allowed']:.2f}  predicted {v['rms']:.2f} (bound {v['bound']:.2f})"
              + (f"  mixed {v['custom']['rms']:.2f}" if "custom" in v else ""))
    json.dump(out, open(os.path.join(os.environ.get('CLAUDE_JOB_DIR', '.'), 'tmp', 'bal_%s.json' % ('mix' if mult else 'base')), 'w'))
    print("  blocks:", [(b["from"][11:16], b["to"][11:16], b["house_error"]) for b in out["blocks"]])
