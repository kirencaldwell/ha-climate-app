"""The learned residual: what the thermal model gets wrong about each room over the next 2 h, learned from things no
command changes (the room's recent trend, outdoor and sun over the plan, the time of day), never from the units' commands.

So the units' effects stay the thermal model's (they can't come out backwards, whatever the data), and the learned part
only moves each room's level: nights in Bedroom 3 with its door shut, a sunny afternoon the model underrates. The planner
gets it as a per-room drift (F/h) added to the thermal model, the same channel as the observer's offsets.

Trained on the mini PC (tools/residual_house.py, ridge per room on 2 h residuals of the thermal model as fitted), copied
in as room_climate_residual.json. Pure Python.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta

FEATURES = ("one", "out_minus_t", "sun_h", "hour_sin", "hour_cos", "trend_60", "trend_180", "house_minus_t")
HORIZON_H = 2.0


def features(now: datetime, t0: float, t60, t180, house_mean: float, out_mean, sun_mean: float) -> list:
    """The inputs, in FEATURES order (shared with tools/residual_house.py). Missing history: no trend."""
    h = (now.hour + now.minute / 60.0) * 2 * math.pi / 24
    return [1.0, 0.0 if out_mean is None else out_mean - t0, sun_mean, math.sin(h), math.cos(h),
            0.0 if t60 is None else t0 - t60, 0.0 if t180 is None else t0 - t180, house_mean - t0]


class Residual:
    def __init__(self, d: dict):
        if d.get("kind") != "residual" or list(d.get("features", [])) != list(FEATURES):
            raise ValueError("not a residual model this version can read")
        self.rooms = {r: (list(v["w"]), float(v.get("cap", 1.5))) for r, v in d["rooms"].items()}
        self.meta = d.get("meta", {})

    def predict(self, room: str, x: list):
        """The thermal model's 2 h error for a room (F, + = the room ends warmer than it predicts), capped."""
        if room not in self.rooms:
            return None
        w, cap = self.rooms[room]
        v = sum(a * b for a, b in zip(w, x))
        return max(-cap, min(cap, v))

    def offsets(self, now: datetime, temps: dict, readings: dict, outdoor, sun_at) -> dict:
        """room -> extra F/h for the thermal model over the plan. readings: room -> deque[(t, F)] (mpc's buffer).
        outdoor: F or f(t); sun_at: f(t) -> {"h", ...}."""
        pts = [now + timedelta(minutes=m) for m in range(5, 121, 10)]
        outs = [outdoor(t) if callable(outdoor) else outdoor for t in pts]
        outs = [float(o) for o in outs if o is not None]
        out_mean = sum(outs) / len(outs) if outs else None
        sun_mean = (sum(float((sun_at(t) or {}).get("h", 0.0)) for t in pts) / len(pts)) if sun_at else 0.0
        vals = [v for v in temps.values() if v is not None]
        house = sum(vals) / len(vals) if vals else 0.0

        def back(d, minutes):
            target, val = now - timedelta(minutes=minutes), None
            for t, v in d or ():
                if t > target:
                    break
                val = v if target - t <= timedelta(minutes=10) else None
            return val
        out = {}
        for room, t0 in temps.items():
            if t0 is None or room not in self.rooms:
                continue
            d = readings.get(room)
            r = self.predict(room, features(now, t0, back(d, 60), back(d, 180), house, out_mean, sun_mean))
            if r is not None:
                out[room] = r / HORIZON_H
        return out
