"""Is a room's sensor telling the truth? A sensor that is broken, moved, or sitting in a PC's exhaust reads far from what the
thermal model expects, hour after hour: the model's 60-minute predictions for that room come out the same way wrong, again
and again. This looks at those prediction errors (model minus reading) over the last few hours and flags a room whose errors
are large and nearly all on the same side. Pure Python, no Home Assistant imports.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional


def assess(samples: dict, now: datetime, window_h: float = 6.0, bias_f: float = 1.5, min_n: int = 24,
           consistency: float = 0.85) -> dict:
    """samples: room id -> [(time, model_error_F)] (model minus reading, 60-minute predictions). Returns room id ->
    {"bias": mean error, "n": samples, "dir": "warmer" | "colder" (how the sensor reads against the model), "frac": share of
    errors on the bias's side, "hours": span of the evidence} for every room that is off; rooms with too little data are left out."""
    cut = now - timedelta(hours=window_h)
    out = {}
    for rid, items in samples.items():
        es = [(t, e) for t, e in items if t >= cut]
        if len(es) < min_n:
            continue
        vals = [e for _, e in es]
        bias = sum(vals) / len(vals)
        if abs(bias) < bias_f:
            continue
        frac = sum(1 for v in vals if (v < 0) == (bias < 0)) / len(vals)
        if frac < consistency:
            continue
        span = (max(t for t, _ in es) - min(t for t, _ in es)).total_seconds() / 3600
        out[rid] = {"bias": round(bias, 2), "n": len(vals), "dir": "warmer" if bias < 0 else "colder", "frac": round(frac, 2),
                    "hours": round(span, 1)}
    return out


def message(name: str, entity: str, info: dict) -> str:
    return (f"{name} has read about {abs(info['bias']):.1f} °F {info['dir']} than the thermal model expects, almost every "
            f"time, for the last {info['hours']:.0f} h. The sensor ({entity}) may be broken, moved, or next to a heat source "
            f"or a draft (a PC, a window, a vent). If something changed on purpose, the model will relearn it over the next days.")
