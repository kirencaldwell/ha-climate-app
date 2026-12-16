"""The learned residual on the thermal model (custom_components/room_climate/residual.py) and how the planner uses it."""
import os
import sys
from collections import deque
from datetime import datetime, timedelta

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "custom_components", "room_climate"))
import core  # noqa: E402
import mpc  # noqa: E402
import residual  # noqa: E402

NOW = datetime.fromisoformat("2026-12-16T22:00:00-08:00")


def model(w_one=0.6, cap=1.5):
    w = [0.0] * len(residual.FEATURES); w[0] = w_one
    return residual.Residual({"kind": "residual", "features": list(residual.FEATURES), "rooms": {"bed": {"w": w, "cap": cap}}})


def test_refuses_a_file_with_other_inputs():
    try:
        residual.Residual({"kind": "residual", "features": ["one"], "rooms": {}})
    except ValueError:
        return
    raise AssertionError("must refuse a feature layout it doesn't know")


def test_offsets_are_the_2h_residual_as_a_rate_and_capped():
    assert abs(model(0.6).offsets(NOW, {"bed": 66.0}, {}, 40.0, None)["bed"] - 0.3) < 1e-9
    assert abs(model(5.0, cap=1.5).offsets(NOW, {"bed": 66.0}, {}, 40.0, None)["bed"] - 0.75) < 1e-9
    assert model().offsets(NOW, {"other": 66.0}, {}, 40.0, None) == {}


def test_trend_uses_the_reading_an_hour_back():
    w = [0.0] * len(residual.FEATURES); w[residual.FEATURES.index("trend_60")] = 1.0
    m = residual.Residual({"kind": "residual", "features": list(residual.FEATURES), "rooms": {"bed": {"w": w, "cap": 5}}})
    d = deque([(NOW - timedelta(minutes=61), 65.0), (NOW - timedelta(minutes=30), 65.5)])
    assert abs(m.offsets(NOW, {"bed": 66.0}, {"bed": d}, 40.0, None)["bed"] - 0.5) < 1e-9


def test_shadow_mode_never_reaches_the_planner():
    sh = mpc.ShadowPlanner()
    sh.residual = model(0.6)
    sh.residual_now = {"bed": 0.3}
    sh.residual_on = False
    assert "bed" not in (sh.corrections().get("offsets") or {})
    sh.residual_on = True
    assert abs(sh.corrections()["offsets"]["bed"] - 0.3) < 1e-9


def test_settings_default_is_shadow():
    assert core.Settings().residual_mode == "shadow"
