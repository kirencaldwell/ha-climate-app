import os, sys
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "custom_components", "room_climate"))
import balance  # noqa: E402
import core  # noqa: E402
import model as hm  # noqa: E402

T0 = datetime(2026, 11, 20, 18, 0)


def house():
    """Two rooms on one unit: A gets most of it, B a third; both leak to a 40 F outdoors."""
    R = hm.RoomModel
    return hm.HouseModel(rooms={
        "a": R(loss=0.1, heat={"u": 6.0}, coupling={"b": 0.1}),
        "b": R(loss=0.1, heat={"u": 2.0}, coupling={"a": 0.1}),
    }, units={"u": hm.UnitModel()})


def est(weights, targets=None, hours=6, temps=(66.0, 66.0)):
    m = house()
    t0 = {"a": temps[0], "b": temps[1]}
    targets = targets or {"a": 70.0, "b": 70.0}
    p = balance.Problem(m, ["a", "b"], ["u"], T0, hours, t0, lambda t: 40.0, lambda t: {})
    return balance.Estimator(p, lambda t, r: weights[r], lambda t, r: targets[r], ["a", "b"])


def test_a_room_that_cannot_reach_its_target_leaves_an_error_and_the_heavier_room_gets_less_of_it():
    base = est({"a": 1.0, "b": 1.0}).solve()
    assert base["rooms"]["a"]["rms"] > 0 and base["house_error"] > 0
    heavy_b = est({"a": 1.0, "b": 1.0}).solve({"b": 5.0})
    assert heavy_b["rooms"]["b"]["rms"] < base["rooms"]["b"]["rms"]       # favoured room tracks better
    assert heavy_b["rooms"]["a"]["rms"] >= base["rooms"]["a"]["rms"] - 1e-6   # and the other gives way
    light_b = est({"a": 1.0, "b": 1.0}).solve({"b": 0.2})
    assert light_b["rooms"]["b"]["rms"] > base["rooms"]["b"]["rms"]


def test_the_house_error_uses_the_scheduled_weights_as_its_yardstick():
    e = est({"a": 1.0, "b": 1.0})
    base = e.solve()
    mixed = e.solve({"b": 5.0})
    assert mixed["house_error"] >= base["house_error"] - 1e-6              # nobody beats the plan that optimises the yardstick
    assert abs(base["rooms"]["a"]["allowed"] - 1.0) < 1e-9


def test_warm_enough_rooms_stay_inside_the_band_and_need_no_heat():
    r = est({"a": 1.0, "b": 1.0}, targets={"a": 40.0, "b": 40.0}, temps=(40.5, 40.5)).solve()
    assert r["effort"]["u"] < 0.05 and r["house_error"] < 0.6


def test_calibration_scales_up_an_optimistic_estimate_and_caps_nothing_below_zero():
    pairs = {"rooms": [("a", p, 1.5 * p + 0.1) for p in (0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9)],
             "house": [(p, 1.4 * p) for p in (0.5, 0.8, 1.0, 1.2)]}
    cal = balance.calibrate(pairs)
    assert cal["house_scale"] > 1.3 and cal["rooms"]["a"]["a"] > 1.0
    res = est({"a": 1.0, "b": 1.0}).solve()
    out = balance.calibrated(res, cal)
    assert out["house_error"] > res["house_error"] and out["rooms"]["a"]["bound"] == res["rooms"]["a"]["rms"]
    plain = balance.calibrated(res, None)
    assert plain["house_error"] == res["house_error"] and plain["rooms"]["a"]["bound"] == plain["rooms"]["a"]["rms"]


def test_blocks_split_the_window_at_the_cuts():
    e = est({"a": 1.0, "b": 1.0}, hours=6)
    res = e.solve()
    blocks = balance.blocks_of(res, e.p, [2.0, 4.0])
    assert [(b["from_h"], b["to_h"]) for b in blocks] == [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0)]
    assert all(b["house_error"] is not None for b in blocks)
