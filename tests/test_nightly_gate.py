"""The nightly promotion rule (tools/nightly_gate.decide) and the log alignment it scores through."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "custom_components", "room_climate"))
import nightly_gate as ng  # noqa: E402


def cell(rmse, bias=0.0, n=40):
    return {"120": {"rmse": rmse, "bias": bias, "n": n}}


def board(cand, champ, nothing):
    return {"candidate": {r: cell(*v) for r, v in cand.items()}, "champion": {r: cell(*v) for r, v in champ.items()},
            "nothing": {r: cell(v) for r, v in nothing.items()}}


SIGNS_OK = {"checks": 100, "violations": 0, "rate": 0.0, "examples": []}
REP = {"starts_total": 8, "short_runs": {"a": 0}, "comfort_rms_F": 0.9, "unserved_p10_h": 1.0, "plan_failures": 0}


def test_passes_when_no_room_is_worse_and_everything_checks_out():
    b = board({"bed": (0.80,), "kit": (0.60,)}, {"bed": (0.82,), "kit": (0.60,)}, {"bed": 1.4, "kit": 1.2})
    ok, fails, _ = ng.decide(b, SIGNS_OK, {"candidate": dict(REP), "champion": dict(REP)})
    assert ok, fails


def test_one_room_worse_fails_even_if_the_average_is_better():
    b = board({"bed": (1.20,), "kit": (0.30,)}, {"bed": (1.00,), "kit": (0.70,)}, {"bed": 1.4, "kit": 1.2})
    ok, fails, _ = ng.decide(b, SIGNS_OK, None)
    assert not ok and any("bed" in f for f in fails)


def test_worse_than_nothing_changes_fails():
    b = board({"bed": (1.50,)}, {"bed": (1.50,)}, {"bed": 1.48})
    ok, fails, _ = ng.decide(b, SIGNS_OK, None)
    assert not ok and any("nothing-changes" in f for f in fails)


def test_a_wrong_what_if_sign_fails():
    b = board({"bed": (0.8,)}, {"bed": (0.8,)}, {"bed": 1.4})
    ok, fails, _ = ng.decide(b, {"checks": 100, "violations": 1, "rate": 0.01, "examples": ["x"]}, None)
    assert not ok and any("what-if" in f for f in fails)


def test_more_compressor_starts_in_replay_fails():
    b = board({"bed": (0.8,)}, {"bed": (0.8,)}, {"bed": 1.4})
    more = dict(REP, starts_total=10)
    ok, fails, _ = ng.decide(b, SIGNS_OK, {"candidate": more, "champion": dict(REP)})
    assert not ok and any("starts" in f for f in fails)


def test_a_candidate_that_failed_to_predict_fails():
    b = board({"bed": (0.8,)}, {"bed": (0.8,)}, {"bed": 1.4})
    b["_failures"] = {"candidate": {"n": 3, "last": "IndexError"}}
    ok, fails, _ = ng.decide(b, SIGNS_OK, None)
    assert not ok


def test_align_puts_a_missing_room_as_nan_and_fills_unit_readings():
    import numpy as np
    import learned_house as lh
    L = lh.Log.__new__(lh.Log)
    L.n, L.rooms, L.units = 3, ["a", "c"], ["u"]
    L.T = np.array([[60.0, 62.0, np.nan], [61.0, 63.0, 70.0], [62.0, 64.0, 71.0]])
    A = lh.align(L, ["a", "b", "c"], ["u"])
    assert A.rooms == ["a", "b", "c"] and np.isnan(A.T[0, 1]) and A.T[0, 2] == 62.0
    assert A.T[0, 3] == 61.0          # unit reading missing -> mean of the rooms
    assert L.rooms == ["a", "c"]       # the original log is untouched
