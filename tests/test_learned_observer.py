"""The learned model's shadow observer (custom_components/room_climate/learned_observer.py)."""
import os
import sys
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "custom_components", "room_climate"))
import learned_observer as lo  # noqa: E402


class Fake:
    """A one-room, one-unit 'learned model': the unit (heat, running) adds 0.2 F per 15 min, nothing else changes."""
    rooms, units, nb = ["bed"], ["u"], 8

    def rollout(self, T0, T15, T30, past, since, running, minute, plan, outdoor, sun, steps=None, wx=None):
        out, t = [], T0[0]
        for s in range(steps):
            t += 0.2 if plan[s][0][0] == 0 else 0.0
            out.append([t, T0[1]])
        return out


def state(t):
    return {"T0": [t, 70.0], "T15": [t, 70.0], "T30": [t, 70.0], "past_runs": [[1.0]] * 4, "since": [240.0], "running": [1.0],
            "minute": 0, "outdoor": [40.0] * 8, "sun": [0.0] * 8}


def run(gain, drift=0.0, days=3):
    """The real room warms `gain` times what the model says, plus `drift` per 15 min."""
    ob, m = lo.LearnedObserver(), Fake()
    t0 = datetime(2026, 12, 1)
    now, temp = t0, 65.0
    on = lambda t: (int((t - t0).total_seconds() // 900) // 3) % 2 == 0     # the unit runs 45 min, rests 45 min
    plan = lambda t, n: [[((0 if on(t + timedelta(minutes=15 * b)) else 4), 70.0, 1.0)] for b in range(n)]
    for _ in range(int(days * 96)):
        ob.tick(now, m, state(temp), plan, {"bed": temp})
        temp += (0.2 * gain if on(now) else 0.0) + drift
        now += timedelta(minutes=15)
    return ob


def test_learns_a_unit_gain_correction():
    ob = run(1.5)
    a = ob.theta("bed")[0]
    assert 0.3 < a < 0.7, a            # x1.5 -> a = 0.5


def test_corrections_stay_inside_their_bounds():
    ob = run(4.0)
    th = ob.theta("bed")
    assert th[0] <= lo.A_HI + 1e-12 and abs(th[1]) <= lo.D_LIM + 1e-12


def test_says_nothing_before_a_day_of_data():
    ob = run(1.5, days=0.5)
    assert ob.theta("bed") == [0.0, 0.0]


def test_scores_itself_and_says_whether_it_would_help():
    ob = run(1.5, days=4)
    v = ob.verdict()
    assert v["pairs"] >= lo.MIN_SCORES and v["rmse_corrected"] < v["rmse_raw"]
    assert v["verdict"] == "would help"


def test_state_round_trip():
    ob = run(1.5)
    ob2 = lo.LearnedObserver(); ob2.load_state(ob.to_state())
    assert ob2.theta("bed") == ob.theta("bed")


def test_a_failure_never_raises():
    class Broken(Fake):
        def rollout(self, *a, **k):
            raise RuntimeError("boom")
    ob = lo.LearnedObserver()
    ob.tick(datetime(2026, 12, 1), Broken(), state(65.0), lambda t, n: [[(0, 70.0, 1.0)]] * n, {"bed": 65.0})
    ob.tick(datetime(2026, 12, 1, 0, 15), Broken(), state(65.0), lambda t, n: [[(0, 70.0, 1.0)]] * n, {"bed": 65.0})
    assert ob.error and "boom" in ob.error
