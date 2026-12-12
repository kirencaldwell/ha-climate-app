"""The learned house model (custom_components/room_climate/learned.py): the clock-free hybrid design and the old one."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "custom_components", "room_climate"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import learned  # noqa: E402

LEAF = {"base": 0.0, "trees": []}
NB, ROOMS, UNITS = 2, ["bed"], ["u"]
NT = 2                                   # bed, unit:u
B0 = NT + 5 + NT                         # where the heating run fractions start


def hybrid(run_c=1.0, gap_c=0.5):
    unit = {"base": 1.0, "trees": []}    # runs all the time when it is in a mode
    lin = [[{"i": [B0, B0 + 2 * NB], "c": [run_c, gap_c], "b": -0.1}, {"i": [], "c": [], "b": 0.0}] for _ in range(NB)]
    return {"rooms": ROOMS, "units": UNITS, "blocks": NB, "unit_models": [unit], "room_trees": [LEAF] * NB, "linear": lin}


def roll(m, mode, sp, minute=360, T=(64.0, 64.0)):
    T = list(T)
    return m.rollout(T, T, T, [[0.0]] * 4, [240.0], [0.0], minute, [[(mode, sp, 1.0)]] * NB, [40.0] * NB, [0.0] * NB)


def test_hybrid_heating_warms_by_run_time_and_by_how_hard_the_unit_works():
    m = learned.LearnedHouse(hybrid())
    assert abs(roll(m, 4, None)[0][0] - 63.9) < 1e-9              # off: only the intercept
    assert abs(roll(m, 0, 66.0)[0][0] - (64 - 0.1 + 1 + 0.5 * 2)) < 1e-9
    assert abs(roll(m, 0, 80.0)[0][0] - (64 - 0.1 + 1 + 0.5 * learned.GAP_MAX)) < 1e-9   # asking for more is capped
    assert abs(roll(m, 0, 60.0)[0][0] - (64 - 0.1 + 1)) < 1e-9     # a setpoint under its reading asks for nothing


def test_hybrid_has_no_clock():
    m = learned.LearnedHouse(hybrid())
    assert roll(m, 0, 68.0, minute=0) == roll(m, 0, 68.0, minute=360) == roll(m, 0, 68.0, minute=720)


def test_a_missing_room_stays_missing():
    p = roll(learned.LearnedHouse(hybrid()), 0, 68.0, T=(float("nan"), 64.0))
    assert p[-1][0] != p[-1][0] and p[-1][1] == 64.0


def test_old_files_still_load_and_an_old_reader_refuses_the_new_one():
    d = hybrid(); assert "room_models" not in d                    # what the code before the hybrid looks for
    old = {k: v for k, v in d.items() if k not in ("linear", "room_trees")}; old["room_models"] = [LEAF] * NB
    assert roll(learned.LearnedHouse(old), 0, 68.0)[-1][0] == 64.0


def test_nightly_check_refuses_a_model_that_thinks_the_heater_does_little():
    from ml_train_local import starts_ok
    weak = {"minisplit_1": {"room": "primary_bedroom", "starts": 10, "real": 1.6, "learned": 0.7}}
    assert not starts_ok(weak)[0] and "primary_bedroom" in starts_ok(weak)[1]
    assert starts_ok({"minisplit_1": dict(weak["minisplit_1"], learned=1.4)})[0]
    assert starts_ok({"minisplit_1": dict(weak["minisplit_1"], starts=2)})[0]        # too few starts to judge
    assert not starts_ok({"minisplit_1": dict(weak["minisplit_1"], learned=float("nan"))})[0]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
