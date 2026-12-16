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


def test_leak_an_idle_unit_left_in_heat_warms_its_room_while_another_runs_and_off_does_not():
    rooms, units, nb = ["bed"], ["ah", "ms"], 1
    nT = 3; b0 = nT + 5 + nT; n2 = len(units) * nb
    lk_ms = b0 + 4 * n2 + 1                       # heat leak of unit "ms" (after heat, cool, gheat, gcool blocks)
    d = {"rooms": rooms, "units": units, "blocks": nb, "leak": True,
         "unit_models": [{"base": 1.0, "trees": []}, {"base": 0.0, "trees": []}],   # ah runs, ms idles
         "room_trees": [LEAF], "linear": [[{"i": [lk_ms], "c": [2.0], "b": 0.0}] + [{"i": [], "c": [], "b": 0.0}] * 2]}
    m = learned.LearnedHouse(d)
    T = [66.0, 66.0, 66.0]
    def go(ms_mode):
        return m.rollout(T, T, T, [[0.0, 0.0]] * 4, [240.0] * 2, [0.0] * 2, 0, [[(0, 70.0, 1.0), (ms_mode, 60.0, 1.0)]], [40.0], [0.0])[0][0]
    assert abs(go(0) - 68.0) < 1e-9               # ms idle in heat while ah runs: leak 1.0 x 2 F
    assert go(4) == 66.0                          # ms switched fully off: no leak
    d2 = dict(d); d2.pop("leak")                  # a file without the leak never reads it
    assert learned.LearnedHouse(d2).leak is False


def test_leak_features_match_training():
    try:
        import numpy as np
    except ImportError:                           # training needs numpy; the Green's side is tested above without it
        return
    from learned_house import leak_block
    lk = leak_block([0, 0, 4], np.array([1.0, 0.25, 0.0]), np.zeros(3))
    assert abs(lk[0, 0] - 0.0) < 1e-12 and abs(lk[0, 1] - 0.75 * 1.0) < 1e-12 and lk[0, 2] == 0.0
    lk = leak_block([0, 0], np.array([0.3, 0.0]), np.zeros(2))
    assert abs(lk[0, 1] - 0.3) < 1e-12 and abs(lk[0, 0] - 0.7 * 0.0) < 1e-12


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)


# ---- the history window and the plan's weather (wx) ----

def wx_model(coef):
    """hybrid() plus wx: one linear coefficient on the first wx input (block 0: outdoor minus the room)."""
    d = hybrid(run_c=0.0, gap_c=0.0)
    first = NT + 5 + NT + 4 * NB          # onehot, own stats, neighbours, run and gap blocks
    for h in d["linear"]:
        h[0] = {"i": [first], "c": [coef], "b": 0.0}
    d["wx"] = {"lags": [15, 30, 60, 90, 120, 180, 240, 300, 360], "hours": 6, "sun": ["h", "e", "s", "w"]}
    return d


def wx_state(out=40.0, lag_temp=63.0):
    lags = {str(g): [lag_temp, lag_temp] for g in (15, 30, 60, 90, 120, 180, 240, 300, 360)}
    hours = [{"heat": [0.5], "cool": [0.0], "power": [800.0], "freq": [40.0], "out": 41.0, "sun": [0.1, 0.0, 0.1, 0.0]}] * 6
    plan = [{"out": out, "sun": [0.2, 0.0, 0.2, 0.0]}] * NB
    return {"lags": lags, "hours": hours, "plan": plan}


def test_wx_model_reads_the_plans_outdoor_per_block():
    m = learned.LearnedHouse(wx_model(0.1))
    T = [64.0, 64.0]
    p = m.rollout(T, T, T, [[0.0]] * 4, [240.0], [0.0], 360, [[(4, None, 1.0)]] * NB, [40.0] * NB, [0.0] * NB, wx=wx_state(out=40.0))
    assert abs(p[0][0] - (64.0 + 0.1 * (40.0 - 64.0))) < 1e-9


def test_wx_model_without_its_inputs_refuses():
    m = learned.LearnedHouse(wx_model(0.1))
    T = [64.0, 64.0]
    try:
        m.rollout(T, T, T, [[0.0]] * 4, [240.0], [0.0], 360, [[(4, None, 1.0)]] * NB, [40.0] * NB, [0.0] * NB)
    except ValueError:
        return
    raise AssertionError("a wx model must not predict without its history and weather")


def test_wx_inputs_have_the_training_layout_and_missing_values_are_zero():
    m = learned.LearnedHouse(wx_model(0.0))
    st = wx_state()
    st["lags"]["15"] = [None, None]                     # a buffer that doesn't reach back: 0, as training's nan_to_num
    x = m.wx_x(st, [64.0, 64.0], 0, 0)
    nu = 1
    assert len(x) == NB * 5 + 9 + 2 * NT + 6 * (4 * nu + 1 + 4)
    assert x[0] == 40.0 - 64.0 and x[5] == 0.0            # block 0 outdoor; block 1 after the horizon: zeros
    assert x[NB * 5] == 0.0 and x[NB * 5 + 1] == 1.0     # lag 15 missing -> 0; lag 30: 64 - 63
    h0 = NB * 5 + 9 + 2 * NT
    assert x[h0:h0 + 4] == [0.5, 0.0, 0.8, 0.4]          # heat, cool, power kW, frequency / 100
    assert x[h0 + 4] == 41.0 - 64.0


def test_wx_training_and_live_inputs_agree():
    """tools/learned_house.wx_feats (training, from the log) and learned.wx_x (live, from wx_state) build the same vector."""
    import numpy as np
    import learned_house as lh
    n, nr, nu = 800, 1, 1
    L = lh.Log.__new__(lh.Log)
    L.rooms, L.units = ["bed"], ["u"]
    rng = np.random.default_rng(1)
    L.T = 64 + rng.normal(0, 0.5, (n, nr + nu)); L.out = 40 + rng.normal(0, 1, n)
    L.S = np.abs(rng.normal(0, 0.2, (n, 4))); L.runH = (rng.random((n, nu)) > 0.5).astype(float); L.runC = np.zeros((n, nu))
    L.P = 500 + rng.normal(0, 50, (n, nu)); L.F = 30 + rng.normal(0, 3, (n, nu))
    i, k, hb = 600, 0, 3
    want = lh.wx_feats(L, i, k, hb)
    d = wx_model(0.0); d["blocks"] = lh.NB
    d["linear"] = [d["linear"][0]] * lh.NB; d["room_trees"] = [LEAF] * lh.NB
    m = learned.LearnedHouse(d)
    got = m.wx_x(lh.wx_state(L, i), list(L.T[i]), k, hb)
    assert len(got) == len(want)
    assert max(abs(a - b) for a, b in zip(got, want)) < 1e-9
