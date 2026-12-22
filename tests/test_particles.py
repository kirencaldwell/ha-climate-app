"""Planning over plausible houses: sampling, the disturbance filter, the scenario source, the planner wiring.
Run: python3 tests/test_particles.py"""
import os
import random
import sys
from datetime import datetime, timedelta

HERE = os.path.dirname(__file__)
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
import coupled  # noqa: E402
import core  # noqa: E402
import model as hm  # noqa: E402
import mpc  # noqa: E402
import particles as pf  # noqa: E402


def _with_uncertainty(m, rel=0.2):
    """A model whose rooms each carry a made-up uncertainty: every nonzero parameter +-rel (independent), bias +-0.2."""
    unc = {}
    for rid, r in m.rooms.items():
        names, th = [], []
        for nm in ("loss", "solar", "bias", "mass") + tuple(f"h:{u}" for u in r.heat) + tuple(f"l:{u}" for u in r.leak):
            v = pf._get(r, nm)
            if nm == "bias" or v > 0:
                names.append(nm); th.append(v)
        sd = [0.2 if n == "bias" else rel * t for n, t in zip(names, th)]
        unc[rid] = {"names": names, "theta": th, "cov": [[sd[i] ** 2 if i == j else 0.0 for j in range(len(names))]
                                                         for i in range(len(names))], "s2": 0.1, "n": 1000}
    m.meta = dict(m.meta or {}, uncertainty=unc)
    return m


def test_sample_keeps_the_fit_at_the_middle_and_signs_and_zeros():
    m = _with_uncertainty(coupled.the_house(), rel=0.5)
    rng = random.Random(3)
    xs = [hm.sample(m, rng, 4.0) for _ in range(400)]   # widened: a log spread of 1 (the cap) on every parameter
    r0 = m.rooms["bedroom_3"]
    u = next(iter(r0.heat))
    vals = sorted(x.rooms["bedroom_3"].heat[u] for x in xs)
    med = vals[len(vals) // 2]
    assert abs(med - r0.heat[u]) < 0.15 * r0.heat[u], (med, r0.heat[u])   # median = the fit (no push from clipping)
    assert min(vals) > 0
    for x in xs[:20]:   # parameters the fit has at 0 stay 0; the model itself is untouched
        for rid, r in m.rooms.items():
            for v, c in r.coupling.items():
                if c == 0:
                    assert x.rooms[rid].coupling[v] == 0
    assert m.rooms["bedroom_3"].heat[u] == r0.heat[u]


def test_inflate_per_room_and_no_uncertainty_no_change():
    m = _with_uncertainty(coupled.the_house())
    x = hm.sample(m, random.Random(1), {"bedroom_3": 1.0})   # other rooms: factor 1 too
    assert any(x.rooms[r].loss != m.rooms[r].loss for r in m.rooms)
    m2 = coupled.the_house()
    y = hm.sample(m2, random.Random(1), 3000.0)   # no fitted uncertainty: the same house
    assert all(y.rooms[r].loss == m2.rooms[r].loss for r in m2.rooms)


def test_disturbance_filter_finds_a_hidden_heat_source():
    """A steady +2 F/h nobody modelled in Bedroom 3 (a closed door, a person): the filter's estimate goes there, the other
    rooms' stay near 0."""
    m = coupled.the_house()
    start = datetime(2026, 10, 16, 12)
    w = coupled.Weather(start, 2, mean=50, seed=2)
    sim = coupled.CoupledSim(m, start, w, seed=2, noise=0.0)
    sim.dist = {"bedroom_3": (1e9, 1e-9, 2.0, 2.0)}   # a constant +2 F/h
    slow = {r: pf.Dist(tau=8.0, sigma=2.0, r=0.1) for r in m.rooms}   # a disturbance that persists (as this one does)
    src = pf.ScenarioSource(_with_uncertainty(coupled.the_house()), k=4, inflate=1.0, dists=slow, seed=0)
    for _ in range(240):
        src.observe(sim.now, {r: sim.temps[r] for r in m.rooms}, dict(sim.mode), dict(sim.sp), dict(sim.running),
                    dict(sim.fan), w.outdoor(sim.now), w.sun(sim.now))
        sim.advance(1)
    s = src.summary()
    assert 1.2 < s["bedroom_3"]["d"] < 2.8, s["bedroom_3"]
    assert all(abs(v["d"]) < 0.6 for r, v in s.items() if r != "bedroom_3"), s
    sc = src.scenarios()
    assert len(sc) == 4 and all(abs(offs["bedroom_3"] - 2.0) < 2.0 for _, offs, _ in sc)


def test_planner_plans_over_scenarios_when_the_setting_is_on():
    m = _with_uncertainty(coupled.the_house())
    rooms, units = coupled.rooms_units_from_config(
        {"rooms": [{"id": r, "unit": u, "priority": 3, "default_temp": 67} for r, u in (
            ("kitchen", "air_handler"), ("primary_bedroom", "minisplit_1"), ("bedroom_3", "minisplit_2"))],
         "units": [{"id": u} for u in m.units]}, m)
    start = datetime(2026, 10, 16, 3)
    w = coupled.Weather(start, 2, mean=50, seed=5)
    sh = mpc.ShadowPlanner()
    sh.set_model(m)
    temps = {r: 65.0 for r in m.rooms}
    actual = {u.id: {"mode": "heat", "setpoint": 66.0, "running": False, "fan": "auto", "temp": 65.0} for u in units}
    for k in range(3):
        sh.observe(start + timedelta(minutes=k), temps, actual, 50.0, 0.0)
    for on in (0, 3):
        s = core.Settings(scenarios=on, model_planner="joint")
        sh.next_plan = sh.next_joint = None
        sh.run(start + timedelta(minutes=5), rooms, units, temps, actual, w.outdoor, w.sun, s)
        st = sh.to_state() if hasattr(sh, "to_state") else {}
        assert sh.jerror is None and sh.scen_error is None, (sh.jerror, sh.scen_error)
        assert (sh.scen is not None) == bool(on)
        if on:
            assert sh.scen.k == 3


if __name__ == "__main__":
    import traceback
    fns = [f for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    bad = 0
    for f in fns:
        try:
            f()
            print("ok  ", f.__name__)
        except Exception:
            bad += 1
            print("FAIL", f.__name__)
            traceback.print_exc()
    print(f"{len(fns) - bad} passed, {bad} failed")
    sys.exit(1 if bad else 0)
