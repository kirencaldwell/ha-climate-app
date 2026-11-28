"""The trade-off between rooms: minimise a weighted whole-house tracking error and see which rooms pay for which.

    ~/.local/share/room-climate-watch/analysis-venv/bin/python tools/tradeoff.py [--outdoor 45]

Steady state on the fitted model (heat mode, units' outputs 0..1; sun and mass left out). The objective is
    J = sum_i  w_i * (T_i - target_i)^2
over the rooms that have a unit. Sweeping Bedroom 3's weight against the main floor's traces the frontier: the main-floor
error you accept for each improvement in Bedroom 3. Bedroom 3's leak (heat picked up while its unit idles and the others
run) is modelled as in tools/controllability.py.
"""
import argparse, json, os, sys
import numpy as np
from scipy.optimize import lsq_linear

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))
import model as hm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--outdoor", type=float, default=45.0)
a = ap.parse_args()
base = os.path.expanduser("~/.local/share/room-climate-watch/ha")
m = hm.HouseModel.from_dict(json.load(open(base + "/room_climate_model.json")))
cfg = json.load(open(base + "/.storage/room_climate"))
cfg = cfg.get("data", cfg)
R, U = list(m.rooms), list(m.units)
n, k = len(R), len(U)
idx = {r: i for i, r in enumerate(R)}
own = {r: next((d.get("unit") for d in cfg["rooms"] if d["id"] == r), None) for r in R}
MAIN = [r for r in ("kitchen", "living_room", "dining_area", "bedroom_1", "bedroom_2") if r in idx]


def system(leak_on):
    A = np.zeros((n, n))
    B = np.zeros((n, k))
    for r in R:
        i, rm = idx[r], m.rooms[r]
        A[i, i] -= rm.loss
        for j, c in rm.coupling.items():
            if j in idx:
                A[i, i] -= c
                A[i, idx[j]] += c
        for u, c in rm.heat.items():
            B[i, U.index(u)] += c
        if leak_on:
            for u, c in rm.leak.items():
                if abs(c) >= 0.5:
                    for v in U:
                        if v != u:
                            B[i, U.index(v)] += c
    return A, B


def solve(weights, target, outdoor, b3_unit_idle):
    A, B = system(b3_unit_idle)
    d = np.array([m.rooms[r].loss * outdoor + m.rooms[r].bias for r in R])
    Ainv = np.linalg.inv(A)
    M, c0 = -Ainv @ B, -Ainv @ d
    hi = np.ones(k)
    if b3_unit_idle:  # the leak branch needs Bedroom 3's own unit idle
        hi[U.index(own["bedroom_3"])] = 1e-6
    rows = [i for i, r in enumerate(R) if own[r] and weights.get(r, 0) > 0]
    sw = np.sqrt([weights[R[i]] for i in rows])
    res = lsq_linear(M[rows] * sw[:, None], (np.array([target[R[i]] for i in rows]) - c0[rows]) * sw, bounds=(np.zeros(k), hi))
    return c0 + M @ res.x, res.x


target = {r: 67.0 for r in R}
print(f"outdoor {a.outdoor:.0f} F, heat mode, every room with a unit asked for 67 F.  Error = reachable - 67 (F).\n")
print("weights: Bedroom 3 = W, Primary bedroom = 5, each main-floor room = 1   (rooms: " + ", ".join(MAIN) + ")")
print(f"{'W':>6s} {'branch':14s} {'AH':>5s} {'Prim':>5s} {'B3u':>5s} | {'B3':>6s} {'Prim':>6s} | " + " ".join(f"{r[:6]:>6s}" for r in MAIN) + " | main-floor mean |err|")
for W in (0.2, 1, 2, 5, 10, 25, 100):
    weights = {r: 1.0 for r in MAIN}
    weights.update({"primary_bedroom": 5.0, "bedroom_3": W})
    best = None
    for idle in (True, False):  # Bedroom 3's unit idle (leak, can't be cooled) or running (no leak)
        T, y = solve(weights, target, a.outdoor, idle)
        err = {r: T[idx[r]] - 67 for r in R}
        J = sum(weights.get(r, 0) * err[r] ** 2 for r in R if own[r])
        if best is None or J < best[0]:
            best = (J, T, y, idle, err)
    J, T, y, idle, err = best
    print(f"{W:6.1f} {'B3 unit idle' if idle else 'B3 unit runs':14s} {y[0]:5.2f} {y[1]:5.2f} {y[2]:5.2f} | {err['bedroom_3']:+6.1f} {err['primary_bedroom']:+6.1f} | "
          + " ".join(f"{err[r]:+6.1f}" for r in MAIN) + f" | {np.mean([abs(err[r]) for r in MAIN]):.2f}")
