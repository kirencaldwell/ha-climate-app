"""Can the three units bring the house to the temperatures we want? Questions answered on the fitted physics model.

    ~/.local/share/room-climate-watch/analysis-venv/bin/python tools/controllability.py

1. Steady state: for an outdoor temperature, the best the units can do together (each unit's effort 0..1, one mode for all,
   as the shared compressor requires): which temperatures can be reached, and which targets conflict.
2. Moving one room: the effort (RMS over a few hours, as a share of full output) needed to change one room's temperature
   by 1 F while holding the others, from the controllability Gramian of the linearised model. Above ~1 it can't be done
   in that time at any effort the units have.
Rooms and gains are the live model's (mirrored from the Green). Sun and mass states are left out, so read it as the plain
"hardware authority" picture.
"""
import json, os, sys
import numpy as np
from scipy.linalg import expm
from scipy.optimize import lsq_linear

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))
import model as hm  # noqa: E402

m = hm.HouseModel.from_dict(json.load(open(os.path.expanduser("~/.local/share/room-climate-watch/ha/room_climate_model.json"))))
R = list(m.rooms)
U = list(m.units)
n, k = len(R), len(U)
idx = {r: i for i, r in enumerate(R)}
cfg = json.load(open(os.path.expanduser("~/.local/share/room-climate-watch/ha/.storage/room_climate")))
cfg = cfg.get("data", cfg)
own = {r: next((d.get("unit") for d in cfg["rooms"] if d["id"] == r), None) for r in R}  # the unit that really serves each room
ZONE = {}
for r in R:
    ZONE.setdefault(own[r], []).append(r)


def matrices(leak: bool = True):
    A = np.zeros((n, n))
    for r in R:
        i = idx[r]
        rm = m.rooms[r]
        A[i, i] -= rm.loss
        for j, c in rm.coupling.items():
            if j in idx:
                A[i, i] -= c
                A[i, idx[j]] += c
    B = np.zeros((n, k))  # F/h per unit of output (heating)
    for r in R:
        for u, c in m.rooms[r].heat.items():
            B[idx[r], U.index(u)] += c
        if leak:  # the room's idle unit picks up heat while the others run (valid while its own unit is idle)
            for u, c in m.rooms[r].leak.items():
                if abs(c) < 0.5:
                    continue  # the fit lists every unit; only a real leak counts
                for v in U:
                    if v != u:
                        B[idx[r], U.index(v)] += c
    return A, B


def steady(outdoor, target, use_own_when_leak=True):
    """Best achievable temperatures (least squares to `target`) with the units' outputs in 0..1, heat mode."""
    out = {}
    for label, leak_on in (("B3 unit idle (leak on)", True), ("no leak (any unit may run)", False)):
        A, B = matrices(leak_on)
        # the leak applies only while the room's own unit is idle: force that unit's output to 0 for the leak case
        lo = np.zeros(k)
        hi = np.ones(k)
        if leak_on:
            for r in R:
                for u, c in m.rooms[r].leak.items():
                    if abs(c) >= 0.5:
                        hi[U.index(u)] = 1e-6  # the leak branch: that unit idle
        d = np.array([m.rooms[r].loss * outdoor + m.rooms[r].bias for r in R])
        # 0 = A T + d + B y  ->  T = -A^-1 (d + B y)
        Ainv = np.linalg.inv(A)
        M = -Ainv @ B
        c0 = -Ainv @ d
        controlled = [i for i, r in enumerate(R) if own[r]]
        res = lsq_linear(M[controlled], np.array([target[R[i]] for i in controlled]) - c0[controlled], bounds=(lo, hi))
        y = res.x
        out[label] = (c0 + M @ y, y)
    return out


ZONE = {}
for r in R:
    ZONE.setdefault(own[r], []).append(r)
print(f"{n} rooms, {k} units: " + ", ".join(f"{u} serves {', '.join(ZONE.get(u, []))}" for u in U))
print("fitted heating gain of each unit on each room (F/h at full output; the fit lets every unit touch every room):")
_A, _B = matrices(False)
for r in R:
    print(f"  {r:16s}" + "".join(f"{_B[idx[r], j]:7.1f}" for j in range(k)) + f"   (served by {own[r]})")
print(" " * 18 + "".join(f"{u[:6]:>7s}" for u in U))
print("rooms with no unit of their own: " + ", ".join(r for r in R if not own[r]) + "\n")

for outdoor in (45.0, 55.0):
    target = {r: 67.0 for r in R}
    print(f"=== STEADY STATE, outdoor {outdoor:.0f} F, heat mode, every room asked for 67 F ===")
    res = steady(outdoor, target)
    for label, (T, y) in res.items():
        print(f"  {label}: unit outputs " + ", ".join(f"{u} {v:.2f}" for u, v in zip(U, y)))
        print("    reachable temperatures: " + "  ".join(f"{r.split('_')[0][:5]} {T[idx[r]]:.1f}" for r in R))
    print()

# --- moving one room ---
A, B = matrices(leak=False)
print("=== MOVING ONE ROOM BY 1 F, holding the others, in T hours (RMS effort as a share of full output; >1 = cannot be done) ===")
Ts = (2.0, 6.0)
W = {}
for T in Ts:
    ts = np.linspace(0, T, 400)
    Wc = sum(expm(A * t) @ B @ B.T @ expm(A.T * t) for t in ts) * (ts[1] - ts[0])
    W[T] = Wc
print(f"  controllability matrix rank: {np.linalg.matrix_rank(np.hstack([np.linalg.matrix_power(A, p) @ B for p in range(n)]), tol=1e-6)} of {n} (the units' reach through coupling)")
print(f"  {'change wanted':44s}" + "".join(f"  in {T:g} h" for T in Ts))
cases = {}
for r in R:
    d = np.zeros(n)
    d[idx[r]] = 1.0
    cases[f"{r} +1 F, all others unchanged"] = d
for a, b in (("kitchen", "living_room"), ("kitchen", "bedroom_1"), ("bedroom_3", "primary_bedroom")):
    if a in idx and b in idx:
        d = np.zeros(n)
        d[idx[a]], d[idx[b]] = 1.0, -1.0
        cases[f"{a} +1 F and {b} -1 F (a split)"] = d
d = np.ones(n)
cases["every room +1 F together"] = d
for name, d in cases.items():
    row = ""
    for T in Ts:
        try:
            e = float(d @ np.linalg.solve(W[T] + 1e-9 * np.eye(n), d))
            row += f"  {np.sqrt(max(e, 0) / T):7.2f}"
        except np.linalg.LinAlgError:
            row += "      inf"
    print(f"  {name:44s}{row}")
