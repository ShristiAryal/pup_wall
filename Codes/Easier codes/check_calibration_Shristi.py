
import sys
import time
from pathlib import Path
import numpy as np


current_dir = Path(__file__).resolve().parent
if (current_dir / "model_builder.py").exists():
    codes_dir = current_dir
else:
    codes_dir = current_dir.parent
sys.path.insert(0, str(codes_dir))

import model_builder as mb
import blind_predict as bp

mb.QUIET_SOLVER = True


original_load_params = bp.load_params
original_try_step = mb._try_step


def use_parameters(changes):
    """Make the next model build use the frozen parameters with some changed.

    changes: dict such as {"damage2": 0.0} (a new value) or {"c": "x0.8"} (a factor).
    """
    def load_params_changed(*args, **kwargs):
        params = original_load_params(*args, **kwargs)
        for name, value in changes.items():
            if isinstance(value, str) and value.startswith("x"):
                params[name] = params[name] * float(value[1:])
            else:
                params[name] = float(value)
        return params
    bp.load_params = load_params_changed


def use_max_halvings(n):
    """Let a failed step be halved up to n times (the code's default is 12)."""
    def try_step(step_mm, lever, depth=0, max_depth=n, log=None):
        return original_try_step(step_mm, lever, depth, n, log)
    mb._try_step = try_step


def restore():
    bp.load_params = original_load_params
    mb._try_step = original_try_step


# ---------------------------------------------------------------------------
# Part 1: the calibration protocol at several damage values
# ---------------------------------------------------------------------------
PROTOCOLS = {
    "two cycles": [+0.36, -0.36, +0.36, -0.36],          # the calibration protocol
    "stepped": [+0.1, -0.1, +0.2, -0.2, +0.3, -0.3, +0.36, -0.36],
}
LAWS = {"hybrid": "B", "single spring": "A"}


def run_calibration(damage1, damage2, halvings, law="hybrid", protocol="two cycles",
                    full_reach=False):
    use_parameters({"damage1": damage1, "damage2": damage2})
    use_max_halvings(halvings)
    start = time.time()

    mesh, handles = bp.build_calibrated("PUP2", shear_law=LAWS[law])
    peaks = PROTOCOLS[protocol]
    # reach_frac as in the decision log: 1.0 for the hybrid, the default (0.5)
    # for the single-spring law (Decision 012)
    # (full_reach=True: 1.0 for both laws, for the like-for-like comparison)
    if law == "hybrid" or full_reach:
        drift, shear, status, log = mb.cyclic(mesh, handles, peaks,
                                              dstep=0.05, reach_frac=1.0)
    else:
        drift, shear, status, log = mb.cyclic(mesh, handles, peaks, dstep=0.05)
    restore()

    shear = np.asarray(shear)
    v_plus = shear.max()
    v_minus = shear.min()
    asymmetry = 100.0 * (v_plus / abs(v_minus) - 1.0)
    prefix = "" if (law, protocol) == ("hybrid", "two cycles") else f"{law}, {protocol}, "
    if full_reach:
        prefix = f"{law:13s}, {protocol:10s}, reach 1.0, "
    print(f"{prefix}damage1 {damage1:.3f}, damage2 {damage2:.3f}, {halvings:2d} halvings: "
          f"{status}; V+ {v_plus:.3f} kN, V- {v_minus:.3f} kN, "
          f"asymmetry {asymmetry:+.2f}%  ({time.time() - start:.0f} s)", flush=True)


def part_calibration():
    print("Part 1: PUP2 calibration protocol, four half-cycles to +-0.36%")
    cases = [
        (0.035, 0.035, 12),   # the frozen configuration
        (0.035, 0.0, 12),     # damage2 switched off: the peaks should not change
        (0.020, 0.020, 12),
        (0.015, 0.015, 12),
        (0.010, 0.010, 12),
        (0.010, 0.010, 8),    # with the 8 halvings used before the revision
    ]
    for damage1, damage2, halvings in cases:
        run_calibration(damage1, damage2, halvings)


# ---------------------------------------------------------------------------
# Part 2: parameter probe on the PUP2 pushover
# ---------------------------------------------------------------------------
def pushover_peak(changes):
    use_parameters(changes)
    mesh, handles = bp.build_calibrated("PUP2", shear_law="B")
    restore()

    ops = mb.ops
    lever = handles["lever"]
    beam_nodes = []
    for col in range(mb.N_COLS + 1):
        beam_nodes.append(mb.tag(12, col, 0, 1))

    # Reference horizontal load on the lever node, then push in 0.05 mm steps
    ops.timeSeries("Linear", 2)
    ops.pattern("Plain", 2, 2)
    ops.load(lever, 1.0, 0.0)

    base_shears = []
    while mb._try_step(0.05, lever):
        disp_sum = 0.0
        for node in beam_nodes:
            disp_sum += ops.nodeDisp(node, 1)
        drift = 100.0 * (disp_sum / len(beam_nodes)) / mb.H_EXP

        ops.reactions()
        reaction_sum = 0.0
        for node in mesh.foundation_nodes.values():
            reaction_sum += ops.nodeReaction(node)[0]
        base_shears.append(-reaction_sum / 1e3)

        if drift >= 0.6:
            break
    return max(base_shears)


def part_probe():
    print("Part 2: PUP2 pushover peak with one bed-joint parameter changed")
    cases = [
        ("frozen configuration", {}),
        ("c x 0.8", {"c": "x0.8"}),
        ("mu_res = 0.80", {"mu_res": 0.80}),
        ("f_t = 0.02 MPa", {"f_t_joint": 0.02}),
        ("f_t = 0.28 MPa", {"f_t_joint": 0.28}),
        ("c and G_fII x 0.6", {"c": "x0.6", "G_fII": "x0.6"}),
    ]
    for label, changes in cases:
        print(f"  {label:22s} peak {pushover_peak(changes):.2f} kN", flush=True)


# ---------------------------------------------------------------------------
# Part 3: both shear laws on the same protocols (Decision 026)
# ---------------------------------------------------------------------------
def part_laws():
    print("Part 3: single-spring and hybrid laws on the same protocols")
    cases = [
        ("single spring", "two cycles", 0.035, 0.035, 12),
        ("single spring", "two cycles", 0.035, 0.035, 8),
        ("single spring", "two cycles", 0.035, 0.035, 6),   # the limit in July
        ("single spring", "stepped", 0.020, 0.0, 12),       # Decision 011's 12.1%
        ("hybrid", "stepped", 0.035, 0.035, 12),
    ]
    for law, protocol, damage1, damage2, halvings in cases:
        run_calibration(damage1, damage2, halvings, law=law, protocol=protocol)


# ---------------------------------------------------------------------------
# Part 4: like-for-like, same damage values and reach_frac 1.0 for both laws
# ---------------------------------------------------------------------------
def part_pairs():
    print("Part 4: both laws at the same damage values, reach_frac 1.0")
    for protocol, damage1, damage2 in [("two cycles", 0.035, 0.035),
                                       ("stepped", 0.035, 0.035),
                                       ("stepped", 0.020, 0.0)]:
        for law in ("hybrid", "single spring"):
            run_calibration(damage1, damage2, 12, law=law, protocol=protocol,
                            full_reach=True)


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    if part in ("all", "calib"):
        part_calibration()
    if part in ("all", "probe"):
        part_probe()
    if part in ("all", "laws"):
        part_laws()
    if part == "pairs":
        part_pairs()
