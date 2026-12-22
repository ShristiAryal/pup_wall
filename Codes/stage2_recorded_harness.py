
import argparse
from pathlib import Path

import numpy as np

import model_builder as mb
from interface_laws import load_params
from recorded_protocol import load_recorded_protocol

# The full 33-peak protocol is ~11.5% total drift travel; even at baseline
# dstep=0.05 that is ~5200 accepted steps, and finer dstep or bisection needs
# more. The Day-1/baseline stall at +0.091% is genuine non-convergence, NOT a
# budget cutoff (it dies far below any step ceiling) — but a real full-protocol
# pass needs the ceiling raised so "MAX_STEPS reached" can't masquerade as a
# carry. Raised here in the harness only; model_builder.MAX_STEPS untouched.
mb.MAX_STEPS = 40000

REPO = Path(__file__).resolve().parents[1]
XLS = REPO / "data" / "PUP_force_displ_hystereses_incl_vert_displ.xls"

# 4-peak calibration control (Decision 013 regression guard)
CONTROL_PEAKS = [+0.36, -0.36, +0.36, -0.36]


def significant_peaks(d, thresh=0.02):
    """Reduce the fine LED drift history to its half-cycle envelope peaks.
    A reversal counts only if the swing from the current run's extremum
    exceeds `thresh` (%), which removes measurement micro-reversals."""
    peaks, idxs = [d[0]], [0]
    direction, last_ext, last_i = 0, d[0], 0
    for i in range(1, len(d)):
        if direction == 0:
            if abs(d[i] - last_ext) > thresh:
                direction = np.sign(d[i] - last_ext)
                last_ext, last_i = d[i], i
        else:
            if np.sign(d[i] - d[last_i]) == direction or d[i] == d[last_i]:
                last_ext, last_i = d[i], i
            if (d[i] - last_ext) * direction < -thresh:
                peaks.append(last_ext)
                idxs.append(last_i)
                direction = -direction
                last_ext, last_i = d[i], i
    peaks.append(d[last_i])
    idxs.append(last_i)
    return np.asarray(peaks), np.asarray(idxs)


def recorded_peak_schedule(wall="PUP2", thresh=0.02):
    r = load_recorded_protocol(wall, XLS)
    pk, _ = significant_peaks(r["drift_pct"], thresh)
    if abs(pk[0]) < 0.01:          # drop the tiny leading seed peak
        pk = pk[1:]
    return pk, r


def build_pup2_calibrated(shear_law="B"):
    """Fresh calibrated PUP2 build: stage-1 harvest -> stage-2 rebuild, gravity
    applied, ready to drive. Returns (mesh, handles). Damage read from CSV
    (d1=d2=0.035)."""
    params = load_params()
    K = mb.derive_stiffnesses(params, verbose=False)
    mesh = mb.build_geometry()
    # stage 1
    h1 = mb.build_opensees_model(mesh, params, K, wall="PUP2",
                                 sigma_map=None, shear_law=shear_law)
    mb.apply_gravity(mesh, h1["cfg"])
    sigma_map, _ = mb.harvest_sigma(mesh, h1)
    # stage 2
    h2 = mb.build_opensees_model(mesh, params, K, wall="PUP2",
                                 sigma_map=sigma_map, shear_law=shear_law)
    mb.apply_gravity(mesh, h2["cfg"])
    return mesh, h2


def drive(peaks, dstep=mb.DSTEP, reversal_ramp=mb._REVERSAL_RAMP,
          reach_frac=1.0, shear_law="B", label="", cyclic_fn=None):
    """Fresh build + cyclic drive through `peaks`. Returns dict of results.
    cyclic_fn overrides mb.cyclic (Task-2 fix variants)."""
    mesh, handles = build_pup2_calibrated(shear_law=shear_law)
    fn = cyclic_fn if cyclic_fn is not None else mb.cyclic
    drift, shear, status, log = fn(
        mesh, handles, peaks, dstep=dstep,
        reversal_ramp=reversal_ramp, reach_frac=reach_frac)
    reached = float(np.max(np.abs(drift)))
    Vmax = float(np.max(shear))
    Vmin = float(np.min(shear))
    asym = 100.0 * (Vmax - abs(Vmin)) / abs(Vmin) if Vmin != 0 else float("nan")
    complete = status == "sequence complete"
    print(f"\n[{label}] status: {status}")
    print(f"    reached |drift| = {reached:.3f}%   "
          f"V+ {Vmax:.1f}  V- {Vmin:.1f}  asym {asym:+.2f}%   "
          f"{'COMPLETE' if complete else 'STALLED'}")
    return dict(drift=drift, shear=shear, status=status, log=log,
                reached=reached, Vmax=Vmax, Vmin=Vmin, asym=asym,
                complete=complete)


def drive_verbose(peaks, dstep, reversal_ramp, label="", shear_law="B",
                  reach_frac=1.0, progress_path=None):
    """Like drive() but prints per-half-cycle reach to a progress file so a long
    full-protocol run is observable while it executes. Uses mb.cyclic internals
    inline (peak-by-peak) so each completed half-cycle is flushed immediately."""
    import openseespy.opensees as ops
    mesh, handles = build_pup2_calibrated(shear_law=shear_law)
    lever = handles["lever"]
    beam_row = [mb.tag(12, c, 0, 1) for c in range(mb.N_COLS + 1)]
    ops.timeSeries("Linear", 3)
    ops.pattern("Plain", 3, 3)
    ops.load(lever, 1.0, 0.0)

    def u_drift():
        return 100.0 * float(np.mean([ops.nodeDisp(t, 1)
                                      for t in beam_row])) / mb.H_EXP

    def shear_now():
        ops.reactions()
        return -sum(ops.nodeReaction(t)[0]
                    for t in mesh.foundation_nodes.values()) / 1000.0

    dstep_pct = dstep / (mb.H_EXP / 100.0)
    reach_tol = reach_frac * dstep_pct
    drift, shear = [u_drift()], [shear_now()]
    status = "sequence complete"
    total = 0
    pf = open(progress_path, "w") if progress_path else None
    for hc, target in enumerate(peaks):
        since = 0
        while total < mb.MAX_STEPS:
            cur = drift[-1]
            rem = target - cur
            if abs(rem) <= reach_tol:
                break
            sgn = 1.0 if rem > 0 else -1.0
            frac = (reversal_ramp[since]
                    if since < len(reversal_ramp) else 1.0)
            step_mm = sgn * min(dstep * frac, abs(rem) * (mb.H_EXP / 100.0))
            if not mb._try_step(step_mm, lever):
                status = (f"non-convergence at drift {drift[-1]:+.3f}% "
                          f"heading to {target:+.3f}% (half-cycle {hc})")
                if pf:
                    pf.write(f"STALL hc={hc} at {drift[-1]:+.4f}%->{target:+.3f}%\n")
                    pf.flush()
                drift.append(u_drift())
                shear.append(shear_now())
                break
            drift.append(u_drift())
            shear.append(shear_now())
            total += 1
            since += 1
        else:
            status = "MAX_STEPS reached"
        if pf:
            pf.write(f"hc {hc:2d} -> {target:+.3f}% : reached {drift[-1]:+.4f}%  "
                     f"V {shear[-1]:+.1f}  steps {total}\n")
            pf.flush()
        if status != "sequence complete":
            break
    if pf:
        pf.close()
    drift, shear = np.asarray(drift), np.asarray(shear)
    Vmax, Vmin = float(np.max(shear)), float(np.min(shear))
    asym = 100.0 * (Vmax - abs(Vmin)) / abs(Vmin)
    complete = status == "sequence complete"
    print(f"[{label}] {status} | reached {np.max(np.abs(drift)):.3f}% | "
          f"V+ {Vmax:.1f} V- {Vmin:.1f} asym {asym:+.2f}% | "
          f"{'COMPLETE' if complete else 'STALLED'}")
    return dict(drift=drift, shear=shear, status=status,
                reached=float(np.max(np.abs(drift))),
                Vmax=Vmax, Vmin=Vmin, asym=asym, complete=complete)


def run_control(**kw):
    print("=" * 70)
    print("REGRESSION CONTROL — 4-peak +/-0.36% (must stay COMPLETE)")
    return drive(CONTROL_PEAKS, label="control", **kw)


def run_protocol(**kw):
    pk, _ = recorded_peak_schedule()
    print("=" * 70)
    print(f"RECORDED PROTOCOL — {len(pk)} peaks, "
          f"{pk.min():+.3f}..{pk.max():+.3f}%")
    return drive(pk.tolist(), label="protocol", **kw)


FIXES = {
    # Task-2 fix knobs, cheapest-first. Each is (dstep, reversal_ramp, note).
    "baseline": (mb.DSTEP, mb._REVERSAL_RAMP, "Day-1 driver, unchanged"),
    "a1": (0.025, mb._REVERSAL_RAMP, "2a: dstep halved 0.05->0.025"),
    "a2": (0.0125, mb._REVERSAL_RAMP, "2a: dstep quartered 0.05->0.0125"),
    "b1": (mb.DSTEP, (0.05, 0.1, 0.2, 0.35, 0.5, 0.7),
           "2b: deeper+gentler ramp (6 steps)"),
    "b2": (mb.DSTEP, (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.85),
           "2b: 8-step very gentle ramp"),
    "ab": (0.025, (0.05, 0.1, 0.2, 0.35, 0.5, 0.7),
           "2a+2b: half dstep + deeper ramp"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fix", default="baseline", choices=list(FIXES))
    ap.add_argument("--control-only", action="store_true")
    ap.add_argument("--protocol-only", action="store_true")
    args = ap.parse_args()

    dstep, ramp, note = FIXES[args.fix]
    print(f"\n### FIX '{args.fix}': {note}")
    print(f"    dstep={dstep}  reversal_ramp={ramp}\n")

    if not args.protocol_only:
        run_control(dstep=dstep, reversal_ramp=ramp)
    if not args.control_only:
        run_protocol(dstep=dstep, reversal_ramp=ramp)


if __name__ == "__main__":
    main()
