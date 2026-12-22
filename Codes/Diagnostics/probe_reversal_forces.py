
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
CODES = HERE.parents[1]
sys.path.insert(0, str(CODES))           # so the model modules import from Codes/

import numpy as np
import openseespy.opensees as ops

import model_builder as mb
import interface_laws as il
from blind_predict import build_calibrated, DEFAULT_THRESH
from recorded_protocol import load_recorded_protocol
from stage2_recorded_harness import significant_peaks

OUT = CODES.parent / "results" / "diagnostics"
PUBLISHED = {  # recorded-protocol peaks of the frozen model (paper, Table 9)
    "PUP3": (100.8, -0.9), "PUP4": (102.6, -87.4), "PUP5": (98.8, -88.2)}


# --------------------------------------------------------------------------
# 1. damage switch: wrap the material builders that model_builder calls
# --------------------------------------------------------------------------
_orig_normal = mb.make_normal_material
_orig_hybrid = mb.make_shear_material_hybrid
_calls = {"normal": 0, "shear": 0}


def set_diag(diag):
    normal_off = diag in ("normal_off", "both_off")
    shear_off = diag in ("shear_off", "both_off")

    def normal(*a, **k):
        _calls["normal"] += 1
        if normal_off:
            k["damage1"], k["damage2"] = 0.0, 0.0
        return _orig_normal(*a, **k)

    def hybrid(*a, **k):
        _calls["shear"] += 1
        if shear_off:
            k["damage1"], k["damage2"] = 0.0, 0.0
        return _orig_hybrid(*a, **k)

    mb.make_normal_material = normal
    mb.make_shear_material_hybrid = hybrid


# --------------------------------------------------------------------------
# 1b. drift offset of the recorded protocol
# --------------------------------------------------------------------------
def horizontal_start(rec, h_start_kN=1.0):
    """Index of the last row before the horizontal force first exceeds
    h_start_kN, i.e. the end of the axial-loading phase."""
    f = np.abs(np.nan_to_num(rec["force_kN"]))
    i = int(np.argmax(f > h_start_kN))
    return max(i - 1, 0)


def apply_offset(rec, offset_arg):
    """Return (drift array for the protocol, offset removed in %, start row).
    offset 0 -> the record exactly as published (no change at all).
    'auto'   -> zero the drift where the horizontal loading starts.
    number   -> remove that many % of drift.
    With an offset, the rows before the horizontal loading starts (axial
    loading only) are dropped, so the protocol starts from ~0 drift."""
    d = np.asarray(rec["drift_pct"], float)
    if offset_arg in ("0", "0.0", "none"):
        return d, 0.0, 0
    i0 = horizontal_start(rec)
    off = float(d[i0]) if offset_arg == "auto" else float(offset_arg)
    return d[i0:] - off, off, i0


# --------------------------------------------------------------------------
# 2. base-joint breakdown at the current state
# --------------------------------------------------------------------------
def base_breakdown(handles):
    xc = mb.WALL_L / 2.0
    N_comp, M, Nx, V_coh, V_fric, n_comp = 0.0, 0.0, 0.0, 0.0, 0.0, 0
    for r in handles["iface"]:
        if r["family"] != "base":
            continue
        e = r["ele"]
        F = ops.eleForce(e)                       # [FxI, FyI, FxJ, FyJ]
        N = F[2 + (r["normal_dir"] - 1)]          # + tension, - compression
        x = ops.nodeCoord(r["nI"])[0]
        M += -N * (x - xc)                        # compression right of centre -> +M
        if N < 0:
            N_comp += -N
            Nx += -N * (x - xc)
            n_comp += 1
        # shear split: materials in element order (cohesive, friction, normal)
        V_coh += float(np.atleast_1d(ops.eleResponse(e, "material", "1", "stress"))[0])
        V_fric += float(np.atleast_1d(ops.eleResponse(e, "material", "2", "stress"))[0])
    return dict(N_comp_kN=N_comp / 1e3,
                x_c_mm=(Nx / N_comp) if N_comp > 0 else float("nan"),
                M_base_kNm=M / 1e6, V_coh_kN=V_coh / 1e3, V_fric_kN=V_fric / 1e3,
                n_comp_links=n_comp)


# --------------------------------------------------------------------------
# 2b. rescue for steps the standard routine cannot solve
# --------------------------------------------------------------------------
# Used ONLY after model_builder._try_step (the published solver routine) has
# failed, so any run that the published routine completes is unchanged.
# It retries the step with more iterations and relaxed tolerances, then keeps
# halving it. Every rescued step is counted and reported.
_RESCUE_LADDER = (("Newton", 1.0e-7, 200), ("KrylovNewton", 1.0e-6, 400),
                  ("Newton", 1.0e-5, 500), ("NewtonLineSearch", 1.0e-5, 500),
                  ("KrylovNewton", 1.0e-4, 500), ("ModifiedNewton-initial", 1.0e-4, 1000))
RESCUES = []


def _rescue_step(step_mm, lever, depth=0, max_depth=6):
    ops.integrator("DisplacementControl", lever, 1, step_mm)
    for name, tol, n_it in _RESCUE_LADDER:
        ops.test("NormDispIncr", tol, n_it, 0)
        if name == "ModifiedNewton-initial":
            ops.algorithm("ModifiedNewton", "-initial")
        else:
            ops.algorithm(name)
        ok = ops.analyze(1) == 0
        if ok:
            u = ops.nodeDisp(lever, 1)
            ok = bool(np.isfinite(u)) and abs(u) < 1.0e3 * abs(step_mm) + 1.0e3
        if ok:
            RESCUES.append(dict(step_mm=step_mm, tol=tol, algorithm=name, depth=depth))
            ops.algorithm("Newton"); ops.test("NormDispIncr", 1.0e-7, 200, 0)
            return True
    ops.algorithm("Newton"); ops.test("NormDispIncr", 1.0e-7, 200, 0)
    if depth >= max_depth:
        return False
    return (_rescue_step(step_mm / 2.0, lever, depth + 1, max_depth) and
            _rescue_step(step_mm / 2.0, lever, depth + 1, max_depth))


def _step(step_mm, lever, drift_now):
    if mb._try_step(step_mm, lever):
        return True
    n0 = len(RESCUES)
    ok = _rescue_step(step_mm, lever)
    for r in RESCUES[n0:]:
        r["drift_pct"] = drift_now
    print(f"    rescue at {drift_now:+.3f}% drift: "
          f"{'ok' if ok else 'FAILED'} ({len(RESCUES) - n0} sub-steps, "
          f"loosest tolerance {max([r['tol'] for r in RESCUES[n0:]], default=0):g})", flush=True)
    return ok


# --------------------------------------------------------------------------
# 3. driver: same logic as model_builder.cyclic, plus a snapshot per peak
# --------------------------------------------------------------------------
def drive(mesh, handles, peaks_pct, dstep, reach_frac=1.0):
    lever = handles["lever"]
    beam_row = [mb.tag(12, c, 0, 1) for c in range(mb.N_COLS + 1)]
    ops.timeSeries("Linear", 3)
    ops.pattern("Plain", 3, 3)
    ops.load(lever, 1.0, 0.0)

    def u_drift():
        return 100.0 * float(np.mean([ops.nodeDisp(t, 1) for t in beam_row])) / mb.H_EXP

    def shear():
        ops.reactions()
        return -sum(ops.nodeReaction(t)[0] for t in mesh.foundation_nodes.values()) / 1e3

    reach_tol = reach_frac * dstep / (mb.H_EXP / 100.0)
    drift, V = [u_drift()], [shear()]
    rows, steps, status = [], 0, "sequence complete"
    for k, target in enumerate(peaks_pct):
        since_rev, Vext = 0, 0.0
        while steps < mb.MAX_STEPS:
            remaining = target - drift[-1]
            if abs(remaining) <= reach_tol:
                break
            sgn = 1.0 if remaining > 0 else -1.0
            frac = mb._REVERSAL_RAMP[since_rev] if since_rev < len(mb._REVERSAL_RAMP) else 1.0
            step = sgn * min(dstep * frac, abs(remaining) * mb.H_EXP / 100.0)
            if not _step(step, lever, drift[-1]):
                status = f"non-convergence at {drift[-1]:+.3f}% heading to {target:+.3f}%"
                return np.asarray(drift), np.asarray(V), rows, status
            drift.append(u_drift()); V.append(shear())
            Vext = max(Vext, V[-1]) if target > 0 else min(Vext, V[-1])
            steps += 1; since_rev += 1
        else:
            status = "MAX_STEPS reached"
            break
        b = base_breakdown(handles)
        print(f"  half-cycle {k + 1:2d}/{len(peaks_pct)}  drift {drift[-1]:+.3f}%  "
              f"V {V[-1]:+7.1f} kN  (extreme {Vext:+7.1f})", flush=True)
        rows.append(dict(half_cycle=k + 1, target_pct=target, drift_pct=drift[-1],
                         V_at_peak_kN=V[-1], V_extreme_kN=Vext, **b))
    return np.asarray(drift), np.asarray(V), rows, status


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("wall", choices=["PUP3", "PUP4", "PUP5"])
    ap.add_argument("--diag", default="none",
                    choices=["none", "normal_off", "shear_off", "both_off"])
    ap.add_argument("--dstep", type=float, default=0.025,
                    help="mm (the paper's recorded protocol: 0.0125; the August runs used 0.025)")
    ap.add_argument("--drift-offset", default="0",
                    help="drift offset (%%) to remove from the recorded protocol: "
                         "0 = as published (default), 'auto' = zero the drift where "
                         "the horizontal loading starts, or a number such as 0.057")
    ap.add_argument("--max-steps", type=int, default=200000,
                    help="step ceiling only (PUP3 at 0.0125 mm needs about 65 000)")
    args = ap.parse_args()

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{args.wall}_{args.diag}"
    if args.drift_offset not in ("0", "0.0", "none"):
        tag += "_offset"
    if args.dstep != 0.025:   # keep the 0.025 mm results of 20 Nov; new steps get their own files
        tag += f"_dstep{args.dstep:g}mm"
    # OpenSees prints a message every time it retries a step; send them to a file
    ops.logFile(str(OUT / f"opensees_messages_{tag}.log"), "-noEcho")
    mb.QUIET_SOLVER = True
    mb.MAX_STEPS = args.max_steps
    set_diag(args.diag)

    rec = load_recorded_protocol(args.wall)
    d_prot, offset, i0 = apply_offset(rec, args.drift_offset)
    peaks, _ = significant_peaks(d_prot, thresh=DEFAULT_THRESH)
    if len(peaks) and abs(peaks[0]) < 0.01:
        peaks = peaks[1:]
    print(f"[{args.wall} | diag={args.diag}] {len(peaks)} half-cycles "
          f"({peaks.min():+.3f}..{peaks.max():+.3f}%), dstep {args.dstep} mm")
    if offset != 0.0:
        print(f"  drift offset removed: {offset:+.4f}% (record starts at row {i0}, "
              f"where the horizontal loading begins)")
        print("  first peaks: " + "  ".join(f"{p:+.3f}" for p in peaks[:10]))

    mesh, handles = build_calibrated(args.wall, shear_law="B")
    n_links = len(handles["iface"])
    assert _calls["normal"] >= n_links and _calls["shear"] >= n_links, "damage switch not applied"

    drift, V, rows, status = drive(mesh, handles, peaks.tolist(), args.dstep)

    cols = list(rows[0].keys()) if rows else []
    with open(OUT / f"reversal_{tag}.csv", "w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + "\n")
    np.savetxt(OUT / f"reversal_{tag}_curve.csv", np.column_stack([drift, V]),
               delimiter=",", header="drift_pct,base_shear_kN", comments="")

    exp_p, exp_n = float(np.nanmax(rec["force_kN"])), float(np.nanmin(rec["force_kN"]))
    Vp, Vn = float(V.max()), float(V.min())
    print(f"\n[{args.wall} | diag={args.diag}] {status}  ({time.time() - t0:.0f} s)")
    print(f"  model peaks      V+ {Vp:7.1f} kN   V- {Vn:7.1f} kN")
    print(f"  experiment       V+ {exp_p:7.1f} kN   V- {exp_n:7.1f} kN")
    print(f"  error            +side {100 * (Vp / exp_p - 1):+6.1f}%   -side {100 * (Vn / exp_n - 1):+6.1f}%")
    if RESCUES:
        tols = sorted({r["tol"] for r in RESCUES})
        print(f"  solver           {len(RESCUES)} sub-steps needed the rescue routine "
              f"(tolerances used: {', '.join(f'{t:g}' for t in tols)}; "
              f"drift {min(r['drift_pct'] for r in RESCUES):+.3f}..{max(r['drift_pct'] for r in RESCUES):+.3f}%)")
    else:
        print("  solver           standard routine only (no rescue needed)")
    if args.diag == "none" and args.wall in PUBLISHED and offset != 0.0:
        pp, pn = PUBLISHED[args.wall]
        print(f"  published frozen V+ {pp:7.1f} kN   V- {pn:7.1f} kN   (uncorrected input, "
              f"for comparison only)")
    elif args.diag == "none" and args.wall in PUBLISHED:
        pp, pn = PUBLISHED[args.wall]
        ok = abs(Vp - pp) <= 0.5 and abs(Vn - pn) <= 0.5
        print(f"  published frozen V+ {pp:7.1f} kN   V- {pn:7.1f} kN   -> "
              f"{'REPRODUCED' if ok else 'DIFFERENT - check before using these results'}")
    print("\n  Base joint at the last six peaks (x_c: + right toe, - left toe):")
    print("   cycle  drift%   V kN   N_comp kN   x_c mm   M_base kNm   V_coh   V_fric")
    for r in rows[-6:]:
        print(f"   {r['half_cycle']:5d} {r['drift_pct']:+7.3f} {r['V_at_peak_kN']:+7.1f} "
              f"{r['N_comp_kN']:10.1f} {r['x_c_mm']:+8.0f} {r['M_base_kNm']:+11.1f} "
              f"{r['V_coh_kN']:+7.1f} {r['V_fric_kN']:+8.1f}")
    print(f"\n  written: {OUT / f'reversal_{tag}.csv'}")


if __name__ == "__main__":
    main()
