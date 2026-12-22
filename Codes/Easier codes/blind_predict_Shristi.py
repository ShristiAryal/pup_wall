
import argparse
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
if (HERE / "model_builder.py").exists():
    CODES = HERE
else:
    CODES = HERE.parent
sys.path.insert(0, str(CODES))

import model_builder as mb
from interface_laws import load_params
from recorded_protocol import load_recorded_protocol
from stage2_recorded_harness import significant_peaks

# Settings for each blind-prediction wall
BLIND_BC = {
    "PUP1": {
        "sigma0": 1.055,
        "H0_over_H": 0.50,
        "bc": "double-fixed",
        "lever_ok": False,
        "note": "tested with zero top rotation, so H0 varied; the lever imposes one constant H0",
    },
    "PUP3": {
        "sigma0": 1.055,
        "H0_over_H": 1.50,
        "bc": "lever @ 1.5H",
        "lever_ok": True,
        "note": "flexural rocking; drop-in",
    },
    "PUP4": {
        "sigma0": 1.524,
        "H0_over_H": 1.50,
        "bc": "lever @ 1.5H",
        "lever_ok": True,
        "note": "hybrid; drop-in",
    },
    "PUP5": {
        "sigma0": 0.527,
        "H0_over_H": 0.75,
        "bc": "lever @ 0.75H",
        "lever_ok": True,
        "note": "low axial (0.09); expect worst tracking",
    },
    "PUP6": {
        "sigma0": 0.996,
        "H0_over_H": float("nan"),
        "bc": "varying N and H0",
        "lever_ok": False,
        "note": "N and H0 varied with the horizontal force (between the PUP4 and PUP5 values); not modelled",
    },
}

CALIB_WALL = "PUP2"
DEFAULT_XLS = CODES.parent / "data" / "PUP_force_displ_hystereses_incl_vert_displ.xls"

RECORDED_DSTEP = 0.0125
RECORDED_REACH_FRAC = 1.0
DEFAULT_THRESH = 0.02
# Step budget for a recorded protocol. model_builder's own MAX_STEPS (2000) is far too
# small at 0.0125 mm: each recorded protocol needs tens of thousands of steps. This is
# only a ceiling on the number of steps; it changes no result of a completed run.
RECORDED_MAX_STEPS = 200000

# Step bisection. When all five solution methods fail on a lateral step, the step is
# halved and each half goes through the methods again, up to 12 times (Section 3.2;
# model_builder's default since the revision, 8 before), because on Windows one step
# of PUP3 needs 9 (with 8, that run stops at -0.23% drift). A run that completes with
# 8 halvings gives identical results with 12. --max-halvings changes the limit.
DEFAULT_MAX_HALVINGS = 12
_ORIGINAL_TRY_STEP = mb._try_step


def set_max_halvings(n):
    """Let model_builder halve a failed step up to n times (its own default is 12)."""
    def try_step(step_mm, lever, depth=0, max_depth=n, log=None):
        return _ORIGINAL_TRY_STEP(step_mm, lever, depth, max_depth, log)
    mb._try_step = try_step

# Re-zeroing (added in the revision, Section 3.2). The dataset zeroes the drift at
# load step 0, before the axial load is applied, so a record need not read zero
# when the horizontal loading begins. Each record is shifted so that it reads zero
# at the last reading before the horizontal force first exceeds 1 kN, and the
# readings before that point are dropped. Same rule as horizontal_start() and
# apply_offset() in Diagnostics\probe_reversal_forces.py.
H_START_KN = 1.0


def horizontal_start(force, h_start_kN=H_START_KN):
    """Row of the last reading before |horizontal force| first exceeds h_start_kN."""
    for i in range(len(force)):
        f = force[i]
        if not np.isnan(f) and abs(f) > h_start_kN:
            return max(i - 1, 0)
    return 0


def rezero(drift, force, mode="auto"):
    """Return (drift that drives the model, offset removed in %, first row kept).
    mode "auto": the re-zeroing rule above. mode "0": the record as published."""
    if mode == "0":
        return np.asarray(drift, dtype=float), 0.0, 0
    i0 = horizontal_start(force)
    offset = float(drift[i0])
    shifted = []
    for d in drift[i0:]:
        shifted.append(float(d) - offset)
    return np.asarray(shifted), offset, i0


def build_calibrated(wall, shear_law="B"):
    # Check boundary conditions for non-calibration walls
    if wall != CALIB_WALL:
        bc = BLIND_BC[wall]
        if not bc["lever_ok"]:
            raise NotImplementedError(
                f"{wall}: {bc['bc']} — {bc['note']}. The current lever "
                f"construction cannot represent this BC. This wall needs a "
                f"dedicated boundary-condition implementation. Refusing to run it "
                f"through the lever harness so a broken geometry cannot produce "
                f"a fake curve."
            )

        mb.WALL_CONFIG[wall] = {
            "sigma0": bc["sigma0"],
            "H0_over_H": bc["H0_over_H"],
        }

    # Load parameters and build mesh geometry
    params = load_params()
    K = mb.derive_stiffnesses(params, verbose=False)
    mesh = mb.build_geometry()

    # Run a 2-step loop:
    # Step 0: build model without sigma_map, apply gravity, and harvest sigma_map
    # Step 1: rebuild model using the harvested sigma_map and apply gravity
    sigma_map = None
    handles = None
    for step in range(2):
        handles = mb.build_opensees_model(
            mesh, params, K, wall=wall, sigma_map=sigma_map, shear_law=shear_law
        )
        mb.apply_gravity(mesh, handles["cfg"])

        if step == 0:
            sigma_map, _ = mb.harvest_sigma(mesh, handles)

    return mesh, handles


def blind_run(
    wall,
    thresh=DEFAULT_THRESH,
    xls_path=None,
    shear_law="B",
    dstep=RECORDED_DSTEP,
    max_steps=None,
    drift_offset="auto",
    max_halvings=DEFAULT_MAX_HALVINGS,
):
    # Set Excel path
    if xls_path is not None:
        xls_path = Path(xls_path)
    else:
        xls_path = DEFAULT_XLS

    # Step budget: the recorded-protocol default unless the user gives one
    if max_steps is None:
        max_steps = RECORDED_MAX_STEPS
    mb.MAX_STEPS = int(max_steps)
    set_max_halvings(max_halvings)

    print(
        f"[{wall}] driver: dstep={dstep} mm  reach_frac={RECORDED_REACH_FRAC}"
        f"  MAX_STEPS={mb.MAX_STEPS}  max halvings={max_halvings}"
    )

    # Load experimental test data
    rec = load_recorded_protocol(wall, xls_path)
    exp_force = rec["force_kN"]

    # Re-zero the drift record where the horizontal loading begins (Section 3.2)
    exp_drift, offset, i0 = rezero(rec["drift_pct"], exp_force, drift_offset)
    exp_force = exp_force[i0:]
    if drift_offset == "0":
        print(f"[{wall}] drift record used as published (no re-zeroing)")
    else:
        print(f"[{wall}] drift offset removed: {offset:+.4f}% "
              f"(record starts at row {i0}, where the horizontal loading begins)")

    # Extract significant peaks and remove a tiny starting zero-peak if present
    peaks, _ = significant_peaks(exp_drift, thresh=thresh)
    if len(peaks) > 0 and abs(peaks[0]) < 0.01:
        peaks = peaks[1:]

    # Use a loop to build a plain Python list of peaks and find min/max peak
    peaks_list = []
    peak_min = float(peaks[0])
    peak_max = float(peaks[0])
    for p in peaks:
        val = float(p)
        peaks_list.append(val)
        if val < peak_min:
            peak_min = val
        if val > peak_max:
            peak_max = val

    print(
        f"[{wall}] protocol: {len(peaks)} significant peaks "
        f"({peak_min:+.3f}..{peak_max:+.3f}%), thresh={thresh}  "
        f"| experimental peak|F| = {rec['peak_abs_force']:.1f} kN"
    )

    # Build model and run cyclic loading
    mesh, handles = build_calibrated(wall, shear_law=shear_law)
    drift, shear, status, log = mb.cyclic(
        mesh, handles, peaks_list, dstep=dstep, reach_frac=RECORDED_REACH_FRAC
    )

    # Find maximum absolute drift reached using a loop
    if len(drift) == 0:
        reached = float("nan")
    else:
        reached = 0.0
        for d in drift:
            if np.isnan(d):
                reached = float("nan")
                break
            if abs(d) > reached:
                reached = float(abs(d))

    # Find model maximum (V+) and minimum (V-) shear using a loop
    if len(shear) == 0:
        Vmax = float("nan")
        Vmin = float("nan")
    else:
        Vmax = float(shear[0])
        Vmin = float(shear[0])
        for v in shear:
            if np.isnan(v):
                Vmax = float("nan")
                Vmin = float("nan")
                break
            if v > Vmax:
                Vmax = float(v)
            if v < Vmin:
                Vmin = float(v)

    complete = (status == "sequence complete")

    # Find experimental maximum and minimum force using a loop (skipping NaNs)
    exp_Vmax = None
    exp_Vmin = None
    for f in exp_force:
        if np.isnan(f):
            continue
        if exp_Vmax is None or f > exp_Vmax:
            exp_Vmax = float(f)
        if exp_Vmin is None or f < exp_Vmin:
            exp_Vmin = float(f)

    if exp_Vmax is None:
        exp_Vmax = float("nan")
    if exp_Vmin is None:
        exp_Vmin = float("nan")

    # Calculate percentage errors on positive and negative sides
    if exp_Vmax != 0:
        peak_err_pos = 100.0 * (Vmax - exp_Vmax) / exp_Vmax
    else:
        peak_err_pos = float("nan")

    if exp_Vmin != 0:
        peak_err_neg = 100.0 * (abs(Vmin) - abs(exp_Vmin)) / abs(exp_Vmin)
    else:
        peak_err_neg = float("nan")

    if complete:
        status_label = "COMPLETE"
    else:
        status_label = "STALLED"

    # Print summary
    print(f"[{wall}] drive: {status}  |  reached |drift| {reached:.3f}%")
    print(f"[{wall}] model  V+ {Vmax:7.1f}  V- {Vmin:7.1f} kN")
    print(f"[{wall}] exp    V+ {exp_Vmax:7.1f}  V- {exp_Vmin:7.1f} kN")
    print(
        f"[{wall}] peak error (recorded protocol): "
        f"+side {peak_err_pos:+.1f}%   -side {peak_err_neg:+.1f}%   "
        f"{status_label}"
    )

    # Return all results in a dictionary
    results = {
        "wall": wall,
        "model_drift": drift,
        "model_shear": shear,
        "exp_drift": exp_drift,
        "exp_force": exp_force,
        "status": status,
        "complete": complete,
        "reached": reached,
        "Vmax": Vmax,
        "Vmin": Vmin,
        "exp_Vmax": exp_Vmax,
        "exp_Vmin": exp_Vmin,
        "peak_err_pos": peak_err_pos,
        "peak_err_neg": peak_err_neg,
        "peaks": peaks,
        "drift_offset": offset,
        "start_row": i0,
        "dstep": dstep,
        "max_halvings": max_halvings,
        "log": log,
    }
    return results


def save_run(res):
    """Save the model curve and the full solver log of a run, so the figure and
    the energy comparison can be redone without running the model again."""
    wall = res["wall"]
    out_dir = mb.FIG_DIR.parent / "blind_predict"
    out_dir.mkdir(parents=True, exist_ok=True)

    curve_file = out_dir / f"{wall}_model_curve.csv"
    np.savetxt(
        curve_file,
        np.column_stack([res["model_drift"], res["model_shear"]]),
        delimiter=",",
        fmt="%.10g",
        header="drift_pct,base_shear_kN",
        comments="",
    )

    log_file = out_dir / f"{wall}_solver_log.txt"
    with open(log_file, "w", encoding="utf-8") as fh:
        fh.write(
            f"{wall}: dstep={res['dstep']} mm, max halvings={res['max_halvings']}, "
            f"drift offset removed {res['drift_offset']:+.4f}% "
            f"(record from row {res['start_row']})\n"
        )
        fh.write(f"status: {res['status']}\n")
        fh.write(f"model V+ {res['Vmax']:.2f}  V- {res['Vmin']:.2f} kN\n")
        for line in res["log"]:
            fh.write(line + "\n")

    print(f"[{wall}] model curve saved: {curve_file}")
    print(f"[{wall}] solver log saved: {log_file}")


def plot_overlay(res, fname=None):
    """Overlay blind model force-drift on the experimental curve."""
    import matplotlib.pyplot as plt

    wall = res["wall"]
    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(
        res["exp_drift"],
        res["exp_force"],
        "-",
        color="0.6",
        lw=1.0,
        label=f"{wall} experiment (recorded)",
    )
    ax.plot(
        res["model_drift"],
        res["model_shear"],
        "-",
        color="crimson",
        lw=1.4,
        label="blind model (frozen config)",
    )

    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("drift [%]")
    ax.set_ylabel("base shear V [kN]")

    # Title as in the paper's Fig. 5. A run that stopped early says so, so an
    # incomplete curve cannot be mistaken for a complete one.
    if res["complete"]:
        ax.set_title(f"{wall} blind prediction — recorded protocol")
    else:
        ax.set_title(
            f"{wall} blind prediction — recorded protocol\n"
            f"(run stopped at {res['model_drift'][-1]:+.3f}% drift)"
        )
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()

    if fname is None:
        fname = mb.FIG_DIR / f"blind_{wall}_overlay.png"

    Path(fname).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fname, dpi=200)
    plt.close(fig)
    print(f"[{wall}] figure saved: {fname}")
    return fname


def print_table():
    print("Blind-prediction BC table ")
    print(f"  calibration wall: {CALIB_WALL} (not a blind target)\n")
    hdr = f"  {'wall':5} {'sig0[MPa]':>9} {'H0/H':>6}  {'runnable':>8}  bc / note"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    for wall_name, bc in BLIND_BC.items():
        if bc["H0_over_H"] != bc["H0_over_H"]:      # nan: varies during the test
            h_text = "var."
        else:
            h_text = f"{bc['H0_over_H']:.2f}"

        if bc["lever_ok"]:
            run_text = "YES"
        else:
            run_text = "BC-work"

        print(
            f"  {wall_name:5} {bc['sigma0']:>9.3f} {h_text:>6}  {run_text:>8}  "
            f"{bc['bc']} — {bc['note']}"
        )

    print("\n  Blind walls of the paper:                       PUP3, PUP4, PUP5")
    print("  Not modelled (boundary conditions not represented): PUP1, PUP6")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wall", nargs="?", help="PUP1/PUP3/PUP4/PUP5/PUP6")
    ap.add_argument(
        "--thresh",
        type=float,
        default=DEFAULT_THRESH,
        help="significant-reversal threshold %% ",
    )
    ap.add_argument("--xls", default=None, help="path to the hysteresis .xls")
    ap.add_argument(
        "--dstep",
        type=float,
        default=RECORDED_DSTEP,
        help="driver step size mm (default frozen 0.0125; coarsen "
        "e.g. 0.025 for ~2x faster peak-only runs)",
    )
    ap.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="driver step ceiling (default 200000, enough for every wall "
        "at 0.0125 mm)",
    )
    ap.add_argument(
        "--drift-offset",
        default="auto",
        choices=["auto", "0"],
        help="auto (default): re-zero each record where the horizontal loading "
        "begins (Section 3.2); 0: use the record as published (submitted version)",
    )
    ap.add_argument(
        "--max-halvings",
        type=int,
        default=DEFAULT_MAX_HALVINGS,
        help="how many times a failed step may be halved before the run stops "
        "(default 12, as in Section 3.2)",
    )
    ap.add_argument("--no-fig", action="store_true", help="skip overlay figure")
    ap.add_argument("--list", action="store_true", help="print BC table and exit")
    ap.add_argument(
        "--verbose",
        action="store_true",
        help="show OpenSees solver convergence warnings "
        "(default: quiet — solver stdout suppressed so the "
        "per-wall result lines are readable)",
    )
    args = ap.parse_args()

    if args.list or not args.wall:
        print_table()
        return

    if args.wall not in BLIND_BC:
        raise SystemExit(
            f"{args.wall} is not a blind wall. "
            f"Choose from {list(BLIND_BC)} (PUP2 is calibration)."
        )

    mb.QUIET_SOLVER = not args.verbose
    if args.verbose:
        log_mode = "VERBOSE"
    else:
        log_mode = "QUIET"

    print(f"[solver log] {log_mode} (mb.QUIET_SOLVER={mb.QUIET_SOLVER})")

    res = blind_run(
        args.wall,
        thresh=args.thresh,
        xls_path=args.xls,
        dstep=args.dstep,
        max_steps=args.max_steps,
        drift_offset=args.drift_offset,
        max_halvings=args.max_halvings,
    )
    save_run(res)
    if not args.no_fig:
        plot_overlay(res)


if __name__ == "__main__":
    main()