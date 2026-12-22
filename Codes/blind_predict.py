
import argparse
from pathlib import Path

import numpy as np

import model_builder as mb
from interface_laws import load_params
from recorded_protocol import load_recorded_protocol
from stage2_recorded_harness import significant_peaks

BLIND_BC = {
    "PUP1": dict(sigma0=1.055, H0_over_H=0.50, bc="double-fixed",
                 lever_ok=False,
                 note="H0/H=0.50: lever node below beam; needs double-fixed BC"),
    "PUP3": dict(sigma0=1.055, H0_over_H=1.50, bc="lever @ 1.5H",
                 lever_ok=True, note="flexural rocking; drop-in"),
    "PUP4": dict(sigma0=1.524, H0_over_H=1.50, bc="lever @ 1.5H",
                 lever_ok=True, note="hybrid; drop-in"),
    "PUP5": dict(sigma0=0.527, H0_over_H=0.75, bc="lever @ 0.75H",
                 lever_ok=True,
                 note="low axial (0.09); expect worst tracking (Decision 015)"),
    "PUP6": dict(sigma0=0.996, H0_over_H=float("inf"), bc="cantilever (M_top=0)",
                 lever_ok=False,
                 note="H0/H=inf: cantilever; needs top free-rotation BC"),
}


CALIB_WALL = "PUP2"
DEFAULT_XLS = (Path(__file__).resolve().parents[1] / "data" /
               "PUP_force_displ_hystereses_incl_vert_displ.xls")


RECORDED_DSTEP = 0.0125            
RECORDED_REACH_FRAC = 1.0         

DEFAULT_THRESH = 0.02


def build_calibrated(wall, shear_law="B"):
    
    if wall == CALIB_WALL:
        pass
    else:
        bc = BLIND_BC[wall]
        if not bc["lever_ok"]:
            raise NotImplementedError(
                f"{wall}: {bc['bc']} — {bc['note']}. The current lever "
                f"construction cannot represent this BC. This wall needs a "
                f"dedicated boundary-condition implementation (tracked as "
                f"separate work per frozen_config.md §2.2). Refusing to run it "
                f"through the lever harness so a broken geometry cannot produce "
                f"a fake curve.")
    
        mb.WALL_CONFIG[wall] = dict(sigma0=bc["sigma0"],
                                    H0_over_H=bc["H0_over_H"])

    params = load_params()
    K = mb.derive_stiffnesses(params, verbose=False)
    mesh = mb.build_geometry()
    
    h1 = mb.build_opensees_model(mesh, params, K, wall=wall,
                                 sigma_map=None, shear_law=shear_law)
    mb.apply_gravity(mesh, h1["cfg"])
    sigma_map, _ = mb.harvest_sigma(mesh, h1)
    
    h2 = mb.build_opensees_model(mesh, params, K, wall=wall,
                                 sigma_map=sigma_map, shear_law=shear_law)
    mb.apply_gravity(mesh, h2["cfg"])
    return mesh, h2


def blind_run(wall, thresh=DEFAULT_THRESH, xls_path=None, shear_law="B",
              dstep=RECORDED_DSTEP, max_steps=None):
    
    xls_path = Path(xls_path) if xls_path else DEFAULT_XLS
    if max_steps is not None:
        mb.MAX_STEPS = int(max_steps)
    print(f"[{wall}] driver: dstep={dstep} mm  reach_frac={RECORDED_REACH_FRAC}"
          f"  MAX_STEPS={mb.MAX_STEPS}")

    rec = load_recorded_protocol(wall, xls_path)
    exp_drift = rec["drift_pct"]
    exp_force = rec["force_kN"]

    peaks, _ = significant_peaks(exp_drift, thresh=thresh)
    if len(peaks) and abs(peaks[0]) < 0.01:
        peaks = peaks[1:]                     
    print(f"[{wall}] protocol: {len(peaks)} significant peaks "
          f"({peaks.min():+.3f}..{peaks.max():+.3f}%), thresh={thresh}  "
          f"| experimental peak|F| = {rec['peak_abs_force']:.1f} kN")

    mesh, handles = build_calibrated(wall, shear_law=shear_law)
    drift, shear, status, log = mb.cyclic(
        mesh, handles, peaks.tolist(),
        dstep=dstep, reach_frac=RECORDED_REACH_FRAC)

    reached = float(np.max(np.abs(drift))) if len(drift) else float("nan")
    Vmax = float(np.max(shear)) if len(shear) else float("nan")
    Vmin = float(np.min(shear)) if len(shear) else float("nan")
    complete = status == "sequence complete"

    exp_Vmax = float(np.nanmax(exp_force))
    exp_Vmin = float(np.nanmin(exp_force))
    peak_err_pos = 100.0 * (Vmax - exp_Vmax) / exp_Vmax if exp_Vmax else float("nan")
    peak_err_neg = 100.0 * (abs(Vmin) - abs(exp_Vmin)) / abs(exp_Vmin) \
        if exp_Vmin else float("nan")

    print(f"[{wall}] drive: {status}  |  reached |drift| {reached:.3f}%")
    print(f"[{wall}] model  V+ {Vmax:7.1f}  V- {Vmin:7.1f} kN")
    print(f"[{wall}] exp    V+ {exp_Vmax:7.1f}  V- {exp_Vmin:7.1f} kN")
    print(f"[{wall}] peak error (recorded protocol): "
          f"+side {peak_err_pos:+.1f}%   -side {peak_err_neg:+.1f}%   "
          f"{'COMPLETE' if complete else 'STALLED'}")

    return dict(wall=wall, model_drift=drift, model_shear=shear,
                exp_drift=exp_drift, exp_force=exp_force,
                status=status, complete=complete, reached=reached,
                Vmax=Vmax, Vmin=Vmin, exp_Vmax=exp_Vmax, exp_Vmin=exp_Vmin,
                peak_err_pos=peak_err_pos, peak_err_neg=peak_err_neg,
                peaks=peaks, log=log)


def plot_overlay(res, fname=None):
    """Overlay blind model force-drift on the experimental curve."""
    import matplotlib.pyplot as plt
    wall = res["wall"]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(res["exp_drift"], res["exp_force"], "-", color="0.6", lw=1.0,
            label=f"{wall} experiment (recorded)")
    ax.plot(res["model_drift"], res["model_shear"], "-", color="crimson",
            lw=1.4, label="blind model (frozen config)")
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("drift [%]")
    ax.set_ylabel("base shear V [kN]")
    tag = "COMPLETE" if res["complete"] else f"STALLED @ {res['reached']:.3f}%"
    ax.set_title(f"{wall} blind prediction — {tag}\n"
                 f"peak err (recorded): +{res['peak_err_pos']:+.1f}% / "
                 f"{res['peak_err_neg']:+.1f}%   [NO parameters tuned]")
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
    print("Blind-prediction BC table (docs/frozen_config.md §2.1)")
    print(f"  calibration wall: {CALIB_WALL} (not a blind target)\n")
    hdr = f"  {'wall':5} {'sig0[MPa]':>9} {'H0/H':>6}  {'runnable':>8}  bc / note"
    print(hdr); print("  " + "-" * (len(hdr) - 2))
    for w, bc in BLIND_BC.items():
        h = "inf" if bc["H0_over_H"] == float("inf") else f"{bc['H0_over_H']:.2f}"
        run = "YES" if bc["lever_ok"] else "BC-work"
        print(f"  {w:5} {bc['sigma0']:>9.3f} {h:>6}  {run:>8}  "
              f"{bc['bc']} — {bc['note']}")
    print("\n  Drop-in (smoke-test one of these first): PUP3, PUP4, PUP5")
    print("  BC re-derivation needed (do NOT run yet):  PUP1, PUP6")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wall", nargs="?", help="PUP1/PUP3/PUP4/PUP5/PUP6")
    ap.add_argument("--thresh", type=float, default=DEFAULT_THRESH,
                    help="significant-reversal threshold %% (per-wall, see §4)")
    ap.add_argument("--xls", default=None, help="path to the hysteresis .xls")
    ap.add_argument("--dstep", type=float, default=RECORDED_DSTEP,
                    help="driver step size mm (default frozen 0.0125; coarsen "
                         "e.g. 0.025 for ~2x faster peak-only runs)")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="driver step ceiling (default harness value; raise "
                         "e.g. 80000 for long protocols like PUP3)")
    ap.add_argument("--no-fig", action="store_true", help="skip overlay figure")
    ap.add_argument("--list", action="store_true", help="print BC table and exit")
    ap.add_argument("--verbose", action="store_true",
                    help="show OpenSees solver convergence warnings "
                         "(default: quiet — solver stdout suppressed so the "
                         "per-wall result lines are readable, W5D4 Task 2)")
    args = ap.parse_args()

    if args.list or not args.wall:
        print_table()
        return
    if args.wall not in BLIND_BC:
        raise SystemExit(f"{args.wall} is not a blind wall. "
                         f"Choose from {list(BLIND_BC)} (PUP2 is calibration).")

    mb.QUIET_SOLVER = not args.verbose
    print(f"[solver log] {'VERBOSE' if args.verbose else 'QUIET'} "
          f"(mb.QUIET_SOLVER={mb.QUIET_SOLVER})")

    res = blind_run(args.wall, thresh=args.thresh, xls_path=args.xls,
                    dstep=args.dstep, max_steps=args.max_steps)
    if not args.no_fig:
        plot_overlay(res)


if __name__ == "__main__":
    main()
