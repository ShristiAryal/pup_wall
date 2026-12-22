
import argparse
import contextlib
import io
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description="Runs that finish Section 6.")
parser.add_argument("part", choices=["model", "field", "all"])
parser.add_argument("wall", choices=["PUP2", "PUP3", "PUP5"])
parser.add_argument("--out", default=None, help="output folder (must exist)")
parser.add_argument("--code-dir", default=None,
                    help="folder holding model_builder.py, if not found")
parser.add_argument("--dstep", type=float, default=0.0125,
                    help="driver step in mm (paper: 0.0125)")
parser.add_argument("--pairs", choices=["joints", "detect"], default="joints",
                    help="which two LED rows form one brick course: 'joints' "
                         "(default) puts every bed joint inside a band, found "
                         "from the measured joint openings; 'detect' is the "
                         "old automatic choice of benchmarks.detect_brick_pairs "
                         "(reproduces model_optical_compare_*.csv)")
parser.add_argument("--zero-ref", choices=["ls", "preramp"], default="ls",
                    help="PUP3 only (re-zeroed at load step 1): 'ls' (default) "
                         "decomposes the LEDs from the load-step-1 frame and the "
                         "model from its state under axial load, so both start "
                         "at zero drift; 'preramp' is the old choice (LEDs from "
                         "the pre-ramp frame, which still holds the drift offset)")
parser.add_argument("--variant", choices=["frozen", "nodamage"], default="frozen",
                    help="'nodamage' sets damage1 = damage2 = 0 (diagnostic, as "
                         "in section5_runs.py); its files end in _nodamage")
args = parser.parse_args()

_cands = ([Path(args.code_dir)] if args.code_dir else []) + \
         [Path.cwd(), HERE.parent, HERE]
for _c in _cands:
    if (_c / "model_builder.py").exists():
        sys.path.insert(0, str(_c.resolve()))
        break
else:
    raise SystemExit("model_builder.py not found. Run from the Codes folder "
                     "or pass --code-dir <folder with model_builder.py>.")

import openseespy.opensees as ops          # noqa: E402
import pandas as pd                         # noqa: E402
from scipy.interpolate import griddata      # noqa: E402
import model_builder as mb                  # noqa: E402
import benchmarks as bench                  # noqa: E402
import model_optical_compare as moc         # noqa: E402
from blind_predict import build_calibrated  # noqa: E402
from optical_data import (load_optical, load_reference, N_COLS,  # noqa: E402
                          WALL_L, WALL_H)
from wall import load_wall                  # noqa: E402

mb.QUIET_SOLVER = True
SUFFIX = "" if args.variant == "frozen" else "_nodamage"
DMG_HITS = [0]
if args.variant == "nodamage":
    _orig_gp = mb.get_param

    def _get_param_nodamage(params, key):
        if key in ("damage1", "damage2"):
            DMG_HITS[0] += 1
            return 0.0
        return _orig_gp(params, key)

    mb.get_param = _get_param_nodamage
FLOORS = (0.0, 500.0, 700.0)
ZERO_LS = {"PUP3": 1}            # PUP3 re-zeroed at load step 1 (offset run)

if args.out:
    OUT = Path(args.out).resolve()
    if not OUT.is_dir():
        raise SystemExit(f"--out folder does not exist: {OUT}")
else:
    OUT = Path.cwd().resolve()
    for _c in (Path.cwd() / ".." / "results" / "diagnostics",
               HERE.parent / ".." / "results" / "diagnostics"):
        if _c.is_dir():
            OUT = _c.resolve()
            break


def quiet(fn, *a, **kw):
    """Call fn without its prints (detect_brick_pairs prints every call)."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


def wall_inputs(wall, need_optical=True):
    drift = load_wall(wall)["drift_percent"].to_numpy(float)
    if need_optical:
        opt_all = load_optical(wall)
        ref_opt, mode = load_reference(wall)
        n_ls = min(opt_all["LS"].nunique(), len(drift))
    else:                       # the model part needs only the drifts
        opt_all, ref_opt, mode, n_ls = None, None, None, len(drift)
    z = ZERO_LS.get(wall)
    if z is None:
        ls_list, offset = list(range(n_ls)), 0.0
    else:
        ls_list, offset = list(range(z + 1, n_ls)), float(drift[z])
    targets = [float(drift[i]) - offset for i in ls_list]
    return opt_all, ref_opt, mode, drift, ls_list, offset, targets


# ------------------------------------------------------------------ model
def mech_now(mesh, handles):
    """Link openings and the base compression resultant at this state."""
    rows = {}
    base_C, base_Cx = 0.0, 0.0
    for r in handles["iface"]:
        nd, sd = r["normal_dir"], r["shear_dir"]
        dn = ops.nodeDisp(r["nJ"], nd) - ops.nodeDisp(r["nI"], nd)
        ds = ops.nodeDisp(r["nJ"], sd) - ops.nodeDisp(r["nI"], sd)
        fam = r["family"]
        d = rows.setdefault(fam, dict(n=0, opened=0, slipped=0))
        d["n"] += 1
        d["opened"] += int(dn > 1.001 * r["d1_n"])
        d["slipped"] += int(abs(ds) > 1.001 * r["d1_s"])
        if fam == "base":
            N = ops.eleForce(r["ele"])[2 + (nd - 1)]      # + = tension
            C = max(-N, 0.0)
            base_C += C
            base_Cx += C * mesh.nodes[r["nI"]][0]
    xc = base_Cx / base_C - WALL_L / 2.0 if base_C > 0 else float("nan")
    out = {f"{k}_{q}": v[q] for k, v in rows.items()
           for q in ("opened", "slipped")}
    out["xc_mm"] = xc
    return out


def bed_opening_by_level(mesh, handles):
    """Opened links per horizontal joint level (base, bed joints, top)."""
    lev = {}
    for r in handles["iface"]:
        if r["normal_dir"] != 2:
            continue
        y = round(mesh.nodes[r["nI"]][1], 1)
        dn = ops.nodeDisp(r["nJ"], 2) - ops.nodeDisp(r["nI"], 2)
        d = lev.setdefault(y, [0, 0])
        d[0] += 1
        d[1] += int(dn > 1.001 * r["d1_n"])
    return lev


def part_model(wall):
    t0 = time.time()
    _, _, _, drift, ls_list, offset, targets = wall_inputs(wall, False)
    mesh, handles = build_calibrated(wall)
    if args.variant == "nodamage" and DMG_HITS[0] < 2:
        raise SystemExit("damage = 0 did not reach the materials. Stop.")
    lever = handles["lever"]
    beam = [mb.tag(12, c, 0, 1) for c in range(N_COLS + 1)]
    tags = moc.masonry_node_tags(mesh)
    x0 = np.array([mesh.nodes[t][0] for t in tags])
    y0 = np.array([mesh.nodes[t][1] for t in tags])
    ux_g = np.array([ops.nodeDisp(t, 1) for t in tags])   # axial load only
    uy_g = np.array([ops.nodeDisp(t, 2) for t in tags])

    ops.timeSeries("Linear", 7)
    ops.pattern("Plain", 7, 7)
    ops.load(lever, 1.0, 0.0)

    def u_drift():
        return 100.0 * float(np.mean([ops.nodeDisp(t, 1) for t in beam])) \
            / mb.H_EXP

    dstep = args.dstep
    reach_tol = 1.0 * dstep / (mb.H_EXP / 100.0)
    ramp = mb._REVERSAL_RAMP
    UX, UY, rows, levels = [], [], [], []
    for ls, target in zip(ls_list, targets):
        since, stalled = 0, False
        while True:
            rem = target - u_drift()
            if abs(rem) <= reach_tol:
                break
            sgn = 1.0 if rem > 0 else -1.0
            frac = ramp[since] if since < len(ramp) else 1.0
            step = sgn * min(dstep * frac, abs(rem) * (mb.H_EXP / 100.0))
            if not mb._try_step(step, lever):
                stalled = True
                break
            since += 1
        reached = u_drift()
        ops.reactions()
        V = -sum(ops.nodeReaction(t)[0]
                 for t in mesh.foundation_nodes.values()) / 1000.0
        UX.append([ops.nodeDisp(t, 1) for t in tags])
        UY.append([ops.nodeDisp(t, 2) for t in tags])
        row = dict(ls=ls, drift_target=target, drift_reached=reached,
                   reached_ok=(abs(reached - target) <= reach_tol + 1e-9)
                   and not stalled, V_kN=V)
        row.update(mech_now(mesh, handles))
        rows.append(row)
        levels.append(bed_opening_by_level(mesh, handles))
        print(f"  {wall} LS{ls:2d}  target {target:+.4f}%  reached "
              f"{reached:+.4f}%  V {V:+7.1f} kN  base open "
              f"{row.get('base_opened', 0):2d}/26  xc {row['xc_mm']:+6.0f} mm"
              + ("" if row["reached_ok"] else "  NOT REACHED"), flush=True)
        if stalled:
            break
    ys = sorted(levels[0])
    lev_open = np.array([[lv[y][1] for y in ys] for lv in levels])
    np.savez_compressed(OUT / f"s6_{wall}{SUFFIX}_model.npz",
                        ls=np.array([r["ls"] for r in rows]),
                        x0=x0, y0=y0, ux=np.array(UX), uy=np.array(UY),
                        drift=np.array([r["drift_reached"] for r in rows]),
                        V=np.array([r["V_kN"] for r in rows]),
                        level_y=np.array(ys),
                        level_n=np.array([levels[0][y][0] for y in ys]),
                        level_open=lev_open, offset=offset,
                        ux_g=ux_g, uy_g=uy_g)
    pd.DataFrame(rows).to_csv(OUT / f"s6_{wall}{SUFFIX}_mech.csv", index=False)
    print(f"[{wall}] model fields saved ({len(rows)} load steps, "
          f"{time.time() - t0:.0f} s): {OUT / f's6_{wall}{SUFFIX}_model.npz'}")


# ------------------------------------------------------------------ field
def grids_from(ref_df, def_df, pairs=None):
    X0, Y0 = bench._grid(ref_df)
    XL, YL = bench._grid(def_df)
    if pairs is None:
        pairs = quiet(bench.detect_brick_pairs, ref_df)
    X0v, Y0v = bench.virtual_grid(X0, Y0, pairs)
    Xv, Yv = bench.virtual_grid(XL, YL, pairs)
    return X0v, Y0v, Xv, Yv


def model_grid_B(x0m, y0m, uxm, uym):
    """Model's own lattice in the optical frame (as model_field_B)."""
    x0_opt, y0_opt = moc.model_to_optical(x0m, y0m)
    xd_opt, yd_opt = moc.model_to_optical(x0m + uxm, y0m + uym)
    y_levels = np.unique(np.round(y0_opt, 3))
    col_c = np.linspace(-WALL_L / 2, WALL_L / 2, N_COLS)
    edges = np.concatenate([[-np.inf], (col_c[:-1] + col_c[1:]) / 2, [np.inf]])
    nR = len(y_levels)
    X0 = np.full((nR, N_COLS), np.nan); Y0 = X0.copy()
    XL = X0.copy(); YL = X0.copy()
    yi = {round(y, 3): i for i, y in enumerate(y_levels)}
    for i in range(len(x0_opt)):
        ri = yi[round(y0_opt[i], 3)]
        ci = min(max(int(np.searchsorted(edges, x0_opt[i]) - 1), 0), N_COLS - 1)
        for arr, val in ((X0, x0_opt[i]), (Y0, y0_opt[i]),
                         (XL, xd_opt[i]), (YL, yd_opt[i])):
            arr[ri, ci] = val if not np.isfinite(arr[ri, ci]) \
                else 0.5 * (arr[ri, ci] + val)
    pairs = [(r, r) for r in range(1, nR + 1)]
    X0v, Y0v = bench.virtual_grid(X0, Y0, pairs)
    Xv, Yv = bench.virtual_grid(XL, YL, pairs)
    return X0v, Y0v, Xv, Yv


def decomp(X0v, Y0v, Xv, Yv):
    toe = bench._global_compressed_toe(X0v, Y0v, Xv, Yv)
    bands = bench.band_quantities(X0v, Y0v, Xv, Yv, global_toe=toe)
    res = {"toe": toe}
    for f in FLOORS:
        y = bands["y_mm"].to_numpy(float)
        keep = y >= f
        y_f, chi = bench._pad_profile(y[keep], bands["chi"].to_numpy(float)[keep])
        y_s, gam = bench._pad_profile(y[keep],
                                      bands["gamma"].to_numpy(float)[keep])
        u_fl = bench._trapz(chi * (WALL_H - y_f), y_f) if y_f is not None \
            else np.nan
        u_sh = bench._trapz(gam, y_s) if y_s is not None else np.nan
        d = abs(u_sh) + abs(u_fl)
        k = int(f)
        res[f"u_fl_smooth_{k}"] = u_fl
        res[f"u_sh_{k}"] = u_sh
        res[f"sh_frac_{k}"] = abs(u_sh) / d if np.isfinite(d) and d > 1e-9 \
            else np.nan
    res["u_rock"] = bench._rocking_band_drift(X0v, Y0v, Xv, Yv, bands)
    U = Xv - X0v
    res["u_top"] = float(np.nanmean(U[-1]))
    ly0 = Y0v[1] - Y0v[0]
    g = np.isfinite(U[0]) & np.isfinite(U[1]) & np.isfinite(ly0) & (ly0 > 0)
    res["theta_band0_mrad"] = 1e3 * float(np.nanmean((U[1][g] - U[0][g])
                                                     / ly0[g])) \
        if g.sum() >= 2 else np.nan
    return res, bands


def quad_maps(X0v, Y0v, Xv, Yv):
    """Per band (rows) and quad (cols): bed-joint opening dv (mm) at each
    column and engineering shear strain of each quad (diagonal formula of
    benchmarks.band_quantities, every quad, not only the compressed zone)."""
    V = Yv - Y0v
    nb, nc = X0v.shape[0] - 1, X0v.shape[1]
    dv = np.full((nb, nc), np.nan)
    gq = np.full((nb, nc - 1), np.nan)
    for j in range(nb):
        dv[j] = V[j + 1] - V[j]
        for c in range(nc - 1):
            P0 = [np.array([X0v[a, b], Y0v[a, b]]) for a, b in
                  ((j, c), (j + 1, c + 1), (j, c + 1), (j + 1, c))]
            P1 = [np.array([Xv[a, b], Yv[a, b]]) for a, b in
                  ((j, c), (j + 1, c + 1), (j, c + 1), (j + 1, c))]
            if not all(np.all(np.isfinite(p)) for p in P0 + P1):
                continue
            d1_0 = np.linalg.norm(P0[0] - P0[1]); d2_0 = np.linalg.norm(P0[2] - P0[3])
            d1 = np.linalg.norm(P1[0] - P1[1]); d2 = np.linalg.norm(P1[2] - P1[3])
            lx = abs(np.nanmean([X0v[j, c + 1], X0v[j + 1, c + 1]])
                     - np.nanmean([X0v[j, c], X0v[j + 1, c]]))
            lyq = np.nanmean([Y0v[j + 1, c] - Y0v[j, c],
                              Y0v[j + 1, c + 1] - Y0v[j, c + 1]])
            if lx > 0 and lyq > 0:
                gq[j, c] = ((d1 ** 2 - d1_0 ** 2) - (d2 ** 2 - d2_0 ** 2)) \
                    / (4 * lx * lyq)
    return dv, gq


def gravity_field(wall):
    """Model displacements under the axial load alone (for model files that
    were saved before ux_g / uy_g were added)."""
    mesh, _ = build_calibrated(wall)
    tags = moc.masonry_node_tags(mesh)
    return (np.array([ops.nodeDisp(t, 1) for t in tags]),
            np.array([ops.nodeDisp(t, 2) for t in tags]))


def pairs_from_joints(opt_all, ref_opt):
    """Find where the bed joints are from the measured joint openings.

    The LED rows are about 100 mm apart, two per course, so a bed joint lies
    either between rows (2,3), (4,5), ... or between rows (3,4), (5,6), ...
    The opening (increase of vertical distance) between neighbouring rows is
    summed over all columns and load steps for both sets of gaps; the bed
    joints are in the set with the larger sum. The two LED rows of one course
    are then paired so that every bed joint lies INSIDE a band:
    joints between (3,4), (5,6), ... -> pairs (2,3), (4,5), ... (start R02).
    """
    X0, Y0 = bench._grid(ref_opt)
    s_23 = s_34 = 0.0                      # gaps (2,3),(4,5).. / (3,4),(5,6)..
    for ls in sorted(opt_all["LS"].unique()):
        X, Y = bench._grid(opt_all[opt_all["LS"] == ls])
        dv = (Y - Y0)[1:] - (Y - Y0)[:-1]  # index i: between rows i+1 and i+2
        for i in range(1, 22):             # rows 2..23 only
            o = float(np.nansum(np.clip(dv[i], 0.0, None)))
            if i % 2 == 1:
                s_23 += o
            else:
                s_34 += o
    start = 2 if s_34 > s_23 else 3
    return [(r, r + 1) for r in range(start, 23, 2)], s_23, s_34


def part_field(wall):
    t0 = time.time()
    opt_all, ref_opt, mode, drift, ls_list, offset, targets = wall_inputs(wall)
    mfile = OUT / f"s6_{wall}{SUFFIX}_model.npz"
    if not mfile.exists():
        raise SystemExit(f"{mfile} not found: run the 'model' part first.")
    M = np.load(mfile)
    z = ZERO_LS.get(wall)
    ux_g = uy_g = None
    if z is None:
        th_ref = bench._grid(ref_opt)
    else:
        th_ref = bench._grid(opt_all[opt_all["LS"] == z])
        if args.zero_ref == "ls":
            # both start at zero drift: LEDs from the load-step-z frame, model
            # from its state under the axial load alone
            ref_opt = opt_all[opt_all["LS"] == z].copy()
            mode = f"LS{z}"
            if "ux_g" in M.files:
                ux_g, uy_g = M["ux_g"], M["uy_g"]
            else:
                ux_g, uy_g = quiet(gravity_field, wall)
            print(f"[{wall}] fields decomposed from load step {z} (LEDs) and "
                  f"from the axial-load state (model); --zero-ref ls")

    ref_df = ref_opt[["C", "R", "x", "y"]].copy()
    ref_df["z"] = 0.0
    pairs_old = quiet(bench.detect_brick_pairs, ref_df)
    pairs_j, s_23, s_34 = pairs_from_joints(opt_all, ref_opt)
    pairs = pairs_j if args.pairs == "joints" else pairs_old
    print(f"\n[{wall}] brick pairs: old automatic choice starts at "
          f"R{pairs_old[0][0]:02d}; measured bed-joint opening, summed over "
          f"all load steps: {s_34:.0f} mm between rows (3,4),(5,6),... and "
          f"{s_23:.0f} mm between rows (2,3),(4,5),... -> bed joints need "
          f"pairs from R{pairs_j[0][0]:02d}. Using R{pairs[0][0]:02d} "
          f"(--pairs {args.pairs}).")
    if pairs_old[0][0] != pairs_j[0][0]:
        print("  NOTE: the old automatic choice puts the bed joints ON the "
              "virtual rows, not inside the bands. Shear fractions and band "
              "values then differ from model_optical_compare_*.csv; "
              "theta_base does not depend on the pairs.")
    srows, brows, maps = [], [], {}
    for k, ls in enumerate(M["ls"]):
        ls = int(ls)
        ux, uy = M["ux"][k], M["uy"][k]
        if ux_g is not None:
            ux, uy = ux - ux_g, uy - uy_g
        row = dict(wall=wall, ls=ls, drift_target=targets[k],
                   drift_reached=float(M["drift"][k]), V_model_kN=float(M["V"][k]),
                   ref_mode=mode, drift_offset_pct=offset,
                   pairs_start=int(pairs[0][0]))
        # optical
        opt_ls = opt_all[opt_all["LS"] == ls]
        Xo, Yo = bench._grid(opt_ls)
        row["theta_opt_mrad"] = 1e3 * moc.procrustes_rotation(
            th_ref[0].ravel(), th_ref[1].ravel(), Xo.ravel(), Yo.ravel())
        g_o = grids_from(ref_opt, opt_ls, pairs)
        r_o, b_o = decomp(*g_o)
        # model A
        optA, refA = moc.model_field_A(ref_opt, M["x0"], M["y0"], ux, uy)
        XA, YA = bench._grid(optA)
        X0A, Y0A = bench._grid(refA)
        row["theta_A_mrad"] = 1e3 * moc.procrustes_rotation(
            X0A.ravel(), Y0A.ravel(), XA.ravel(), YA.ravel())
        g_a = grids_from(refA, optA, pairs)
        r_a, b_a = decomp(*g_a)
        # model B
        g_b = model_grid_B(M["x0"], M["y0"], ux, uy)
        r_b, b_b = decomp(*g_b)
        row["theta_B_mrad"] = 1e3 * moc.procrustes_rotation(
            g_b[0].ravel(), g_b[1].ravel(), g_b[2].ravel(), g_b[3].ravel())
        row["disp_tp_mm"] = float(load_wall(wall)["top_plate_disp_mm"].iloc[ls])
        for tag_, r in (("opt", r_o), ("A", r_a), ("B", r_b)):
            for key, val in r.items():
                row[f"{key}_{tag_}"] = val
        srows.append(row)
        for tag_, b in (("opt", b_o), ("A", b_a), ("B", b_b)):
            for _, br in b.iterrows():
                brows.append(dict(ls=ls, source=tag_, y_mm=br["y_mm"],
                                  chi=br["chi"], gamma=br["gamma"],
                                  Lc_mm=br["Lc_mm"], n_closed=br["n_closed"]))
        for tag_, g in (("opt", g_o), ("A", g_a)):
            dv, gq = quad_maps(*g)
            maps[f"dv_{tag_}_{ls}"] = dv
            maps[f"gq_{tag_}_{ls}"] = gq
        maps.setdefault("y_bands", np.nanmean((g_o[1][1:] + g_o[1][:-1]) / 2,
                                              axis=1))
        maps.setdefault("x_cols", np.nanmean(g_o[0], axis=0))

    S = pd.DataFrame(srows)
    S.to_csv(OUT / f"s6_{wall}{SUFFIX}_scalars.csv", index=False)
    pd.DataFrame(brows).to_csv(OUT / f"s6_{wall}{SUFFIX}_bands.csv", index=False)
    np.savez_compressed(OUT / f"s6_{wall}{SUFFIX}_maps.npz", **maps)

    # reproduction check against the table the paper uses today
    name = "model_optical_compare_PUP3_offset.csv" if wall == "PUP3" \
        else f"model_optical_compare_{wall}.csv"
    old = None
    cands = (OUT.parent / name, OUT / name, Path.cwd() / ".." / "results" / name)
    if args.variant != "frozen":       # no old table for the diagnostic variant
        cands = ()
    for c in cands:
        if c.exists():
            old = pd.read_csv(c)
            break
    print(f"\n[{wall}] reference = {mode}; {len(S)} load steps; "
          f"{time.time() - t0:.0f} s")
    if old is not None:
        m = S.merge(old, on="ls", suffixes=("", "_old"))
        pairs_ = [("theta_opt_mrad", "theta_base_opt_mrad"),
                  ("theta_A_mrad", "theta_base_modelA_mrad"),
                  ("theta_B_mrad", "theta_base_modelB_mrad"),
                  ("sh_frac_0_opt", "sh_frac_opt"),
                  ("sh_frac_0_A", "sh_frac_modelA"),
                  ("sh_frac_0_B", "sh_frac_modelB")]
        print(f"  check against {name} ({len(m)} load steps matched):")
        for new, o in pairs_:
            d = (m[new] - m[o]).abs()
            print(f"    {new:16s} largest difference {d.max():.4f}")
        print("  optical columns should agree to ~0 (same data and code);")
        print("  model columns to solver noise (about 0.01 in sh_frac).")
    print(f"  saved s6_{wall}{SUFFIX}_scalars.csv, s6_{wall}{SUFFIX}_bands.csv, "
          f"s6_{wall}{SUFFIX}_maps.npz in {OUT}")


if __name__ == "__main__":
    if args.part in ("model", "all"):
        part_model(args.wall)
    if args.part in ("field", "all"):
        part_field(args.wall)
