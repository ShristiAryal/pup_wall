
import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
XLS_NAME = "PUP_force_displ_hystereses_incl_vert_displ.xls"

parser = argparse.ArgumentParser(
    description="Runs that finish Section 5 (diagnostic only).")
parser.add_argument("part", choices=["pushover", "recorded", "energy",
                                     "fig7", "all"])
parser.add_argument("wall", nargs="?", default=None,
                    help="recorded part only: PUP3, PUP4 or PUP5")
parser.add_argument("--runs", default=None,
                    help="recorded part: comma list of frozen, nodamage, fu2 "
                         "(default: PUP3 frozen,nodamage; PUP4 frozen,fu2; "
                         "PUP5 frozen)")
parser.add_argument("--xls", default=None, help="path to " + XLS_NAME)
parser.add_argument("--out", default=None, help="output folder (must exist)")
parser.add_argument("--code-dir", default=None,
                    help="folder holding model_builder.py, if not found")
parser.add_argument("--dstep", type=float, default=None,
                    help="testing only; default 0.02 mm (pushover) and "
                         "0.0125 mm (recorded), as in the paper")
parser.add_argument("--max-depth", type=int, default=12,
                    help="step halvings (frozen solver: 12)")
args = parser.parse_args()

# ------------------------------------------------------------- find the code
_cands = ([Path(args.code_dir)] if args.code_dir else []) + \
         [Path.cwd(), HERE.parent, HERE]
for _c in _cands:
    if (_c / "model_builder.py").exists():
        sys.path.insert(0, str(_c.resolve()))
        break
else:
    raise SystemExit("model_builder.py not found. Run from the Codes folder "
                     "or pass --code-dir <folder with model_builder.py>.")

import openseespy.opensees as ops   # noqa: E402
import model_builder as mb          # noqa: E402
import interface_laws as il        # noqa: E402

_NEEDED = ["build_geometry", "build_opensees_model", "apply_gravity",
           "harvest_sigma", "derive_stiffnesses", "cyclic", "_try_step",
           "make_normal_material", "get_param", "tag", "N_COLS", "H_EXP",
           "DY", "WALL_L", "WALL_CONFIG", "MAX_STEPS"]
_missing = [n for n in _NEEDED if not hasattr(mb, n)]
if _missing:
    raise SystemExit("Your model_builder.py differs from the paper's code; "
                     "missing: " + ", ".join(_missing) + ". Use the model_builder.py of this repository.")
mb.QUIET_SOLVER = True

# ------------------------------------------------------------- output folder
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
SUMMARY = OUT / "s5_summary.txt"
RUN_LINES = []          # summary lines written in this run (printed by 'all')


def summary(title, lines):
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    block = [f"===== {title}  ({stamp}) ====="] + lines + [""]
    with open(SUMMARY, "a", encoding="utf-8") as fh:
        fh.write("\n".join(block) + "\n")
    RUN_LINES.extend(block)
    print("\n" + "\n".join(block), flush=True)


# ------------------------------------------------------------- inputs
WALLS = {   # per-wall inputs, Table 4 (as in blind_predict.py)
    "PUP2": dict(sigma0=1.05, H0_over_H=0.75),
    "PUP3": dict(sigma0=1.055, H0_over_H=1.50),
    "PUP4": dict(sigma0=1.524, H0_over_H=1.50),
    "PUP5": dict(sigma0=0.527, H0_over_H=0.75),
}
KNOWN_PUSHOVER = {"PUP2": (204.56, -204.73), "PUP3": (104.60, -105.17),
                  "PUP4": (134.54, -134.00), "PUP5": (121.08, -120.68)}
# Table 9 / Table 10 (two decimals) and Table 9 drifts
KNOWN_TEST = {"PUP3": (121.35, -115.05, 0.507, -0.724),
              "PUP4": (144.56, -141.54, 0.266, -0.358),
              "PUP5": (135.49, -120.70, 0.367, -0.534)}
KNOWN_FROZEN = {"PUP3": (73.45, -72.43, 0.087, -0.096),
                "PUP4": (100.84, -90.03, 0.132, -0.137),
                "PUP5": (98.53, -88.42, 0.092, -0.096)}
KNOWN_NODAMAGE = {"PUP3": (100.16, -98.90), "PUP4": (133.89, -131.31),
                  "PUP5": (116.77, -115.69)}
KNOWN_OFFSET = {"PUP3": 0.0566, "PUP4": 0.0025, "PUP5": -0.0001}
DEFAULT_RUNS = {"PUP3": ["frozen", "nodamage"], "PUP4": ["frozen", "fu2"],
                "PUP5": ["frozen"]}

# ------------------------------------------------------------- patches
STATE = {"fu": 1.0, "links": set(), "fu_hits": 0,
         "nodamage": False, "dmg_hits": 0}
_orig_normal = mb.make_normal_material


def _normal_patched(tag_, f_t, G_fI, f_u, k_n, *a, **kw):
    i = (tag_ - 10000) // 2           # model_builder: normal tag = 10000 + 2 i
    if STATE["fu"] != 1.0 and i in STATE["links"]:
        f_u = STATE["fu"] * f_u
        STATE["fu_hits"] += 1
    return _orig_normal(tag_, f_t, G_fI, f_u, k_n, *a, **kw)


mb.make_normal_material = _normal_patched
_orig_gp = mb.get_param


def _get_param_patched(params, key):
    if STATE["nodamage"] and key in ("damage1", "damage2"):
        STATE["dmg_hits"] += 1
        return 0.0
    return _orig_gp(params, key)


mb.get_param = _get_param_patched
_orig_try = mb._try_step


def _try_step_depth(step_mm, lever, depth=0, max_depth=args.max_depth,
                    log=None):
    return _orig_try(step_mm, lever, depth, max_depth, log)


mb._try_step = _try_step_depth


# ------------------------------------------------------------- model
def first_course_links(mesh):
    """Horizontal links at y = 0 (base joint) and y = DY (first bed joint)."""
    out = set()
    for i, f in enumerate(mesh.interfaces):
        if f["normal_dir"] == 2 and f["family"] in ("base", "bed") and \
                mesh.nodes[f["nI"]][1] <= mb.DY + 1e-6:
            out.add(i)
    return out


def build(wall, variant):
    """variant: 'frozen', 'nodamage' (damage1 = damage2 = 0) or 'fu2'."""
    STATE.update(fu=2.0 if variant == "fu2" else 1.0,
                 nodamage=(variant == "nodamage"), fu_hits=0, dmg_hits=0)
    mb.WALL_CONFIG[wall] = dict(WALLS[wall])
    params = il.load_params()
    K = mb.derive_stiffnesses(params, verbose=False)
    mesh = mb.build_geometry()
    STATE["links"] = first_course_links(mesh)
    if len(STATE["links"]) != 76:
        raise SystemExit(f"expected 76 first-course links, found "
                         f"{len(STATE['links'])}: the mesh differs. Stop.")
    h1 = mb.build_opensees_model(mesh, params, K, wall=wall, sigma_map=None,
                                 shear_law="B")
    mb.apply_gravity(mesh, h1["cfg"])
    sigma_map, _ = mb.harvest_sigma(mesh, h1)
    STATE.update(fu_hits=0, dmg_hits=0)
    h2 = mb.build_opensees_model(mesh, params, K, wall=wall,
                                 sigma_map=sigma_map, shear_law="B")
    mb.apply_gravity(mesh, h2["cfg"])
    if variant == "fu2" and STATE["fu_hits"] != 76:
        raise SystemExit(f"2 f_u reached {STATE['fu_hits']} links, not 76: "
                         "the tag scheme differs. Stop.")
    if variant == "nodamage" and STATE["dmg_hits"] < 2:
        raise SystemExit("damage = 0 did not reach the materials. Stop.")
    f_u = _orig_gp(params, "f_u")
    kn = {"base": K["kn_bed"], "bed": K["kn_bed"], "top": K["kn_bed"],
          "head": K["kn_head"], "middle": K["kn_mid"]}
    return mesh, h2, f_u, kn


def beam_row():
    return [mb.tag(12, c, 0, 1) for c in range(mb.N_COLS + 1)]


def drift_now(row):
    return 100.0 * float(np.mean([ops.nodeDisp(t, 1) for t in row])) / mb.H_EXP


def shear_now(mesh):
    ops.reactions()
    return -sum(ops.nodeReaction(t)[0]
                for t in mesh.foundation_nodes.values()) / 1000.0


def snapshot(mesh, handles, f_u, kn):
    """Mechanism indicators at the current state."""
    fam = {k: dict(opened=0, slipped=0)
           for k in ("base", "bed", "top", "head", "middle")}
    base_C, base_Cx, base_comp, base_up, n_cap = 0.0, 0.0, 0, 0, 0
    for r in handles["iface"]:
        nd, sd = r["normal_dir"], r["shear_dir"]
        dn = ops.nodeDisp(r["nJ"], nd) - ops.nodeDisp(r["nI"], nd)
        ds = ops.nodeDisp(r["nJ"], sd) - ops.nodeDisp(r["nI"], sd)
        opened = dn > 1.001 * r["d1_n"]
        slipped = abs(ds) > 1.001 * r["d1_s"]
        fam[r["family"]]["opened"] += opened
        fam[r["family"]]["slipped"] += slipped
        fu_link = f_u * (STATE["fu"] if r["idx"] in STATE["links"] else 1.0)
        if dn <= -0.999 * fu_link / kn[r["family"]]:
            n_cap += 1
        if r["family"] == "base":
            N = ops.eleForce(r["ele"])[2 + (nd - 1)]      # + = tension
            C = max(-N, 0.0)
            base_C += C
            base_Cx += C * mesh.nodes[r["nI"]][0]
            base_comp += C > 0.0
            base_up += opened
    xc = base_Cx / base_C - mb.WALL_L / 2.0 if base_C > 0 else float("nan")
    return dict(base_open=base_up, base_comp=base_comp, xc_mm=xc,
                links_on_cap=n_cap, mid_opened=fam["middle"]["opened"],
                mid_slipped=fam["middle"]["slipped"],
                head_slipped=fam["head"]["slipped"])


def save_curve(path, d, V):
    np.savetxt(path, np.column_stack([d, V]), delimiter=",",
               header="drift_pct,V_kN", comments="", fmt="%.6f")


def load_curve(path):
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    return a[:, 0], a[:, 1]


# ------------------------------------------------------------- pushover
def run_pushover(wall, sign, variant, dstep, target, window=0.6):
    mesh, h, f_u, kn = build(wall, variant)
    lever, row = h["lever"], beam_row()
    ops.timeSeries("Linear", 2)
    ops.pattern("Plain", 2, 2)
    ops.load(lever, 1.0, 0.0)
    ops.test("NormDispIncr", 1.0e-7, 100, 0)
    ops.algorithm("Newton")
    D, V = [drift_now(row)], [shear_now(mesh)]
    best, status = None, "target reached"
    while sign * D[-1] < target:
        if not mb._try_step(sign * dstep, lever):
            status = f"stopped at {D[-1]:+.3f}%"
            break
        D.append(drift_now(row))
        V.append(shear_now(mesh))
        if sign * D[-1] <= window + 1e-3 and \
                (best is None or sign * V[-1] > sign * best["V"]):
            best = dict(V=V[-1], drift=D[-1])
            best.update(snapshot(mesh, h, f_u, kn))
    D, V = np.asarray(D), np.asarray(V)
    i_all = int(np.argmax(sign * V))
    best.update(V_run=V[i_all], drift_run=D[i_all], status=status,
                at_end=abs(D[i_all] - D[-1]) < 0.005)
    return best, D, V


def part_pushover():
    dstep = args.dstep or 0.02
    t0 = time.time()
    res, curves, lines = {}, {}, []
    print(f"pushover part: model_builder = {mb.__file__}", flush=True)
    for wall in ("PUP2", "PUP3", "PUP4", "PUP5"):
        for sign in (+1, -1):
            r, D, V = run_pushover(wall, sign, "frozen", dstep, 0.6)
            res[(wall, sign, "frozen")], curves[(wall, sign)] = r, (D, V)
            tagdir = "pos" if sign > 0 else "neg"
            save_curve(OUT / f"s5_pushover_{wall}_{tagdir}.csv", D, V)
            print(f"  {wall} {'+-'[sign < 0]} frozen: {r['V']:+8.2f} kN at "
                  f"{r['drift']:+.3f}%  [{r['status']}]", flush=True)
    lines.append("Frozen pushover peaks, kN at drift % (known value):")
    for wall in ("PUP2", "PUP3", "PUP4", "PUP5"):
        s = []
        for k, sign in enumerate((+1, -1)):
            r = res[(wall, sign, "frozen")]
            s.append(f"{r['V']:+.2f} at {r['drift']:+.3f} "
                     f"({KNOWN_PUSHOVER[wall][k]:+.2f})")
        lines.append(f"  {wall}: " + " / ".join(s))

    lines.append("Mechanism at each frozen pushover peak "
                 "(base links open / compressed of 26, xc mm, middle joints "
                 "opened/slipped of 132, head joints slipped):")
    for wall in ("PUP2", "PUP3", "PUP4", "PUP5"):
        for sign in (+1, -1):
            r = res[(wall, sign, "frozen")]
            lines.append(f"  {wall} {'+-'[sign < 0]}: open {r['base_open']}"
                         f" / comp {r['base_comp']}, xc {r['xc_mm']:+.0f}, "
                         f"middle {r['mid_opened']}/{r['mid_slipped']}, "
                         f"head {r['head_slipped']}")

    lines.append("Damage off in a pushover (largest |V difference| over the "
                 "whole curve):")
    for wall in ("PUP3", "PUP4", "PUP5"):
        for sign in (+1, -1):
            r0, D0, V0 = run_pushover(wall, sign, "nodamage", dstep, 0.6)
            D, V = curves[(wall, sign)]
            n = min(len(V), len(V0))
            dV = float(np.max(np.abs(V[:n] - V0[:n])))
            dD = float(np.max(np.abs(D[:n] - D0[:n])))
            lines.append(f"  {wall} {'+-'[sign < 0]}: {dV:.3f} kN "
                         f"(drift paths differ by {dD:.5f}%; lengths "
                         f"{len(V)}/{len(V0)})")
            print(f"  {wall} {'+-'[sign < 0]} nodamage: {r0['V']:+8.2f} kN, "
                  f"max |dV| {dV:.3f} kN", flush=True)

    lines.append("Pushover force at the drift of each frozen recorded peak "
                 "(Table 10 frozen peak, % below the pushover):")
    for wall in ("PUP3", "PUP4", "PUP5"):
        s = []
        for k, sign in enumerate((+1, -1)):
            D, V = curves[(wall, sign)]
            vf, df = KNOWN_FROZEN[wall][k], KNOWN_FROZEN[wall][k + 2]
            vp = float(np.interp(sign * df, sign * D, V))
            s.append(f"{vp:+.2f} at {df:+.3f} (frozen {vf:+.2f}, "
                     f"{100 * (abs(vp) - abs(vf)) / abs(vp):.1f}% below)")
        lines.append(f"  {wall}: " + " / ".join(s))

    lines.append("2 f_u in the first course: peak within 0.6% (change from "
                 "frozen; backbone part, points of test peak) | whole run to "
                 "1.0% | mechanism:")
    for wall in ("PUP3", "PUP4", "PUP5"):
        for k, sign in enumerate((+1, -1)):
            r, _, _ = run_pushover(wall, sign, "fu2", dstep, 1.0)
            fr = res[(wall, sign, "frozen")]
            t = KNOWN_TEST[wall][k]
            ch = 100 * (abs(r["V"]) / abs(fr["V"]) - 1)
            bb = 100 * (abs(t) - abs(r["V"])) / abs(t)
            lines.append(
                f"  {wall} {'+-'[sign < 0]}: {r['V']:+.2f} at "
                f"{r['drift']:+.3f} ({ch:+.1f}%; backbone {bb:+.1f}) | "
                f"{r['V_run']:+.2f} at {r['drift_run']:+.3f}"
                f"{' (still rising)' if r['at_end'] else ''} | open "
                f"{r['base_open']}, xc {r['xc_mm']:+.0f}, middle "
                f"{r['mid_opened']}/{r['mid_slipped']}")
            print(f"  {wall} {'+-'[sign < 0]} 2 f_u: {r['V']:+8.2f} kN",
                  flush=True)
    lines.append(f"(dstep {dstep} mm; {round((time.time() - t0) / 60)} min)")
    summary("PUSHOVER", lines)


# ------------------------------------------------------------- recorded
def significant_peaks(d, thresh=0.02):
    """Copy of stage2_recorded_harness.significant_peaks (unchanged)."""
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


_XLS = {}


def xls_path():
    if "p" in _XLS:
        return _XLS["p"]
    cands = [Path(args.xls)] if args.xls else []
    try:
        import recorded_protocol as rp
        if getattr(rp, "DEFAULT_XLS", None):
            cands.append(Path(rp.DEFAULT_XLS))
    except Exception:
        pass
    cands += [Path.cwd() / ".." / "data" / XLS_NAME,
              HERE.parent / ".." / "data" / XLS_NAME, Path.cwd() / XLS_NAME]
    for c in cands:
        if c.exists():
            _XLS["p"] = c.resolve()
            return _XLS["p"]
    raise SystemExit(f"Cannot find {XLS_NAME}. Pass --xls <full path>.")


def load_test(wall):
    """Re-zeroed test record of one wall, as in Section 3.2."""
    import pandas as pd
    raw = pd.read_excel(xls_path(), sheet_name=wall, header=None)
    c0 = pd.to_numeric(raw.iloc[:, 0], errors="coerce")
    block = raw.iloc[c0.first_valid_index():, :2].apply(pd.to_numeric,
                                                        errors="coerce")
    block = block[block.iloc[:, 0].notna() & block.iloc[:, 1].notna()]
    d = block.iloc[:, 0].to_numpy(float)
    f = block.iloc[:, 1].to_numpy(float)
    raw_pk, _ = significant_peaks(d, 0.02)   # as submitted: not re-zeroed
    if abs(raw_pk[0]) < 0.01:
        raw_pk = raw_pk[1:]
    k = int(np.argmax(np.abs(f) > 1.0))      # first reading above 1 kN
    z = max(k - 1, 0)                        # last reading before it
    offset = d[z]
    d, f = d[z:] - offset, f[z:]
    pk, ix = significant_peaks(d, 0.02)
    if abs(pk[0]) < 0.01:
        pk, ix = pk[1:], ix[1:]
    return dict(d=d, f=f, offset=offset, row=int(block.index[z]),
                peaks=pk, idx=ix, raw_first8=raw_pk[:8])


def part_recorded(wall, runs=None):
    if wall not in DEFAULT_RUNS:
        raise SystemExit("recorded part: give PUP3, PUP4 or PUP5")
    runs = runs or DEFAULT_RUNS[wall]
    bad = [r for r in runs if r not in ("frozen", "nodamage", "fu2")]
    if bad:
        raise SystemExit("unknown run(s): " + ", ".join(bad))
    dstep = args.dstep or 0.0125
    T = load_test(wall)
    lines = [f"{wall}: zero at sheet row {T['row']}, offset removed "
             f"{T['offset']:+.4f}% (known {KNOWN_OFFSET[wall]:+.4f}%); "
             f"{len(T['peaks'])} peaks, {T['peaks'].min():+.3f} .. "
             f"{T['peaks'].max():+.3f}%"]
    lines.append("  first eight reversal peaks without re-zeroing (as "
                 "submitted): " + ", ".join(f"{p:+.3f}" for p in
                                            T["raw_first8"]))
    ip, im = int(np.argmax(T["f"])), int(np.argmin(T["f"]))
    kt = KNOWN_TEST[wall]
    lines.append(f"  test: V+ {T['f'][ip]:+.2f} at {T['d'][ip]:+.3f}%  "
                 f"V- {T['f'][im]:+.2f} at {T['d'][im]:+.3f}%  (Table 9: "
                 f"{kt[0]:+.2f} at {kt[2]:+.3f} / {kt[1]:+.2f} at "
                 f"{kt[3]:+.3f})")
    print(lines[0], flush=True)
    mb.MAX_STEPS = 10 ** 7
    got = {}
    for variant in runs:
        t0 = time.time()
        mesh, h, _, _ = build(wall, variant)
        d, V, status, _ = mb.cyclic(mesh, h, T["peaks"].tolist(),
                                    dstep=dstep, reach_frac=1.0)
        d, V = np.asarray(d), np.asarray(V)
        save_curve(OUT / f"s5_{wall}_{variant}.csv", d, V)
        got[variant] = (d, V)
        i1, i2 = int(np.argmax(V)), int(np.argmin(V))
        ref = {"frozen": KNOWN_FROZEN, "nodamage": KNOWN_NODAMAGE}.get(variant)
        known = (f"  (known {ref[wall][0]:+.2f} / {ref[wall][1]:+.2f})"
                 if ref else "")
        lines.append(f"  {variant}: V+ {V[i1]:+.2f} at {d[i1]:+.3f}%  "
                     f"V- {V[i2]:+.2f} at {d[i2]:+.3f}%{known}  [{status}, "
                     f"{round((time.time() - t0) / 60)} min]")
        print(lines[-1], flush=True)
    if "frozen" in got and "fu2" in got:
        (d1, V1), (d2, V2) = got["frozen"], got["fu2"]
        n = min(len(V1), len(V2))
        diff = np.where((np.abs(V1[:n] - V2[:n]) > 0.1) |
                        (np.abs(d1[:n] - d2[:n]) > 1e-4))[0]
        if len(diff):
            j = int(diff[0])
            lines.append(f"  fu2 against frozen: first difference > 0.1 kN at "
                         f"step {j}, {d1[j]:+.3f}% drift")
        else:
            lines.append("  fu2 against frozen: identical to 0.1 kN")
    lines.append(f"(dstep {dstep} mm)")
    summary(f"RECORDED {wall}", lines)


# ------------------------------------------------------------- energy
def cum_work(d_pct, V):
    """Cumulative work of the base shear, kN.mm = J (drift on H = 2250 mm)."""
    u = np.asarray(d_pct) / 100.0 * mb.H_EXP
    V = np.asarray(V)
    return np.concatenate([[0.0], np.cumsum(0.5 * (V[1:] + V[:-1]) *
                                            np.diff(u))])


def model_extrema(d):
    """Index of the end of every half-cycle of a model run."""
    inc = np.diff(d)
    s = np.sign(inc)
    idx, last = [], None
    for j in range(len(s)):
        if s[j] == 0:
            continue
        if last is not None and s[j] != last:
            idx.append(j)
        last = s[j]
    idx.append(len(d) - 1)
    return np.asarray(idx)


def zero_after(d, V, e):
    """First index at or after extremum e where the base shear has fallen to
    zero (or changed sign), i.e. where no elastic energy is stored."""
    s = np.sign(d[e]) or 1.0
    sv = s * np.asarray(V[e:])
    j = int(np.argmax(sv <= 0.0))
    return e + j if sv[j] <= 0.0 else len(V) - 1


def part_energy():
    lines, rows = [], []
    lines.append("Energy of the force-drift loops (work of the base shear), "
                 "cycles bounded where the force returns to zero after a "
                 "peak; test against frozen model:")
    for wall in ("PUP3", "PUP4", "PUP5"):
        f = OUT / f"s5_{wall}_frozen.csv"
        if not f.exists():
            lines.append(f"  {wall}: {f.name} missing; run 'recorded {wall}' "
                         "first")
            continue
        T = load_test(wall)
        dm, Vm = load_curve(f)
        # model reversals found with the same 0.02% filter as the test, so
        # that a small overshoot and step back is not counted as a cycle
        pm, em = significant_peaks(dm, 0.02)
        if abs(pm[0]) < 0.01:
            pm, em = pm[1:], em[1:]
        et = T["idx"]
        n = min(len(et), len(em))
        dev = float(np.max(np.abs(pm[:n] - T["peaks"][:n])))
        note = (f" [{n} half-cycles paired, largest peak mismatch "
                f"{dev:.4f}%]")
        if len(et) != len(em) or dev > 0.01:
            note += (f" WARNING: test {len(et)} / model {len(em)} "
                     "half-cycles; check before using")
        Wt, Wm = cum_work(T["d"], T["f"]), cum_work(dm, Vm)
        bt = [zero_after(T["d"], T["f"], et[k]) for k in range(n - 1)]
        bm = [zero_after(dm, Vm, em[k]) for k in range(n - 1)]
        bands = {"<=0.15%": [0.0, 0.0], "0.15-0.30%": [0.0, 0.0],
                 ">0.30%": [0.0, 0.0]}
        last = 0
        for c, a in enumerate(range(0, n - 2, 2)):
            b = a + 2
            if b > n - 2:
                break
            Et = Wt[bt[b]] - Wt[bt[a]]
            Em = Wm[bm[b]] - Wm[bm[a]]
            amp = float(max(abs(T["d"][et[a + 1]]), abs(T["d"][et[b]])))
            rows.append([wall, c + 1, round(amp, 3), round(Et, 1),
                         round(Em, 1), round(Em / Et, 3) if Et > 0 else ""])
            key = "<=0.15%" if amp <= 0.151 else \
                ("0.15-0.30%" if amp <= 0.301 else ">0.30%")
            bands[key][0] += Et
            bands[key][1] += Em
            last = b
        tot_t, tot_m = Wt[bt[last]], Wm[bm[last]]
        lines.append(f"  {wall}{note}")
        lines.append(f"      up to the last full cycle (amplitude "
                     f"{abs(T['d'][et[last]]):.2f}%): test {tot_t / 1000:.3f}"
                     f" kJ, model {tot_m / 1000:.3f} kJ, model/test "
                     f"{100 * tot_m / tot_t:.1f}%")
        lines.append("      by cycle amplitude: " + "; ".join(
            f"{k}: {100 * v[1] / v[0]:.1f}% (test {v[0] / 1000:.3f} kJ)"
            for k, v in bands.items() if v[0] > 0))
    if rows:
        out = OUT / "s5_energy_cycles.csv"
        with open(out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["wall", "cycle", "amplitude_pct", "E_test_J",
                        "E_model_J", "model_over_test"])
            w.writerows(rows)
        lines.append(f"  per-cycle table: {out}")
    summary("ENERGY", lines)


# ------------------------------------------------------------- fig. 7
def part_fig7():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    need = {"pos": OUT / "s5_pushover_PUP3_pos.csv",
            "neg": OUT / "s5_pushover_PUP3_neg.csv",
            "nodamage": OUT / "s5_PUP3_nodamage.csv",
            "frozen": OUT / "s5_PUP3_frozen.csv"}
    miss = [p.name for p in need.values() if not p.exists()]
    if miss:
        summary("FIG7", ["  missing: " + ", ".join(miss) +
                         " (run 'pushover' and 'recorded PUP3' first)"])
        return
    T = load_test("PUP3")
    dp, Vp = load_curve(need["pos"])
    dn, Vn = load_curve(need["neg"])
    dnd, Vnd = load_curve(need["nodamage"])
    dfr, Vfr = load_curve(need["frozen"])
    fig, ax = plt.subplots(figsize=(6.3, 4.6))
    ax.axhline(0, color="0.3", lw=0.5)
    ax.axvline(0, color="0.3", lw=0.5)
    ax.plot(T["d"], T["f"], color="0.62", lw=0.8, label="test")
    ax.plot(np.concatenate([dn[::-1], dp[1:]]),
            np.concatenate([Vn[::-1], Vp[1:]]), color="black", lw=1.6,
            label="monotonic pushover")
    ax.plot(dnd, Vnd, color="tab:blue", lw=0.9,
            label="recorded history, no damage (diagnostic)")
    ax.plot(dfr, Vfr, color="crimson", lw=0.9,
            label="recorded history, frozen")
    ax.set_xlabel("drift (%)")
    ax.set_ylabel("base shear (kN)")
    ax.legend(loc="upper left", fontsize=8, frameon=True)
    fig.tight_layout()
    png, pdf = OUT / "fig7_pup3_four_curves.png", \
        OUT / "fig7_pup3_four_curves.pdf"
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)

    def pk(d, V):
        return (f"{V.max():+.2f} at {d[np.argmax(V)]:+.3f} / "
                f"{V.min():+.2f} at {d[np.argmin(V)]:+.3f}")
    summary("FIG7", [f"  saved {png.name} and {pdf.name} in {OUT}",
                     f"  test      {pk(T['d'], T['f'])}",
                     f"  pushover  {pk(np.r_[dn, dp], np.r_[Vn, Vp])}",
                     f"  no damage {pk(dnd, Vnd)}",
                     f"  frozen    {pk(dfr, Vfr)}"])


# ------------------------------------------------------------- main
print(f"output folder: {OUT}", flush=True)
if args.part == "pushover":
    part_pushover()
elif args.part == "recorded":
    part_recorded(args.wall, args.runs.split(",") if args.runs else None)
elif args.part == "energy":
    part_energy()
elif args.part == "fig7":
    part_fig7()
else:
    T_ALL = time.time()
    part_pushover()
    for w in ("PUP4", "PUP3", "PUP5"):
        part_recorded(w)
    part_energy()
    part_fig7()
    print("\n\n######## SUMMARY OF THIS RUN ########\n")
    print("\n".join(RUN_LINES))
    print(f"(all parts: {round((time.time() - T_ALL) / 60)} min; also saved "
          f"in {SUMMARY})")