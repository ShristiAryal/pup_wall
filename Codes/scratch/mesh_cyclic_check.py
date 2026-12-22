
import argparse
import csv
import os
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("what", nargs="?", default="all",
                choices=["base", "vert", "horiz", "all", "summary"],
                help="which mesh to run; default: all three meshes, then the summary")
ap.add_argument("--codes", default=None)
ap.add_argument("--out", default=None)
args = ap.parse_args()

_HERE = os.path.dirname(os.path.abspath(__file__))
CODES = os.path.abspath(args.codes) if args.codes else os.path.dirname(_HERE)
for p in (os.path.join(CODES, "scratch"), CODES):
    if p not in sys.path:
        sys.path.insert(0, p)

import model_builder as mb          # noqa: E402  frozen build path
import mesh_sensitivity as ms       # noqa: E402  refined geometries
import stage2_harness as h          # noqa: E402  calibration protocol and two-stage build

OUT = os.path.abspath(args.out) if args.out else str(mb.REPO_ROOT / "results")
os.makedirs(OUT, exist_ok=True)

MESHES = {
    "base": ("base mesh", lambda: mb.build_geometry()),
    "vert": ("vertical refinement", lambda: ms.build_geometry_refined(2)),
    "horiz": ("horizontal refinement", lambda: ms.build_geometry_hrefined(2)),
}
KEYS = ("Vpos", "Vneg", "asym", "V2pos", "V2neg", "push_peak", "push_K0", "n_links", "status")


def frozen_params():
    params = mb.load_params()
    params["damage1"] = 0.035        # as plot_calibration_overlay.py
    params["damage2"] = 0.035
    return params, mb.derive_stiffnesses(params, verbose=False)


def half_cycle_ends(drift):
    """Indices where each half-cycle of the protocol ends (direction reversals, then the end)."""
    s = np.sign(np.diff(drift))
    s[s == 0] = 1
    rev = [i for i in range(1, len(s)) if s[i] != s[i - 1]]
    return rev + [len(drift) - 1]


def load_history(key):
    with open(os.path.join(OUT, f"mesh_check_{key}.csv")) as f:
        r = list(csv.DictReader(f))
    x = np.array([float(a["drift_pct"]) for a in r])
    v = np.array([float(a["shear_kN"]) for a in r])
    return np.concatenate([[0.0], np.cumsum(np.abs(np.diff(x)))]), v   # drift path, shear


def history_difference(key):
    """Largest and RMS difference in base shear from the base mesh, matched along the drift path."""
    sb, vb = load_history("base")
    s, v = load_history(key)
    grid = np.linspace(0.0, min(sb[-1], s[-1]), 4000)
    dv = np.interp(grid, s, v) - np.interp(grid, sb, vb)
    return float(np.abs(dv).max()), float(np.sqrt(np.mean(dv ** 2))), float(vb.max())


def run(key):
    label, build = MESHES[key]
    params, K = frozen_params()

    # (1) monotonic pushover, hybrid law, two-stage build
    mesh = build()
    hd = h._build_two_stage(params, K, mesh, "B")
    d, s, st_p = mb.pushover(mesh, hd)
    n0 = min(5, len(d) - 1)
    push_K0 = (s[n0] - s[0]) / ((d[n0] - d[0]) / 100.0 * mb.H_EXP)
    push_peak = float(np.max(s))

    # (2) calibration protocol, cyclic
    mesh = build()
    hd = h._build_two_stage(params, K, mesh, "B")
    drift, shear, status, _ = mb.cyclic(mesh, hd, h.PROTOCOL, reach_frac=1.0)
    drift, shear = np.asarray(drift, float), np.asarray(shear, float)
    ends = half_cycle_ends(drift)
    if len(ends) < 4:
        raise RuntimeError(f"{key}: only {len(ends)} half-cycles completed ({status})")
    e3, e4 = ends[2], ends[3]                  # ends of the second-cycle half-cycles
    m = dict(Vpos=float(shear.max()), Vneg=float(shear.min()),
             V2pos=float(shear[e3]), V2neg=float(shear[e4]),
             push_peak=push_peak, push_K0=float(push_K0),
             n_links=len(mesh.interfaces), status=status)
    m["asym"] = 100.0 * (abs(m["Vpos"]) - abs(m["Vneg"])) / abs(m["Vneg"])

    with open(os.path.join(OUT, f"mesh_check_{key}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "drift_pct", "shear_kN"])
        for i, (x, v) in enumerate(zip(drift, shear)):
            w.writerow([i, f"{x:.6f}", f"{v:.4f}"])
    with open(os.path.join(OUT, f"mesh_check_{key}_metrics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mesh"] + list(KEYS))
        w.writerow([key] + [m[k] for k in KEYS])
    print(f"[{key}] {label}: {m['n_links']} links | pushover peak {push_peak:.1f} kN, "
          f"K0 {push_K0:.1f} kN/mm ({st_p}) | cyclic V+ {m['Vpos']:.1f}, V- {m['Vneg']:.1f}, "
          f"asym {m['asym']:+.2f}%, 2nd-cycle {m['V2pos']:+.1f} / {m['V2neg']:+.1f} kN ({status})")
    return m


def summary():
    rows = {}
    for key in MESHES:
        p = os.path.join(OUT, f"mesh_check_{key}_metrics.csv")
        if os.path.exists(p):
            with open(p) as f:
                r = list(csv.DictReader(f))[0]
            rows[key] = {k: (r[k] if k == "status" else float(r[k])) for k in KEYS}
    if "base" not in rows:
        sys.exit("run 'base' first")
    b = rows["base"]
    lines = [["quantity", "base"] + [k for k in ("vert", "horiz") if k in rows]
             + [f"change {k} (%)" for k in ("vert", "horiz") if k in rows]]
    for k, name in (("push_peak", "pushover peak V (kN)"), ("push_K0", "pushover K0 (kN/mm)"),
                    ("Vpos", "cyclic V+ (kN)"), ("Vneg", "cyclic V- (kN)"),
                    ("asym", "push-pull asymmetry (%)"), ("V2pos", "2nd-cycle V at +0.36% (kN)"),
                    ("V2neg", "2nd-cycle V at -0.36% (kN)"), ("n_links", "links")):
        vals = [rows[x][k] for x in ("base", "vert", "horiz") if x in rows]
        ch = []
        for x in ("vert", "horiz"):
            if x in rows:
                if k == "asym":
                    ch.append(f"{rows[x][k] - b[k]:+.2f} pt")
                elif k == "n_links":
                    ch.append("")
                else:
                    ch.append(f"{100.0 * (rows[x][k] - b[k]) / abs(b[k]):+.2f}")
        lines.append([name] + [f"{v:.2f}" if k != "n_links" else f"{v:.0f}" for v in vals] + ch)
    for x in ("vert", "horiz"):
        if x in rows:
            mx, rms, vpk = history_difference(x)
            lines.append([f"whole history vs base, {x}: max |dV| (kN)", f"{mx:.1f}",
                          f"{100 * mx / vpk:.1f}% of base V+", f"RMS {rms:.1f} kN",
                          f"{100 * rms / vpk:.1f}%"] + [""] * (len(lines[0]) - 5))
    with open(os.path.join(OUT, "mesh_check_summary.csv"), "w", newline="") as f:
        csv.writer(f).writerows(lines)
    width = [max(len(r[i]) for r in lines) for i in range(len(lines[0]))]
    for r in lines:
        print("  ".join(c.rjust(wd) if i else c.ljust(wd) for i, (c, wd) in enumerate(zip(r, width))))
    for x, r in rows.items():
        print(f"status {x}: {r['status']}")


if args.what == "summary":
    summary()
elif args.what == "all":
    for key in MESHES:
        run(key)
    summary()
else:
    run(args.what)
