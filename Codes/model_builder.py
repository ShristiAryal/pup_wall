

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import openseespy.opensees as ops
from matplotlib.patches import Rectangle

from interface_laws import (get_param, load_params, make_normal_material,
                            make_shear_material, make_shear_material_hybrid)

WALL_L = 2010.0          # mm
WALL_T = 200.0           # mm
N_COURSES = 11
N_COLS = 13              # half-module columns -> grid x = c*h, c = 0..13
H_HALF = WALL_L / N_COLS         # h = 154.615 mm (half-module, LED-pinned)
DY = 200.0               # course height (expanded unit)
H_MASONRY = N_COURSES * DY       # 2200 mm
H_EXP = 2250.0           # experimental wall height (drift normalisation)
BEAM_H = 200.0           # loading-beam depth (stiff quads)

H_M = 10.0               # mm, physical mortar joint thickness (spec §2)
HB_MODULE = 190.0        # mm, brick height in one homogenisation module
GAMMA = 9.0e-6           # N/mm^3 self-weight, hollow clay ~9 kN/m^3

WALL_CONFIG = {
    "PUP2": dict(sigma0=1.05, H0_over_H=0.75),   # MPa / -
}

E_BEAM_FACTOR = 50.0     # loading beam E = 50 x E_b (spec §7)
TRUSS_EA = 2.0e10        # N — lever trusses (>> wall lateral stiffness)

TARGET_DRIFT = 0.6       # % — pushover target (PUP2 fails well before this)
DSTEP = 0.05             # mm per DisplacementControl step at the lever node
MAX_STEPS = 2000

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "results" / "figures"

QUIET_SOLVER = False

class _fd_silence:
    
    def __enter__(self):
        self._saved = None
        if not QUIET_SOLVER:
            return self
        import os
        import sys
        sys.stdout.flush()
        self._saved = os.dup(1)
        self._devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(self._devnull, 1)
        return self

    def __exit__(self, *exc):
        if self._saved is None:
            return False
        import os
        import sys
        sys.stdout.flush()
        os.dup2(self._saved, 1)
        os.close(self._saved)
        os.close(self._devnull)
        return False


def tag(course, brick, subcol, corner):
    return 1_000_000 * course + 10_000 * brick + 100 * subcol + corner

def course_layout(course):
    
    bricks, col = [], 0
    if course % 2 == 1:                       
        bricks.append((0, 0, 1))
        col = 1
        idx = 1
        while col < N_COLS:
            bricks.append((idx, col, 2))
            col += 2
            idx += 1
    else:                                     
        idx = 0
        while col < N_COLS - 1:
            bricks.append((idx, col, 2))
            col += 2
            idx += 1
        bricks.append((idx, N_COLS - 1, 1))
    return bricks

class Mesh:
    def __init__(self):
        self.nodes = {}          
        self.brick_quads = []
        self.beam_quads = []
        self.foundation_nodes = {}
        self.interfaces = []     
        self.bricks = {}         

    def add_node(self, t, x, y):
        assert t not in self.nodes, f"duplicate tag {t}"
        self.nodes[t] = (float(x), float(y))

def _brick_edge_nodes(course, brick, col_start, ncols):
    
    bottom, top = {}, {}
    if ncols == 2:               
        bottom[col_start] = [tag(course, brick, 0, 1)]
        bottom[col_start + 1] = [tag(course, brick, 0, 2),
                                 tag(course, brick, 1, 1)]
        bottom[col_start + 2] = [tag(course, brick, 1, 2)]
        top[col_start] = [tag(course, brick, 0, 4)]
        top[col_start + 1] = [tag(course, brick, 0, 3),
                              tag(course, brick, 1, 4)]
        top[col_start + 2] = [tag(course, brick, 1, 3)]
    else:                        
        bottom[col_start] = [tag(course, brick, 0, 1)]
        bottom[col_start + 1] = [tag(course, brick, 0, 2)]
        top[col_start] = [tag(course, brick, 0, 4)]
        top[col_start + 1] = [tag(course, brick, 0, 3)]
    return bottom, top

def _trib_cols(a, b):
    if b <= a:
        return {}
    w = {c: 1.0 for c in range(a, b + 1)}
    w[a] = 0.5
    w[b] = 0.5
    return w

def build_geometry():
    m = Mesh()

    for course in range(1, N_COURSES + 1):
        y0, y1 = (course - 1) * DY, course * DY
        for brick, c0, ncols in course_layout(course):
            x_l, x_r = c0 * H_HALF, (c0 + ncols) * H_HALF
            if ncols == 2:
                x_m = (c0 + 1) * H_HALF
                for sub, (xa, xb) in enumerate(((x_l, x_m), (x_m, x_r))):
                    m.add_node(tag(course, brick, sub, 1), xa, y0)
                    m.add_node(tag(course, brick, sub, 2), xb, y0)
                    m.add_node(tag(course, brick, sub, 3), xb, y1)
                    m.add_node(tag(course, brick, sub, 4), xa, y1)
                    m.brick_quads.append(
                        ([tag(course, brick, sub, k) for k in (1, 2, 3, 4)],
                         course, brick, sub))
            else:
                m.add_node(tag(course, brick, 0, 1), x_l, y0)
                m.add_node(tag(course, brick, 0, 2), x_r, y0)
                m.add_node(tag(course, brick, 0, 3), x_r, y1)
                m.add_node(tag(course, brick, 0, 4), x_l, y1)
                m.brick_quads.append(
                    ([tag(course, brick, 0, k) for k in (1, 2, 3, 4)],
                     course, brick, 0))
            bot, top = _brick_edge_nodes(course, brick, c0, ncols)
            m.bricks[(course, brick)] = dict(col_start=c0, ncols=ncols,
                                             bottom=bot, top=top)

    for c in range(N_COLS + 1):
        t = tag(0, c, 0, 1)
        m.add_node(t, c * H_HALF, 0.0)
        m.foundation_nodes[c] = t

    for c in range(N_COLS + 1):
        m.add_node(tag(12, c, 0, 1), c * H_HALF, H_MASONRY)
        m.add_node(tag(12, c, 0, 4), c * H_HALF, H_MASONRY + BEAM_H)
    for c in range(N_COLS):
        m.beam_quads.append(([tag(12, c, 0, 1), tag(12, c + 1, 0, 1),
                              tag(12, c + 1, 0, 4), tag(12, c, 0, 4)], 12, c, 0))

    def add_iface(family, nI, nJ, area, normal_dir, meta):
        m.interfaces.append(dict(family=family, nI=nI, nJ=nJ, area=area,
                                 normal_dir=normal_dir,
                                 shear_dir=1 if normal_dir == 2 else 2,
                                 meta=meta))

    for (course, brick), info in m.bricks.items():
        if info["ncols"] == 2:
            a = 0.5 * DY * WALL_T
            add_iface("middle", tag(course, brick, 0, 2),
                      tag(course, brick, 1, 1), a, 1, (course, brick, "bot"))
            add_iface("middle", tag(course, brick, 0, 3),
                      tag(course, brick, 1, 4), a, 1, (course, brick, "top"))

    for course in range(1, N_COURSES + 1):
        bricks = course_layout(course)
        for (b1, c1, n1), (b2, c2, n2) in zip(bricks[:-1], bricks[1:]):
            a = 0.5 * DY * WALL_T
            add_iface("head", tag(course, b1, 1 if n1 == 2 else 0, 2),
                      tag(course, b2, 0, 1), a, 1, (course, b1, b2, "bot"))
            add_iface("head", tag(course, b1, 1 if n1 == 2 else 0, 3),
                      tag(course, b2, 0, 4), a, 1, (course, b1, b2, "top"))

    def bed_between(course_up, lower_bricks_edges, joint_name):
        for brick, c0, ncols in course_layout(course_up):
            up = m.bricks[(course_up, brick)]["bottom"]
            for lb_meta, ltop, lc0, lnc in lower_bricks_edges:
                a, b = max(c0, lc0), min(c0 + ncols, lc0 + lnc)
                for col, w in _trib_cols(a, b).items():
                    ups, lows = up[col], ltop[col]
                    area = w * H_HALF * WALL_T / (len(ups) * len(lows))
                    for u in ups:
                        for lo in lows:
                            add_iface(joint_name, lo, u, area, 2,
                                      (course_up, brick, lb_meta, col))

    
    found_top = {c: [t] for c, t in m.foundation_nodes.items()}
    bed_between(1, [("foundation", found_top, 0, N_COLS)], "base")
    
    for course in range(2, N_COURSES + 1):
        lowers = [((course - 1, b), m.bricks[(course - 1, b)]["top"], c0, nc)
                  for b, c0, nc in course_layout(course - 1)]
        bed_between(course, lowers, "bed")
    
    beam_bot = {c: [tag(12, c, 0, 1)] for c in range(N_COLS + 1)}
    for brick, c0, ncols in course_layout(N_COURSES):
        topn = m.bricks[(N_COURSES, brick)]["top"]
        for col, w in _trib_cols(c0, c0 + ncols).items():
            ups = beam_bot[col]
            lows = topn[col]
            area = w * H_HALF * WALL_T / (len(ups) * len(lows))
            for u in ups:
                for lo in lows:
                    m.interfaces.append(dict(
                        family="top", nI=lo, nJ=u, area=area, normal_dir=2,
                        shear_dir=1, meta=(N_COURSES, brick, "beam", col)))

    return m

def verify(m):
    fam_area = {}
    for f in m.interfaces:
        fam_area[f["family"]] = fam_area.get(f["family"], 0.0) + f["area"]

    joint_area = WALL_L * WALL_T
    for fam, n_levels in (("base", 1), ("top", 1), ("bed", N_COURSES - 1)):
        expect = n_levels * joint_area
        got = fam_area[fam]
        assert abs(got - expect) < 1e-6 * expect, (fam, got, expect)

    n_head = sum(1 for f in m.interfaces if f["family"] == "head") // 2
    assert n_head == 6 * N_COURSES, n_head
    assert abs(fam_area["head"] - 6 * N_COURSES * DY * WALL_T) < 1e-6

    assert abs(fam_area["middle"] - 6 * N_COURSES * DY * WALL_T) < 1e-6

    for f in m.interfaces:
        xi, yi = m.nodes[f["nI"]]
        xj, yj = m.nodes[f["nJ"]]
        assert abs(xi - xj) < 1e-9 and abs(yi - yj) < 1e-9, f

    counts = {fam: sum(1 for f in m.interfaces if f["family"] == fam)
              for fam in fam_area}
    print("invariants OK  | interface counts:", counts)
    print("               | areas per family [m2]:",
          {k: round(v / 1e6, 3) for k, v in fam_area.items()})
    print(f"               | nodes = {len(m.nodes)}, brick quads = "
          f"{len(m.brick_quads)}, beam quads = {len(m.beam_quads)}, "
          f"interfaces = {len(m.interfaces)}")

def plot_mesh(m, led_overlay=True, fname="mesh_pup2_led_overlay.png"):
    fig, ax = plt.subplots(figsize=(9, 11))
    for quad, course, brick, sub in m.brick_quads:
        (x1, y1), (x2, _), (_, y3), _ = [m.nodes[t] for t in quad]
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y3 - y1, facecolor="#c96",
                               edgecolor="#a77", linewidth=0.4, alpha=0.8))
    for (course, brick), info in m.bricks.items():
        x1 = info["col_start"] * H_HALF
        w = info["ncols"] * H_HALF
        y1 = (course - 1) * DY
        ax.add_patch(Rectangle((x1, y1), w, DY, facecolor="none",
                               edgecolor="k", linewidth=1.2))
    for quad, *_ in m.beam_quads:
        (x1, y1), (x2, _), (_, y3), _ = [m.nodes[t] for t in quad]
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y3 - y1, facecolor="#999",
                               edgecolor="k", linewidth=0.6))
    ax.plot([0, WALL_L], [0, 0], "k-", linewidth=3)          
    for f in m.interfaces:                                    
        x, y = m.nodes[f["nI"]]
        ax.plot(x, y, ".", color="b", markersize=2)

    if led_overlay:
        try:
            from optical_data import load_optical
            opt = load_optical("PUP2")
            ref = (opt.dropna(subset=["x", "y"]).sort_values("LS")
                      .groupby(["C", "R"], as_index=False).first())

            ax.plot(ref["x"] + WALL_L / 2, ref["y"], "r+", markersize=6,
                    label="LED markers (PUP2)")
            ax.legend(loc="upper right")
        except Exception as e:
            print(f"LED overlay skipped ({type(e).__name__}: {e})")

    ax.set_aspect("equal")
    ax.set_xlim(-100, WALL_L + 100)
    ax.set_ylim(-100, H_MASONRY + BEAM_H + 100)
    ax.set_title("PUP mesh: expanded units, interface points (blue), "
                 "LED grid (red)")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / fname
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print("figure saved:", out)
    plt.close(fig)

def derive_stiffnesses(params, verbose=True):
    
    E_b = get_param(params, "E_b")
    nu_b = get_param(params, "nu_brick")
    E_mas = get_param(params, "E_masonry")
    G_mas = get_param(params, "G_masonry")

    G_b = E_b / (2.0 * (1.0 + nu_b))
    denom_E = (HB_MODULE + H_M) / E_mas - HB_MODULE / E_b
    denom_G = (HB_MODULE + H_M) / G_mas - HB_MODULE / G_b
    assert denom_E > 0 and denom_G > 0, "homogenisation denominators <= 0"
    E_m = H_M / denom_E
    G_m = H_M / denom_G

    def kn_of(Em):
        return Em * E_b / (H_M * (E_b - Em))

    def ks_of(Gm):
        return Gm * G_b / (H_M * (G_b - Gm))

    K = dict(
        kn_bed=kn_of(E_m), ks_bed=ks_of(G_m),
        kn_head=kn_of(E_m / 3.0), ks_head=ks_of(G_m / 3.0),
        kn_mid=400.0, ks_mid=400.0,
        E_m=E_m, G_m=G_m, G_b=G_b,
    )
    if verbose:
        print("derive_stiffnesses (Wilding Eqs. 2-6, our inputs):")
        print(f"  E_b = {E_b:.0f}  nu_b = {nu_b}  E_mas = {E_mas:.0f}  "
              f"G_mas = {G_mas:.0f}  h_m = {H_M}")
        print(f"  E_m = {E_m:7.2f}  G_m = {G_m:6.2f}  G_b = {G_b:7.1f}  MPa")
        print(f"  bed : k_n = {K['kn_bed']:6.2f}  k_s = {K['ks_bed']:5.2f} "
              "N/mm3   (Wilding Table 3: 25.4 / 5.54)")
        print(f"  head: k_n = {K['kn_head']:6.2f}  k_s = {K['ks_head']:5.2f} "
              "N/mm3   (Wilding Table 3: 11.1 / 2.44)")
        print(f"  mid : k_n = {K['kn_mid']:6.1f}  k_s = {K['ks_mid']:5.1f} "
              "N/mm3   ('very high' prescription)")
    assert 0.6 < K["kn_bed"] / 25.4 < 1.4 and 0.6 < K["ks_bed"] / 5.54 < 1.4
    return K


def family_material_params(params, K):
    
    bed = dict(
        f_t=get_param(params, "f_t_joint"), G_fI=get_param(params, "G_fI"),
        c=get_param(params, "c"), mu_p=get_param(params, "mu_peak"),
        mu_r=get_param(params, "mu_res"), G_fII=get_param(params, "G_fII"),
        k_n=K["kn_bed"], k_s=K["ks_bed"])
    head = dict(
        f_t=get_param(params, "f_t_head"),
        G_fI=get_param(params, "G_fI_head"),
        c=get_param(params, "c_head"), mu_p=get_param(params, "mu_peak"),
        mu_r=get_param(params, "mu_res"),
        G_fII=get_param(params, "G_fII_head"),
        k_n=K["kn_head"], k_s=K["ks_head"])
    mid = dict(
        f_t=get_param(params, "f_t_brick"),
        G_fI=get_param(params, "G_fI_brick"),
        c=get_param(params, "c_brick"), mu_p=get_param(params, "mu_brick"),
        mu_r=get_param(params, "mu_brick"),
        G_fII=get_param(params, "G_fII_brick"),
        k_n=K["kn_mid"], k_s=K["ks_mid"])
    return {"base": bed, "bed": bed, "top": bed, "head": head, "middle": mid}

def build_opensees_model(mesh, params, K, wall="PUP2", sigma_map=None,
                         shear_law="A"):
    cfg = WALL_CONFIG[wall]
    fam = family_material_params(params, K)
    f_u = get_param(params, "f_u")
    E_b = get_param(params, "E_b")
    nu_b = get_param(params, "nu_brick")

    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 2)

    for t, (x, y) in mesh.nodes.items():
        ops.node(t, x, y)
    for t in mesh.foundation_nodes.values():
        ops.fix(t, 1, 1)

    ops.nDMaterial("ElasticIsotropic", 1, E_b, nu_b)
    ops.nDMaterial("ElasticIsotropic", 2, E_BEAM_FACTOR * E_b, nu_b)
    ele = 1
    for quad, *_ in mesh.brick_quads:
        ops.element("quad", ele, *quad, WALL_T, "PlaneStress", 1)
        ele += 1
    ele = 500
    for quad, *_ in mesh.beam_quads:
        ops.element("quad", ele, *quad, WALL_T, "PlaneStress", 2)
        ele += 1

    H0 = cfg["H0_over_H"] * H_EXP
    lever = tag(13, 0, 0, 1)
    ops.node(lever, WALL_L / 2.0, H0)
    ops.uniaxialMaterial("Elastic", 5, TRUSS_EA)   
    bl, br = tag(12, 0, 0, 4), tag(12, N_COLS, 0, 4)
    ops.element("Truss", 90001, lever, bl, 1.0, 5)
    ops.element("Truss", 90002, lever, br, 1.0, 5)

    sigma0 = cfg["sigma0"]

    dmg1 = get_param(params, "damage1")
    dmg2 = get_param(params, "damage2")
    iface = []
    for i, f in enumerate(mesh.interfaces):
        p = fam[f["family"]]
        if sigma_map is not None:
            sigma_n = sigma_map[i]
        else:                       # provisional (stage 1 only)
            sigma_n = sigma0 if f["normal_dir"] == 2 else 0.0
        mn, ms = 10000 + 2 * i, 10001 + 2 * i
        tp, _ = make_normal_material(mn, p["f_t"], p["G_fI"], f_u,
                                     p["k_n"], area=f["area"],
                                     damage1=dmg1, damage2=dmg2)
        et = 100000 + i
        if shear_law == "B":
            
            ms_fric = 300000 + i
            fp, _ = make_shear_material_hybrid(
                ms, ms_fric, p["c"], p["mu_r"], sigma_n, p["G_fII"],
                p["k_s"], area=f["area"], damage1=dmg1, damage2=dmg2)
            sd = f["shear_dir"]
            nd = f["normal_dir"]
            
            ops.element("zeroLength", et, f["nI"], f["nJ"],
                        "-mat", ms, ms_fric, mn, "-dir", sd, sd, nd)
        else:
            
            fp, _ = make_shear_material(ms, p["c"], p["mu_p"], p["mu_r"],
                                        sigma_n, p["G_fII"], p["k_s"],
                                        area=f["area"],
                                        damage1=dmg1, damage2=dmg2)
            mats = {f["normal_dir"]: mn, f["shear_dir"]: ms}
            ops.element("zeroLength", et, f["nI"], f["nJ"],
                        "-mat", mats[1], mats[2], "-dir", 1, 2)

        iface.append(dict(ele=et, idx=i, d1_n=tp[0][1], d1_s=fp[0][1],
                          **{k: f[k] for k in
                             ("family", "nI", "nJ", "area", "normal_dir",
                              "shear_dir")}))
    return dict(iface=iface, lever=lever, cfg=cfg)

def apply_gravity(mesh, cfg, n_steps=10):
    """Pattern 1: axial N = sigma0*L*T on beam top (trapezoid over columns)
    + brick self-weight. LoadControl to full, then loadConst."""
    N_total = cfg["sigma0"] * WALL_L * WALL_T
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    for c in range(N_COLS + 1):
        w = 0.5 if c in (0, N_COLS) else 1.0
        ops.load(tag(12, c, 0, 4), 0.0, -N_total * w / N_COLS)
    for quad, *_ in mesh.brick_quads:

        (x1, y0), (x2, _), (_, y3), _ = [mesh.nodes[t] for t in quad]
        wgt = GAMMA * abs(x2 - x1) * abs(y3 - y0) * WALL_T
        for t in quad:
            ops.load(t, 0.0, -wgt / 4.0)

    ops.constraints("Plain")
    ops.numberer("RCM")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1.0e-8, 100, 0)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 1.0 / n_steps)
    ops.analysis("Static")
    if ops.analyze(n_steps) != 0:
        raise RuntimeError("gravity + axial stage failed to converge")
    ops.loadConst("-time", 0.0)
    return N_total


def harvest_sigma(mesh, handles):
    
    sigma_map = {}
    comp_base = 0.0
    for r in handles["iface"]:
        F = ops.eleForce(r["ele"])
        N_tension = F[2 + (r["normal_dir"] - 1)]
        sig = max(-N_tension, 0.0) / r["area"]
        sigma_map[r["idx"]] = sig
        if r["family"] == "base":
            comp_base += max(-N_tension, 0.0)
    return sigma_map, comp_base

_LADDER = (("Newton", False, 1.0e-7),
           ("ModifiedNewton", True, 1.0e-7),   # -initial
           ("KrylovNewton", False, 1.0e-7),
           ("Newton", False, 1.0e-6),
           ("KrylovNewton", False, 1.0e-5))


# Up to 12 halvings of a failed step (8 until the revision, Decision 025): on Windows,
# one step of PUP3's recorded protocol needs 9. A run that completes with 8 halvings
# gives identical results with 12.
def _try_step(step_mm, lever, depth=0, max_depth=12, log=None):
    
    ops.integrator("DisplacementControl", lever, 1, step_mm)
    disp_ceiling = 1.0e3 * abs(step_mm) + 1.0e3   # mm; blow-up sentinel
    for name, initial, tol in _LADDER:
        ops.test("NormDispIncr", tol, 200, 0)
        if initial:
            ops.algorithm(name, "-initial")
        else:
            ops.algorithm(name)
        with _fd_silence():
            ok = (ops.analyze(1) == 0)
        if ok:

            u = ops.nodeDisp(lever, 1)
            if not np.isfinite(u) or abs(u) > disp_ceiling:
                ok = False
                if log is not None:
                    log.append(f"REJECT diverged {name} tol={tol:g} "
                               f"(depth {depth}, u={u:.3g}) -> bisect")
        if ok:
            if log is not None and (name != "Newton" or tol != 1.0e-7):
                log.append(f"ok via {name} tol={tol:g} "
                           f"(depth {depth}, step {step_mm:+.4f})")
            ops.algorithm("Newton")
            ops.test("NormDispIncr", 1.0e-7, 200, 0)
            return True

    if depth >= max_depth:
        if log is not None:
            log.append(f"BISECTION EXHAUSTED depth {depth} step {step_mm:+.5f}")
        ops.algorithm("Newton")
        ops.test("NormDispIncr", 1.0e-7, 200, 0)
        return False
    if log is not None:
        log.append(f"bisect {step_mm:+.4f} -> {step_mm/2:+.4f} "
                   f"(depth {depth}->{depth+1})")
    ok = (_try_step(step_mm / 2.0, lever, depth + 1, max_depth, log) and
          _try_step(step_mm / 2.0, lever, depth + 1, max_depth, log))
    ops.algorithm("Newton")
    ops.test("NormDispIncr", 1.0e-7, 200, 0)
    return ok


def pushover(mesh, handles, target_drift=TARGET_DRIFT, dstep=DSTEP):
    
    lever = handles["lever"]
    beam_row = [tag(12, c, 0, 1) for c in range(N_COLS + 1)]

    ops.timeSeries("Linear", 2)
    ops.pattern("Plain", 2, 2)
    ops.load(lever, 1.0, 0.0)
    ops.test("NormDispIncr", 1.0e-7, 100, 0)
    ops.algorithm("Newton")

    drift, shear = [0.0], [0.0]
    status = "target reached"
    for step in range(MAX_STEPS):
        if not _try_step(dstep, lever):
            status = (f"non-convergence at drift {drift[-1]:.3f}% "
                      "(Day 5 wrapper territory)")
            break
        u_top = float(np.mean([ops.nodeDisp(t, 1) for t in beam_row]))
        ops.reactions()
        V = -sum(ops.nodeReaction(t)[0]
                 for t in mesh.foundation_nodes.values())
        drift.append(100.0 * u_top / H_EXP)
        shear.append(V / 1000.0)              # kN
        if drift[-1] >= target_drift:
            break
    else:
        status = "MAX_STEPS reached"
    return np.asarray(drift), np.asarray(shear), status


_REVERSAL_RAMP = (0.1, 0.2, 0.4, 0.7)  


def cyclic(mesh, handles, peaks_pct, dstep=DSTEP, reversal_ramp=_REVERSAL_RAMP,
           reach_frac=0.5):
    
    lever = handles["lever"]
    beam_row = [tag(12, c, 0, 1) for c in range(N_COLS + 1)]

    ops.timeSeries("Linear", 3)
    ops.pattern("Plain", 3, 3)
    ops.load(lever, 1.0, 0.0)

    def _u_drift():
        u_top = float(np.mean([ops.nodeDisp(t, 1) for t in beam_row]))
        return 100.0 * u_top / H_EXP

    def _shear():
        ops.reactions()
        V = -sum(ops.nodeReaction(t)[0] for t in mesh.foundation_nodes.values())
        return V / 1000.0

    dstep_pct = dstep / (H_EXP / 100.0)      

    reach_tol = reach_frac * dstep_pct

    drift, shear = [_u_drift()], [_shear()]
    log, status = [], "sequence complete"
    total_steps = 0
    for target in peaks_pct:
        log.append(f"--- half-cycle -> {target:+.3f}% "
                   f"(from {drift[-1]:+.3f}%) ---")
        since_rev = 0                 
        while total_steps < MAX_STEPS:
            cur = drift[-1]
            remaining = target - cur
            if abs(remaining) <= reach_tol:      
                break
            sgn = 1.0 if remaining > 0 else -1.0

            frac = (reversal_ramp[since_rev]
                    if since_rev < len(reversal_ramp) else 1.0)
            base_step = dstep * frac                          # mm
            remaining_mm = abs(remaining) * (H_EXP / 100.0)   # mm

            step_mm = sgn * min(base_step, remaining_mm)
            if not _try_step(step_mm, lever, log=log):
                status = (f"non-convergence at drift {drift[-1]:+.3f}% "
                          f"heading to {target:+.3f}%")
                _dump_log(log)
                return (np.asarray(drift), np.asarray(shear), status, log)
            drift.append(_u_drift())
            shear.append(_shear())
            total_steps += 1
            since_rev += 1
        else:
            status = "MAX_STEPS reached"
            break
    _dump_log(log)
    return np.asarray(drift), np.asarray(shear), status, log

def _dump_log(log, head=14):
    events = [e for e in log if not e.startswith("---")]
    heads = [e for e in log if e.startswith("---")]
    print(f"    [cyclic: {len(heads)} half-cycles, "
          f"{len(events)} wrapper-recovery events]")
    for e in log[:head]:
        print("     " + e)
    if len(log) > head:
        print(f"     ... (+{len(log)-head} more log lines)")

def damage_state(handles):
    """Classify each interface at the current (final) state."""
    out = []
    for r in handles["iface"]:
        dn = ops.nodeDisp(r["nJ"], r["normal_dir"]) - \
            ops.nodeDisp(r["nI"], r["normal_dir"])
        ds = ops.nodeDisp(r["nJ"], r["shear_dir"]) - \
            ops.nodeDisp(r["nI"], r["shear_dir"])
        out.append(dict(r, opened=dn > 1.001 * r["d1_n"],
                        sheared=abs(ds) > 1.001 * r["d1_s"]))
    return out

def plot_pushover(drift, shear, status, fname="day4_pushover_pup2.png"):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(drift, shear, lw=1.6)
    i_pk = int(np.argmax(shear))
    ax.plot(drift[i_pk], shear[i_pk], "o", color="crimson",
            label=f"peak {shear[i_pk]:.0f} kN @ {drift[i_pk]:.3f}%")
    ax.set_xlabel("top drift [%]  (beam row / H = 2250 mm)")
    ax.set_ylabel("base shear V [kN]")
    ax.set_title(f"PUP2 monotonic pushover — Day 4 ({status})")
    ax.grid(alpha=0.3)
    ax.legend()

    try:
        from benchmarks import backbone   
    except Exception:
        pass
    fig.tight_layout()
    fig.savefig(FIG_DIR / fname, dpi=200)
    plt.close(fig)
    print("figure saved:", FIG_DIR / fname)


def plot_damage(mesh, dmg, scale=50.0, fname="day4_deformed_damage.png"):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 11))
    for quad, *_ in mesh.brick_quads + mesh.beam_quads:
        xy = np.array([[mesh.nodes[t][0] + scale * ops.nodeDisp(t, 1),
                        mesh.nodes[t][1] + scale * ops.nodeDisp(t, 2)]
                       for t in quad] + [[0, 0]])
        xy[-1] = xy[0]
        ax.plot(xy[:, 0], xy[:, 1], "-", color="#999", lw=0.5)
    for r in dmg:
        x, y = mesh.nodes[r["nI"]]
        x += scale * ops.nodeDisp(r["nI"], 1)
        y += scale * ops.nodeDisp(r["nI"], 2)
        if r["sheared"] and r["opened"]:
            ax.plot(x, y, "s", color="purple", ms=4)
        elif r["sheared"]:
            ax.plot(x, y, "o", color="crimson", ms=3.5)
        elif r["opened"]:
            ax.plot(x, y, "^", color="royalblue", ms=3.5)
    ax.plot([], [], "o", color="crimson", label="shear-yielded")
    ax.plot([], [], "^", color="royalblue", label="tension-opened")
    ax.plot([], [], "s", color="purple", label="both")
    ax.set_aspect("equal")
    ax.set_title(f"final state, deformations x{scale:.0f} — expected: "
                 "diagonal-ish band for PUP2")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / fname, dpi=200)
    plt.close(fig)
    print("figure saved:", FIG_DIR / fname)

def main(wall="PUP2", target_drift=TARGET_DRIFT, dstep=DSTEP, shear_law="A"):
    params = load_params()
    K = derive_stiffnesses(params)
    mesh = build_geometry()
    verify(mesh)
    plot_mesh(mesh)

    handles = build_opensees_model(mesh, params, K, wall=wall, sigma_map=None,
                                   shear_law=shear_law)
    N_total = apply_gravity(mesh, handles["cfg"])
    sigma_map, comp_base = harvest_sigma(mesh, handles)
    W_self = GAMMA * WALL_L * H_MASONRY * WALL_T   
    
    expect = N_total + W_self
    err = abs(comp_base - expect) / expect
    print(f"stage 1: base compression = {comp_base/1e3:.1f} kN vs "
          f"N + W = {expect/1e3:.1f} kN  (err {100*err:.2f}%)")
    assert err < 0.005, "base equilibrium check failed — sign convention?"
    bed_sig = [s for i, s in sigma_map.items()
               if mesh.interfaces[i]["family"] in ("base", "bed", "top")]
    print(f"         sigma_n over horizontal joints: min {min(bed_sig):.3f} "
          f"/ mean {np.mean(bed_sig):.3f} / max {max(bed_sig):.3f} MPa "
          f"(nominal sigma0 = {handles['cfg']['sigma0']:.2f})")

    handles = build_opensees_model(mesh, params, K, wall=wall,
                                   sigma_map=sigma_map, shear_law=shear_law)
    apply_gravity(mesh, handles["cfg"])
    _, comp_base2 = harvest_sigma(mesh, handles)
    print(f"stage 2: gravity re-run OK, base compression "
          f"{comp_base2/1e3:.1f} kN")

    # ---- monotonic pushover ----------------------------------------------
    drift, shear, status = pushover(mesh, handles, target_drift=target_drift,
                                    dstep=dstep)
    i_pk = int(np.argmax(shear))
    n0 = min(5, len(drift) - 1)
    K0 = (shear[n0] - shear[0]) / ((drift[n0] - drift[0]) / 100.0 * H_EXP) \
        if n0 > 0 else float("nan")
    print("=" * 68)
    print(f"pushover [shear_law={shear_law}]: {status}")
    print(f"  peak V = {shear[i_pk]:.1f} kN at drift {drift[i_pk]:.3f}%  "
          f"(end: {shear[-1]:.1f} kN at {drift[-1]:.3f}%)")
    print(f"  initial stiffness K0 = {K0:.1f} kN/mm  "
          "(compare vs benchmarks.py experimental K, ±30% gate, spec §9.3)")
    dmg = damage_state(handles)
    n_sh = sum(d["sheared"] for d in dmg)
    n_op = sum(d["opened"] for d in dmg)
    print(f"  interfaces shear-yielded: {n_sh}, tension-opened: {n_op} "
          f"(of {len(dmg)})")
    plot_pushover(drift, shear, status)
    plot_damage(mesh, dmg)
    return drift, shear


if __name__ == "__main__":
    main()
