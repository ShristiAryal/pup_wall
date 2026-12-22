
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openseespy.opensees as ops
import pandas as pd

_trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))

REPO_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = REPO_ROOT / "docs" / "material_properties.csv"
FIG_DIR = REPO_ROOT / "results" / "figures"


ENERGY_TOL = 0.03


K_N_BED = 25.4   # N/mm^3
K_S_BED = 5.54   # N/mm^3

def load_params(csv_path=CSV_PATH):
    
    df = pd.read_csv(csv_path)
    out = {}
    for _, row in df.iterrows():
        sym = str(row["symbol"]).strip()
        val = row["value"]
        pri = row["prior"]
        if pd.notna(val):
            out[sym] = float(val)
        elif pd.notna(pri):
            out[sym] = float(pri)
        
    return out


def get_param(params, symbol):
    if symbol not in params:
        raise KeyError(
            f"'{symbol}' has neither value nor prior in {CSV_PATH.name} — "
            "fill the prior column before running (Decision 004 addendum)."
        )
    return params[symbol]

def _softening_points(delta1, peak, base, area_soft):
    
    if area_soft <= 0:
        raise ValueError("softening area budget must be positive")
    a = area_soft / peak            
    delta2 = delta1 + a
    delta3 = delta1 + 3.0 * a
    s2 = base + peak / 3.0
    s3 = base + max(1e-3 * peak, 1e-6)   
    return delta2, s2, delta3, s3


def mode_i_backbone(f_t, G_fI, k_n):
    
    delta1 = f_t / k_n
    A_el = 0.5 * f_t * delta1
    if A_el >= G_fI:
        raise ValueError("elastic energy exceeds G_fI — check k_n / f_t units")
    d2, s2, d3, s3 = _softening_points(delta1, f_t, 0.0, G_fI - A_el)
    return [(f_t, delta1), (s2, d2), (s3, d3)]


def mode_i_compression_provisional(f_u, k_n):
    
    delta1 = f_u / k_n
    return [(-f_u, -delta1), (-0.95 * f_u, -3.0 * delta1),
            (-0.90 * f_u, -6.0 * delta1)]


def mode_ii_backbone(c, mu_peak, mu_res, sigma_n, G_fII, k_s):
    
    tau_p = c + mu_peak * sigma_n
    tau_r = mu_res * sigma_n
    excess = tau_p - tau_r
    if excess <= 0:
        raise ValueError("tau_p <= tau_r: no softening branch to construct")
    delta1 = tau_p / k_s
    d2, s2, d3, s3 = _softening_points(delta1, excess, tau_r, G_fII)
    return [(tau_p, delta1), (s2, d2), (s3, d3)], tau_r

def make_normal_material(tag, f_t, G_fI, f_u, k_n, area=1.0, beta=1.0,
                         damage1=0.0, damage2=0.0):
    
    tp = [(s * area, e) for s, e in mode_i_backbone(f_t, G_fI, k_n)]
    cp = [(s * area, e) for s, e in mode_i_compression_provisional(f_u, k_n)]
    ops.uniaxialMaterial(
        "Hysteretic", tag,
        *tp[0], *tp[1], *tp[2],
        *cp[0], *cp[1], *cp[2],
        1.0, 1.0, damage1, damage2, beta,
    )
    return tp, cp


def make_shear_material(tag, c, mu_peak, mu_res, sigma_n, G_fII, k_s,
                        area=1.0, beta=1.0, damage1=0.0, damage2=0.0):
    
    pts, tau_r = mode_ii_backbone(c, mu_peak, mu_res, sigma_n, G_fII, k_s)
    fp = [(s * area, e) for s, e in pts]
    fn = [(-s, -e) for s, e in fp]
    ops.uniaxialMaterial(
        "Hysteretic", tag,
        *fp[0], *fp[1], *fp[2],
        *fn[0], *fn[1], *fn[2],
        1.0, 1.0, damage1, damage2, beta,
    )
    return fp, tau_r * area

def _fresh_joint():
    
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 2)
    ops.node(1, 0.0, 0.0)
    ops.node(2, 0.0, 0.0)
    ops.fix(1, 1, 1)


def _attach(mats_dirs):
    
    tags = [m for m, _ in mats_dirs]
    dirs = [d for _, d in mats_dirs]
    ops.element("zeroLength", 1, 1, 2, "-mat", *tags, "-dir", *dirs)


def _analysis_setup():
    ops.system("FullGeneral")
    ops.numberer("Plain")
    ops.constraints("Plain")
    ops.test("NormDispIncr", 1.0e-8, 200, 0)
    ops.algorithm("Newton")


def _run_disp_history(dof, targets, d_incr, record_dofs=(1, 2)):
    
    disp = {d: [ops.nodeDisp(2, d)] for d in record_dofs}
    force = {d: [-ops.eleForce(1)[d - 1]] for d in record_dofs}
    current = ops.nodeDisp(2, dof)
    for target in targets:
        n = max(1, int(round(abs(target - current) / d_incr)))
        step = (target - current) / n
        ops.integrator("DisplacementControl", 2, dof, step)
        ops.analysis("Static")
        for _ in range(n):
            ok = ops.analyze(1)
            if ok != 0:
                ops.algorithm("ModifiedNewton", "-initial")
                ok = ops.analyze(1)
                ops.algorithm("Newton")
            if ok != 0:
                raise RuntimeError(
                    f"single-joint rig failed to converge at "
                    f"u{dof} = {ops.nodeDisp(2, dof):.4f} mm"
                )
            for d in record_dofs:
                disp[d].append(ops.nodeDisp(2, d))
                
                force[d].append(-ops.eleForce(1)[d - 1])
        current = target
    return ({d: np.asarray(v) for d, v in disp.items()},
            {d: np.asarray(v) for d, v in force.items()})

def test_tension(params, cyclic=False):
    f_t = get_param(params, "f_t_joint")
    G_fI = get_param(params, "G_fI")
    f_u = get_param(params, "f_u")

    _fresh_joint()
    ops.fix(2, 1, 0)   
    tp, _ = make_normal_material(101, f_t, G_fI, f_u, K_N_BED)
    _attach([(101, 2)])
    _analysis_setup()

    
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 0.0, 1.0)

    d3 = tp[2][1]
    d_end = 1.15 * d3
    if cyclic:
        d_mid = 0.5 * (tp[0][1] + tp[1][1])       
        targets = [d_mid, 1e-4, d_end]
    else:
        targets = [d_end]
    disp, force = _run_disp_history(2, targets, d_incr=d3 / 400.0)
    return disp[2], force[2], tp


def test_shear(params, sigma_n, cyclic=False):
    c = get_param(params, "c")
    mu_p = get_param(params, "mu_peak")
    mu_r = get_param(params, "mu_res")
    G_fII = get_param(params, "G_fII")
    f_t = get_param(params, "f_t_joint")
    G_fI = get_param(params, "G_fI")
    f_u = get_param(params, "f_u")

    _fresh_joint()
    make_normal_material(101, f_t, G_fI, f_u, K_N_BED)
    fp, tau_r = make_shear_material(102, c, mu_p, mu_r, sigma_n, G_fII,
                                    K_S_BED)
    _attach([(102, 1), (101, 2)])
    _analysis_setup()


    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 0.0, -sigma_n)          
    ops.integrator("LoadControl", 0.1)
    ops.analysis("Static")
    if ops.analyze(10) != 0:
        raise RuntimeError("normal pre-compression stage failed")
    ops.loadConst("-time", 0.0)

    ops.timeSeries("Linear", 2)
    ops.pattern("Plain", 2, 2)
    ops.load(2, 1.0, 0.0)

    
    d3 = fp[2][1]
    d_end = 1.2 * d3
    if cyclic:
        d_mid = 0.5 * (fp[0][1] + fp[1][1])
        targets = [d_mid, 1e-4, d_end]
    else:
        targets = [d_end]
    disp, force = _run_disp_history(1, targets, d_incr=d3 / 400.0)
    return disp[1], force[1], fp, tau_r

def _monotonic_mask(u):
    
    return np.ones_like(u, dtype=bool)


def check_mode_i(u, f, G_fI, f_t):
    results = {}
    area = float(_trapz(f, u))
    results["G_fI measured [N/mm]"] = area
    results["G_fI target   [N/mm]"] = G_fI
    results["G_fI rel. err"] = abs(area - G_fI) / G_fI
    results["peak stress [MPa]"] = float(f.max())
    results["peak target [MPa]"] = f_t
    results["peak rel. err"] = abs(f.max() - f_t) / f_t
    ok = (results["G_fI rel. err"] < ENERGY_TOL
          and results["peak rel. err"] < 0.01)
    return ok, results


def check_mode_ii(u, f, G_fII, tau_p_target, tau_r, d3):
    results = {}
    i_pk = int(np.argmax(f))
    excess = f[i_pk:] - tau_r
    area = float(_trapz(excess, u[i_pk:]))
    results["G_fII measured [N/mm]"] = area
    results["G_fII target   [N/mm]"] = G_fII
    results["G_fII rel. err"] = abs(area - G_fII) / G_fII
    results["tau_p measured [MPa]"] = float(f.max())
    results["tau_p target   [MPa]"] = tau_p_target
    results["tau_p rel. err"] = abs(f.max() - tau_p_target) / tau_p_target
    tail = f[u > d3]
    plateau = float(tail.mean()) if tail.size else np.nan
    results["plateau measured [MPa]"] = plateau
    results["plateau target   [MPa]"] = tau_r
    results["plateau rel. err"] = (abs(plateau - tau_r) / tau_r
                                   if tail.size else np.inf)
    ok = (results["G_fII rel. err"] < ENERGY_TOL
          and results["tau_p rel. err"] < 0.01
          and results["plateau rel. err"] < 0.02)
    return ok, results


def report_cyclic(u, f, label):
    
    du = np.diff(u)
    turn = np.where(du < 0)[0]
    if not turn.size:
        print(f"    {label}: no unloading detected")
        return np.nan
    i_pk = int(turn[0])
    
    i_end = i_pk + int(np.argmin(u[i_pk:]))
    seg_u, seg_f = u[i_pk : i_end + 1], f[i_pk : i_end + 1]
    cross = np.where(seg_f <= 0.0)[0]
    if cross.size:
        j = cross[0]
        if j == 0:
            u_zero = float(seg_u[0])
        else:  
            f1, f2 = seg_f[j - 1], seg_f[j]
            u1, u2 = seg_u[j - 1], seg_u[j]
            u_zero = float(u1 + (0.0 - f1) * (u2 - u1) / (f2 - f1))
        print(f"    {label}: unloaded from u = {u[i_pk]:.4f} mm; "
              f"force crosses 0 at u = {u_zero:.4f} mm "
              f"(secant-to-origin -> 0.0000)")
        return u_zero
    print(f"    {label}: unloaded from u = {u[i_pk]:.4f} mm to "
          f"u = {seg_u[-1]:.4f} mm without force crossing 0 "
          f"(residual force there = {seg_f[-1]:.4f} MPa — secant-like)")
    return 0.0

def _plot(u, f, backbone_pts, title, fname, tau_r=None):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(u, f, lw=1.4, label="Hysteretic response")
    bu = [0.0] + [e for _, e in backbone_pts]
    bf = [0.0] + [s for s, _ in backbone_pts]
    ax.plot(bu, bf, "o--", ms=4, lw=0.9, label="design backbone")
    if tau_r is not None:
        ax.axhline(tau_r, ls=":", lw=0.9, color="k",
                   label=r"$\tau_r=\mu_{res}\,\sigma_n$")
    ax.set_xlabel("relative displacement [mm]")
    ax.set_ylabel("stress [MPa]  (unit tributary area)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / fname, dpi=200)
    plt.close(fig)


def main():
    params = load_params()
    G_fI = get_param(params, "G_fI")
    G_fII = get_param(params, "G_fII")
    f_t = get_param(params, "f_t_joint")
    c = get_param(params, "c")
    mu_p = get_param(params, "mu_peak")
    mu_r = get_param(params, "mu_res")

    sigma_n = 1.05  

    verdicts = {}

    print("=" * 68)
    print("TEST 1 — direct tension, monotonic (Mode-I / G_fI)")
    u, f, tp = test_tension(params, cyclic=False)
    ok, res = check_mode_i(u, f, G_fI, f_t)
    verdicts["T1 tension monotonic"] = ok
    for k, v in res.items():
        print(f"    {k:26s} {v:.5f}")
    _plot(u, f, tp, "Mode-I tension — monotonic", "day3_tension_mono.png")

    print("TEST 2 — direct tension, one unload-reload cycle")
    u, f, tp = test_tension(params, cyclic=True)
    report_cyclic(u, f, "tension")
    verdicts["T2 tension cyclic (observational)"] = True
    _plot(u, f, tp, "Mode-I tension — unload/reload (beta=1.0)",
          "day3_tension_cyclic.png")

    print("TEST 3 — shear under sigma_n = %.2f MPa, monotonic (Mode-II)"
          % sigma_n)
    u, f, fp, tau_r = test_shear(params, sigma_n, cyclic=False)
    tau_p_target = c + mu_p * sigma_n
    ok, res = check_mode_ii(u, f, G_fII, tau_p_target, tau_r, fp[2][1])
    verdicts["T3 shear monotonic"] = ok
    for k, v in res.items():
        print(f"    {k:26s} {v:.5f}")
    _plot(u, f, fp, "Mode-II shear — monotonic", "day3_shear_mono.png",
          tau_r=tau_r)

    print("TEST 4 — shear, one unload-reload cycle")
    u, f, fp, tau_r = test_shear(params, sigma_n, cyclic=True)
    report_cyclic(u, f, "shear")
    verdicts["T4 shear cyclic (observational)"] = True
    _plot(u, f, fp, "Mode-II shear — unload/reload (beta=1.0)",
          "day3_shear_cyclic.png", tau_r=tau_r)

    print("=" * 68)
    all_ok = all(verdicts.values())
    for name, ok in verdicts.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print("=" * 68)
    print("Concrete02 fallback decision: inspect day3_tension_cyclic.png —"
          "\n  if unloading/reloading shows spurious force overshoot or"
          "\n  non-physical crack re-closure, invoke the pre-authorised"
          "\n  fallback and log it under Decision 004.")
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()


def cohesive_backbone(c, G_fII, k_s):
    
    if c <= 0:
        raise ValueError("cohesion c must be > 0 for the cohesive spring")
    delta1 = c / k_s
    
    d2, s2, d3, s3 = _softening_points(delta1, c, 0.0, G_fII)
    return [(c, delta1), (s2, d2), (s3, d3)]


def make_shear_material_hybrid(tag_coh, tag_fric, c, mu, sigma_n, G_fII, k_s,
                               area=1.0, beta=1.0, damage1=0.0, damage2=0.0,
                               fric_frac=0.05):
    
    F_fric_stress = mu * sigma_n
    if F_fric_stress <= 0.0:
        F_fric_stress = 1e-9
    d_y = (c + F_fric_stress) / k_s
    k_s_coh = c / d_y                        # = k_s * c/(c+F_fric_stress)


    pts = cohesive_backbone(c, G_fII, k_s_coh)
    cp = [(s * area, e) for s, e in pts]
    cn = [(-s, -e) for s, e in cp]
    ops.uniaxialMaterial(
        "Hysteretic", tag_coh,
        *cp[0], *cp[1], *cp[2],
        *cn[0], *cn[1], *cn[2],
        1.0, 1.0, damage1, damage2, beta,
    )

    F_fric = F_fric_stress * area

    fp0 = (F_fric, d_y)
    fp1 = (F_fric, 100.0 * d_y)
    fp2 = (F_fric, 1.0e4 * d_y)
    fn0, fn1, fn2 = (-fp0[0], -fp0[1]), (-fp1[0], -fp1[1]), (-fp2[0], -fp2[1])
    ops.uniaxialMaterial(
        "Hysteretic", tag_fric,
        *fp0, *fp1, *fp2,
        *fn0, *fn1, *fn2,
        1.0, 1.0, 0.0, 0.0, beta,
    )
    return cp, F_fric


def coulomb_available():
    
    return True

def test_shear_hybrid(params, sigma_n, cyclic=False):
    
    c = get_param(params, "c")
    mu_r = get_param(params, "mu_res")
    G_fII = get_param(params, "G_fII")
    f_t = get_param(params, "f_t_joint")
    G_fI = get_param(params, "G_fI")
    f_u = get_param(params, "f_u")

    _fresh_joint()
    make_normal_material(101, f_t, G_fI, f_u, K_N_BED)
    coh_pts, F_fric = make_shear_material_hybrid(
        102, 103, c, mu_r, sigma_n, G_fII, K_S_BED)
    
    ops.element("zeroLength", 1, 1, 2, "-mat", 102, 103, 101,
                "-dir", 1, 1, 2)
    _analysis_setup()


    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 0.0, -sigma_n)
    ops.integrator("LoadControl", 0.1)
    ops.analysis("Static")
    if ops.analyze(10) != 0:
        raise RuntimeError("hybrid rig: normal pre-compression stage failed")
    ops.loadConst("-time", 0.0)

    ops.timeSeries("Linear", 2)
    ops.pattern("Plain", 2, 2)
    ops.load(2, 1.0, 0.0)

    d3 = coh_pts[2][1]
    d_end = 2.0 * d3            
    if cyclic:
        d_mid = 0.5 * (coh_pts[0][1] + coh_pts[1][1])
        targets = [d_mid, 1e-4, d_end]
    else:
        targets = [d_end]
    disp, force = _run_disp_history(1, targets, d_incr=d3 / 400.0)
    return disp[1], force[1], coh_pts, F_fric, mu_r * sigma_n


def check_hybrid(u, f, c, tau_r, k_s_area):
    
    results = {}
    peak = float(f.max())
    tau_p_target = c + tau_r          
    results["tau_p measured"] = peak
    results["tau_p target (c+mu*sig)"] = tau_p_target
    results["tau_p rel. err"] = abs(peak - tau_p_target) / tau_p_target
    
    n = len(u)
    tail = f[int(0.8 * n):]
    plateau = float(tail.mean()) if tail.size else float("nan")
    results["plateau measured"] = plateau
    results["plateau target (mu*sig)"] = tau_r
    results["plateau rel. err"] = abs(plateau - tau_r) / tau_r if tau_r else float("inf")
    
    tau_p_for_dy = c + tau_r
    d_y = tau_p_for_dy / k_s_area if k_s_area else 0.0
    if d_y > 0:
        win = (u > 1e-9) & (u < 0.5 * d_y)
        if win.sum() >= 2:
            K0 = float(np.polyfit(u[win], f[win], 1)[0])
        else:  
            r = np.where(u > 1e-9)[0]
            K0 = float((f[r[1]] - f[r[0]]) / (u[r[1]] - u[r[0]])) if r.size >= 2 else float("nan")
    else:
        K0 = float("nan")
    results["K0 measured"] = K0
    results["K0 target (k_s*area)"] = k_s_area
    results["K0 rel. err"] = abs(K0 - k_s_area) / k_s_area if k_s_area else float("inf")
    ok = (results["tau_p rel. err"] < 0.05
          and results["plateau rel. err"] < 0.05
          and results["K0 rel. err"] < 0.10)
    return ok, results
