
import numpy as np
import openseespy.opensees as ops

import model_builder as mb

# ----------------------------------------------------------------- protocol
PROTOCOL = [+0.36, -0.36, +0.36, -0.36]     # stepped +/-0.36% (Decision 010/011)
TARGET_ABS = 0.36                           # |peak| the run must attain
REACH_TOL_PCT = 0.02                        # a peak "reached" if within this %
ASYM_TARGET = 8.5                           # % (Decision 007)
ASYM_BAND = 3.5                             # -> [5.0, 12.0]

GRID_B = [
    (0.10, 0.10),
    (0.10, 0.05),
    (0.15, 0.15),
    (0.20, 0.20),
    (0.10, 0.00),
    (0.20, 0.10),
    (0.30, 0.30),
]


GRID_A = [
    (0.02, 0.00),
    (0.05, 0.05),
    (0.10, 0.10),
]


def _build_two_stage(params, K, mesh, shear_law):
    """Stage-1 provisional -> gravity -> harvest sigma_n -> stage-2 rebuild ->
    gravity. Returns the stage-2 handles ready for the cyclic drive."""
    h = mb.build_opensees_model(mesh, params, K, wall="PUP2",
                                sigma_map=None, shear_law=shear_law)
    mb.apply_gravity(mesh, h["cfg"])
    sig, _ = mb.harvest_sigma(mesh, h)
    h = mb.build_opensees_model(mesh, params, K, wall="PUP2",
                                sigma_map=sig, shear_law=shear_law)
    mb.apply_gravity(mesh, h["cfg"])
    return h


def _envelope_peaks(drift, shear):
    """Signed envelope peaks (kN). V+peak = max positive shear over the run;
    V-peak = min (most negative). Matches the Decision 007 peak convention."""
    shear = np.asarray(shear)
    vpos = float(np.max(shear))
    vneg = float(np.min(shear))
    return vpos, vneg


def _asymmetry(vpos, vneg):
    """(|V+| - |V-|)/|V-| * 100. Positive => positive half-cycle stronger."""
    if abs(vneg) < 1e-9:
        return float("nan")
    return 100.0 * (abs(vpos) - abs(vneg)) / abs(vneg)


def _converged(drift, status):
    """A run converged to the full envelope if the driver reported sequence
    complete AND both extremes reached +/-TARGET_ABS within tol."""
    reached_pos = np.max(drift) >= (TARGET_ABS - REACH_TOL_PCT)
    reached_neg = np.min(drift) <= -(TARGET_ABS - REACH_TOL_PCT)
    seq_ok = status.startswith("sequence complete")
    return bool(seq_ok and reached_pos and reached_neg)


def evaluate_point(d1, d2, shear_law="B", reach_frac=None, verbose=False):
    """Build + drive one damage point. Returns a result dict."""
    if reach_frac is None:
        reach_frac = 1.0 if shear_law == "B" else 0.5
    params = mb.load_params()
    params["damage1"] = d1
    params["damage2"] = d2
    K = mb.derive_stiffnesses(params, verbose=False)
    mesh = mb.build_geometry()
    h = _build_two_stage(params, K, mesh, shear_law)
    drift, shear, status, log = mb.cyclic(mesh, h, PROTOCOL,
                                          reach_frac=reach_frac)
    vpos, vneg = _envelope_peaks(drift, shear)
    asym = _asymmetry(vpos, vneg)
    conv = _converged(drift, status)
    res = dict(d1=d1, d2=d2, shear_law=shear_law,
               converged=conv, status=status,
               reached_min=float(np.min(drift)), reached_max=float(np.max(drift)),
               Vpos=vpos, Vneg=vneg, asym=asym, npts=len(drift))
    if verbose:
        print(f"  d1={d1:.3f} d2={d2:.3f} [{shear_law}]: "
              f"{'CONV ' if conv else 'STALL'} "
              f"reach {res['reached_min']:+.3f}..{res['reached_max']:+.3f}%  "
              f"V+ {vpos:6.1f}  V- {vneg:6.1f}  asym {asym:+5.1f}%")
    return res


def sweep(grid=None, mode="B", reach_frac=None):
    """Run the Stage-2 asymmetry sweep. mode selects the shear law and default
    grid; pass grid=... to override. Prints a table and returns the results
    list. This is the function Decisions 010/011 reference by name."""
    shear_law = mode
    if grid is None:
        grid = GRID_B if mode == "B" else GRID_A
    lo, hi = ASYM_TARGET - ASYM_BAND, ASYM_TARGET + ASYM_BAND
    print("=" * 78)
    print(f"STAGE-2 ASYMMETRY SWEEP — shear_law={shear_law}  "
          f"protocol +/-{TARGET_ABS:.2f}%  target asym {ASYM_TARGET:.1f}% "
          f"band [{lo:.1f},{hi:.1f}]")
    print("=" * 78)
    print(f"  {'d1':>5} {'d2':>5}  {'conv':>5}  {'reached(%)':>16}  "
          f"{'V+ kN':>7} {'V- kN':>7}  {'asym%':>6}  {'in-band':>7}")
    print("-" * 78)
    results = []
    for d1, d2 in grid:
        r = evaluate_point(d1, d2, shear_law=shear_law, reach_frac=reach_frac)
        in_band = r["converged"] and (lo <= r["asym"] <= hi)
        results.append(r)
        print(f"  {d1:5.3f} {d2:5.3f}  {'YES' if r['converged'] else 'no':>5}  "
              f"{r['reached_min']:+6.3f}..{r['reached_max']:+6.3f}  "
              f"{r['Vpos']:7.1f} {r['Vneg']:7.1f}  {r['asym']:+6.1f}  "
              f"{'*** ' if in_band else '':>7}")
    print("-" * 78)
    conv = [r for r in results if r["converged"]]
    inband = [r for r in conv if lo <= r["asym"] <= hi]
    if conv:
        floor = min(conv, key=lambda r: abs(r["asym"]))
        print(f"  converging points: {len(conv)}/{len(results)}   "
              f"min |asym| among converged: {floor['asym']:+.1f}% "
              f"at d1={floor['d1']}, d2={floor['d2']}")
    else:
        print("  NO converging points in this grid.")
    if inband:
        best = min(inband, key=lambda r: abs(r["asym"] - ASYM_TARGET))
        print(f"  VERDICT: HYBRID WORKED — {len(inband)} converged point(s) in "
              f"the {lo:.1f}-{hi:.1f}% band. Closest to {ASYM_TARGET}%: "
              f"d1={best['d1']}, d2={best['d2']} -> {best['asym']:+.1f}%")
    elif conv:
        print(f"  VERDICT: B CONVERGES BUT OVERSHOOTS — no converged point in "
              f"band; floor {floor['asym']:+.1f}% (cf. Option A 12.1%). "
              f"Escalate (path-3 live-N, or reconsider frozen backbone).")
    print("=" * 78)
    return results


if __name__ == "__main__":
    sweep(mode="B")
