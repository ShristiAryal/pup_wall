
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import openseespy.opensees as ops


current_dir = Path(__file__).resolve().parent
if (current_dir / "model_builder.py").exists():
    codes_dir = current_dir
else:
    codes_dir = current_dir.parent
sys.path.insert(0, str(codes_dir))

import interface_laws as il
import model_builder as mb


# ---------------------------------------------------------------------------
# 1. Setup output folder and load material parameters
# ---------------------------------------------------------------------------
output_dir = codes_dir.parent / "results" / "figures"
output_dir.mkdir(parents=True, exist_ok=True)
output_path = str(output_dir / "fig_interface_laws")

params = il.load_params()
stiffness = mb.derive_stiffnesses(params, verbose=False)

kn = stiffness["kn_bed"]
ks = stiffness["ks_bed"]

ft = params["f_t_joint"]
GfI = params["G_fI"]
fu = params["f_u"]

cohesion = params["c"]
mu_res = params["mu_res"]
GfII = params["G_fII"]

sigma_n = 1.055
damage = 0.035


# ---------------------------------------------------------------------------
# 2. Colors and plot styling settings
# ---------------------------------------------------------------------------
COLOR_BLUE = "#257de0"
COLOR_ORANGE = "#f47230"
COLOR_AQUA = "#00b894"
COLOR_INK = "#191919"
COLOR_GRAY = "#666666"
COLOR_GRID = "#e6e6e6"

plt.rcParams.update({
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.edgecolor": COLOR_GRAY,
    "xtick.color": COLOR_GRAY,
    "ytick.color": COLOR_GRAY,
    "axes.labelcolor": COLOR_INK,
    "text.color": COLOR_INK,
    "mathtext.fontset": "dejavusans",
})


def style_axes(ax):
    """Apply clean grid, zero-axes lines, and remove top/right borders."""
    ax.grid(True, color=COLOR_GRID, lw=0.5, zorder=0)
    ax.axhline(0, color=COLOR_GRAY, lw=0.6, zorder=1)
    ax.axvline(0, color=COLOR_GRAY, lw=0.6, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ---------------------------------------------------------------------------
# 3. Helper functions to create OpenSees materials and run strain paths
# ---------------------------------------------------------------------------
def build_normal_material(damage_val=damage):
    """Create the normal spring material (tag = 1) in OpenSees."""
    il.make_normal_material(
        1, ft, GfI, fu, kn,
        area=1.0,
        damage1=damage_val,
        damage2=damage_val,
    )


def build_normal_material_no_damage():
    """Create the normal spring material (tag = 1) with zero damage."""
    build_normal_material(damage_val=0.0)


def build_shear_components():
    """Create cohesive spring (tag = 1) and friction floor (tag = 2)."""
    il.make_shear_material_hybrid(
        1, 2, cohesion, mu_res, sigma_n, GfII, ks,
        area=1.0,
        damage1=damage,
        damage2=damage,
    )


def build_shear_hybrid():
    """Create cohesive (1) + friction floor (2) combined in Parallel (tag = 3)."""
    build_shear_components()
    ops.uniaxialMaterial("Parallel", 3, 1, 2)


def run_strain_history(create_material_fn, material_tag, target_points, steps_per_segment=400):
    """
    Test an OpenSees uniaxial material by pushing it through a list of target strains.
    For example, target_points = [-0.30, 0.12, -0.30] goes:
      0 -> -0.30 -> +0.12 -> -0.30
    Returns two 1D numpy arrays: (strains, stresses).
    """
    # Reset OpenSees and create a simple 1D model
    ops.wipe()
    ops.model("basic", "-ndm", 1, "-ndf", 1)

    # Call whichever material-building function was passed in
    create_material_fn()

    # Tell OpenSees which material tag we want to test
    ops.testUniaxialMaterial(material_tag)

    current_strain = 0.0
    strains = [0.0]
    stresses = [0.0]

    # Loop over each target point in the loading path
    for target in target_points:
        # Generate evenly spaced steps from current_strain to target.
        # [1:] skips the first point because it was already recorded.
        segment = np.linspace(current_strain, target, steps_per_segment)[1:]

        for strain_val in segment:
            ops.setStrain(float(strain_val))
            stress_val = ops.getStress()

            strains.append(float(strain_val))
            stresses.append(stress_val)

        # Update starting point for the next segment
        current_strain = target

    return np.array(strains), np.array(stresses)


# ---------------------------------------------------------------------------
# 4. Create the 2x2 figure layout
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6))
ax_a = axes[0, 0]  # Top-left: (a) Normal spring
ax_b = axes[0, 1]  # Top-right: (b) Shear
ax_c = axes[1, 0]  # Bottom-left: (c) Normal spring cyclic
ax_d = axes[1, 1]  # Bottom-right: (d) Friction floor


# ---------------------------------------------------------------------------
# Panel (a): Normal spring envelope (tension and compression)
# ---------------------------------------------------------------------------
style_axes(ax_a)

tens_u, tens_sigma = run_strain_history(build_normal_material, 1, [3.2])
comp_u, comp_sigma = run_strain_history(build_normal_material, 1, [-2.0])

ax_a.plot(comp_u, comp_sigma, color=COLOR_BLUE, lw=1.8, zorder=3)
ax_a.plot(tens_u, tens_sigma, color=COLOR_BLUE, lw=1.8, zorder=3, clip_on=True)

# Mark key compression points at 1*uc, 3*uc, and 6*uc
uc = fu / kn
compression_markers = [
    (1, 1.00),
    (3, 0.95),
    (6, 0.90),
]
for multiplier, strength_fraction in compression_markers:
    u_point = -multiplier * uc
    sigma_point = -strength_fraction * fu
    ax_a.plot(
        u_point, sigma_point, "o",
        ms=4, mfc="white", mec=COLOR_BLUE, mew=1.2, zorder=4
    )

ax_a.annotate(
    r"$-f_u$ at $u_c$",
    xy=(-uc, -fu), xytext=(-1.0, -4.6), fontsize=7.5,
    arrowprops=dict(arrowstyle="-", color=COLOR_GRAY, lw=0.5),
)
ax_a.annotate(
    r"$-0.95f_u$ at $3u_c$",
    xy=(-3 * uc, -0.95 * fu), xytext=(-1.95, -3.6), fontsize=7.5,
    arrowprops=dict(arrowstyle="-", color=COLOR_GRAY, lw=0.5),
)
ax_a.annotate(
    r"$-0.90f_u$ at $6u_c$",
    xy=(-6 * uc, -0.90 * fu), xytext=(-1.95, -2.6), fontsize=7.5,
    arrowprops=dict(arrowstyle="-", color=COLOR_GRAY, lw=0.5),
)

ax_a.set_xlim(-2.0, 3.0)
ax_a.set_ylim(-6.5, 1.0)
ax_a.set_xlabel(r"opening $u$ (mm)")
ax_a.set_ylabel(r"normal stress $\sigma$ (MPa)")
ax_a.set_title("(a) Normal spring", loc="left")

# Zoomed-in inset box for tension in panel (a)
# bbox_to_anchor=(x, y, width, height) in relative axes coordinates (0 to 1)
inset_a = inset_axes(
    ax_a, width="100%", height="100%",
    bbox_to_anchor=(0.60, 0.12, 0.38, 0.40),
    bbox_transform=ax_a.transAxes,
    loc="lower left", borderpad=0,
)
inset_a.plot(tens_u, tens_sigma, color=COLOR_BLUE, lw=1.4)

u1 = ft / kn
aI = (GfI - ft * u1 / 2) / ft
inset_a.plot(
    [u1, u1 + aI, u1 + 3 * aI],
    [ft, ft / 3, 1e-3 * ft],
    "o", ms=3.2, mfc="white", mec=COLOR_BLUE, mew=1.0,
)
inset_a.fill_between(tens_u, 0, tens_sigma, color=COLOR_BLUE, alpha=0.12, lw=0)
inset_a.set_xlim(0, 3.2)
inset_a.set_ylim(0, 0.16)
inset_a.tick_params(labelsize=6.5, length=2)
inset_a.set_title(r"tension; area $=G_{f\mathrm{I}}$", fontsize=7, pad=2)
inset_a.text(u1 + 0.10, ft, r"$f_t$", fontsize=7, va="center")
inset_a.spines["top"].set_visible(False)
inset_a.spines["right"].set_visible(False)


# ---------------------------------------------------------------------------
# Panel (b): Hybrid shear law (monotonic slip up to 16 mm)
# ---------------------------------------------------------------------------
style_axes(ax_b)

slip_target = [16.0]
coh_s, coh_tau = run_strain_history(build_shear_components, 1, slip_target, steps_per_segment=2000)
fric_s, fric_tau = run_strain_history(build_shear_components, 2, slip_target, steps_per_segment=2000)
tot_s, tot_tau = run_strain_history(build_shear_hybrid, 3, slip_target, steps_per_segment=2000)

ax_b.plot(tot_s, tot_tau, color=COLOR_BLUE, lw=1.8, zorder=4)
ax_b.plot(coh_s, coh_tau, color=COLOR_ORANGE, lw=1.4, ls=(0, (4, 2)), zorder=3)
ax_b.plot(fric_s, fric_tau, color=COLOR_AQUA, lw=1.4, ls=(0, (1, 1.5)), zorder=3)

ax_b.text(12.2, 1.03, "sum", color=COLOR_INK, fontsize=7.5)
ax_b.text(0.8, 0.87, r"friction floor, $\mu_{\mathrm{res}}\sigma_n$", color=COLOR_INK, fontsize=7.5)
ax_b.text(2.2, 0.29, r"cohesive spring, area $=G_{f\mathrm{II}}$", color=COLOR_INK, fontsize=7.5)

ax_b.set_xlim(0, 16)
ax_b.set_ylim(0, 1.45)
ax_b.set_xlabel(r"slip $s$ (mm)")
ax_b.set_ylabel(r"shear stress $\tau$ (MPa)")
ax_b.set_title(r"(b) Shear, $\sigma_n$ = 1.055 MPa", loc="left")

# Zoomed-in inset box showing the initial peak in panel (b)
inset_b = inset_axes(
    ax_b, width="100%", height="100%",
    bbox_to_anchor=(0.52, 0.34, 0.44, 0.27),
    bbox_transform=ax_b.transAxes,
    loc="lower left", borderpad=0,
)

shear_curves = [
    (tot_s, tot_tau, COLOR_BLUE, "-"),
    (coh_s, coh_tau, COLOR_ORANGE, (0, (4, 2))),
    (fric_s, fric_tau, COLOR_AQUA, (0, (1, 1.5))),
]
for s_arr, tau_arr, col, line_style in shear_curves:
    inset_b.plot(s_arr, tau_arr, color=col, lw=1.2, ls=line_style)

sp = (cohesion + mu_res * sigma_n) / ks
inset_b.plot(sp, cohesion + mu_res * sigma_n, "o", ms=3.2, mfc="white", mec=COLOR_BLUE, mew=1.0)
inset_b.text(sp + 0.05, cohesion + mu_res * sigma_n + 0.04, r"$s_p$", fontsize=7)

inset_b.set_xlim(0, 1.0)
inset_b.set_ylim(0, 1.4)
inset_b.set_xticks([0, 0.5, 1.0])
inset_b.set_yticks([0, 0.5, 1.0])
inset_b.tick_params(labelsize=6.5, length=2)
inset_b.spines["top"].set_visible(False)
inset_b.spines["right"].set_visible(False)


# ---------------------------------------------------------------------------
# Panel (c): Normal spring compressed, opened, and closed again
# ---------------------------------------------------------------------------
style_axes(ax_c)

# Plot dashed envelope curves for reference
env_comp_u, env_comp_s = run_strain_history(build_normal_material, 1, [-0.30])
env_tens_u, env_tens_s = run_strain_history(build_normal_material, 1, [0.55])
ax_c.plot(env_comp_u, env_comp_s, color=COLOR_GRAY, lw=0.9, ls=(0, (3, 2)), zorder=2)
ax_c.plot(env_tens_u, env_tens_s, color=COLOR_GRAY, lw=0.9, ls=(0, (3, 2)), zorder=2)

# Run three cyclic paths
N_steps = 400
u_12, s_12 = run_strain_history(build_normal_material, 1, [-0.30, 0.12, -0.30], steps_per_segment=N_steps)
u_50, s_50 = run_strain_history(build_normal_material, 1, [-0.30, 0.12, 0.50, -0.30], steps_per_segment=N_steps)
u_nodmg, s_nodmg = run_strain_history(build_normal_material_no_damage, 1, [-0.30, 0.12, 0.50, -0.30], steps_per_segment=N_steps)

# Index math:
# Each segment adds (N_steps - 1) new points after the initial 0.0 point.
# Segment 1 (0 -> -0.30) + Segment 2 (-0.30 -> +0.12) share the exact same path:
shared_end = 2 * (N_steps - 1) + 1
# Verify the shared portion is identical between u_12/s_12 and u_50/s_50
assert np.allclose(u_12[:shared_end], u_50[:shared_end])
assert np.allclose(s_12[:shared_end], s_50[:shared_end])

# Index where the +0.50 peak ends (after 3 segments) and returns to -0.30
peak_50_index = 3 * (N_steps - 1)

# Plot shared initial path (0 -> -0.30 -> +0.12)
ax_c.plot(u_12[:shared_end], s_12[:shared_end], color=COLOR_INK, lw=1.1, zorder=3)

# Plot no-damage return path (+0.50 -> -0.30)
ax_c.plot(u_nodmg[peak_50_index:], s_nodmg[peak_50_index:], color=COLOR_INK, lw=1.0, ls=(0, (1, 1.2)), zorder=3)

# Plot branch continuing to +0.50 and back to -0.30
ax_c.plot(u_50[shared_end - 1:], s_50[shared_end - 1:], color=COLOR_ORANGE, lw=1.6, ls=(0, (4, 2)), zorder=4)

# Plot branch returning immediately from +0.12 to -0.30
ax_c.plot(u_12[shared_end - 1:], s_12[shared_end - 1:], color=COLOR_BLUE, lw=1.6, zorder=4)

# Mark and label the final stress values at u = -0.30
final_points = [
    (s_12[-1], COLOR_BLUE),
    (s_50[-1], COLOR_ORANGE),
    (s_nodmg[-1], COLOR_INK),
]
for y_val, col in final_points:
    ax_c.plot(-0.30, y_val, "o", ms=4, mfc="white", mec=col, mew=1.2, zorder=5)
    ax_c.text(-0.318, y_val, f"{-y_val:.2f}", fontsize=7.2, ha="right", va="center")

ax_c.set_xlim(-0.40, 0.55)
ax_c.set_ylim(-6.6, 0.6)
ax_c.set_xlabel(r"opening $u$ (mm)")
ax_c.set_ylabel(r"normal stress $\sigma$ (MPa)")
ax_c.set_title("(c) Normal spring: open, then close again", loc="left")

legend_items = [
    Line2D([], [], color=COLOR_INK, lw=1.1, label=r"to $-0.30$, then $+0.12$ mm"),
    Line2D([], [], color=COLOR_BLUE, lw=1.6, label=r"back from $+0.12$ mm"),
    Line2D([], [], color=COLOR_ORANGE, lw=1.6, ls=(0, (4, 2)), label=r"on to $+0.50$ and back"),
    Line2D([], [], color=COLOR_INK, lw=1.0, ls=(0, (1, 1.2)), label=r"back from $+0.50$, no damage"),
    Line2D([], [], color=COLOR_GRAY, lw=0.9, ls=(0, (3, 2)), label="envelope"),
]
ax_c.legend(handles=legend_items, loc="lower right", fontsize=6.6, frameon=False, handlelength=2.6)


# ---------------------------------------------------------------------------
# Panel (d): Friction floor cyclic behavior
# ---------------------------------------------------------------------------
style_axes(ax_d)

# First set of cycles up to +-1.0 mm (material tag 2 = friction floor)
f1_s, f1_tau = run_strain_history(build_shear_components, 2, [1.0, -1.0, 1.0])

# Continue with smaller cycles within +-0.8 mm
f2_s, f2_tau = run_strain_history(build_shear_components, 2, [1.0, -1.0, 1.0, -0.8, 0.8, -0.8, 0.8])

# Slice only the part after f1 finishes so we can draw it in a different color
start_index = len(f1_s) - 1
f2_s_later = f2_s[start_index:]
f2_tau_later = f2_tau[start_index:]

ax_d.plot(f1_s, f1_tau, color=COLOR_AQUA, lw=1.6, zorder=3)
ax_d.plot(f2_s_later, f2_tau_later, color=COLOR_BLUE, lw=1.6, ls=(0, (4, 2)), zorder=4)

ax_d.text(0.05, 1.02, r"first cycles to $\pm$1 mm", fontsize=7.2)
ax_d.annotate(
    "later cycles within $\\pm$0.8 mm:\nback and forth on one line,\nno area, no energy",
    xy=(-0.55, -0.53), xytext=(-1.15, 0.35), fontsize=7.2,
    arrowprops=dict(arrowstyle="-", color=COLOR_GRAY, lw=0.5),
)

ax_d.set_xlim(-1.25, 1.25)
ax_d.set_ylim(-1.25, 1.25)
ax_d.set_xlabel(r"slip $s$ (mm)")
ax_d.set_ylabel(r"floor stress (MPa)")
ax_d.set_title("(d) Friction floor", loc="left")


# ---------------------------------------------------------------------------
# 5. Adjust spacing and save PDF + PNG
# ---------------------------------------------------------------------------
fig.subplots_adjust(
    left=0.08, right=0.985,
    bottom=0.075, top=0.955,
    wspace=0.26, hspace=0.36,
)

fig.savefig(output_path + ".pdf")
fig.savefig(output_path + ".png", dpi=300)
print("saved", output_path + ".pdf/.png")