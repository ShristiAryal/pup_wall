
import sys
from pathlib import Path

import numpy as np
import openseespy.opensees as ops


current_dir = Path(__file__).resolve().parent
if (current_dir / "model_builder.py").exists():
    codes_dir = current_dir
else:
    codes_dir = current_dir.parent
sys.path.insert(0, str(codes_dir))
sys.path.insert(1, str(codes_dir / "Diagnostics"))

import interface_laws as il
import model_builder as mb
import blind_predict as bp


# ---------------------------------------------------------------------------
# 1. Load material parameters
# ---------------------------------------------------------------------------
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
steps_per_segment = 300


# ---------------------------------------------------------------------------
# 2. Helper function to drive a material through a list of target strains
# ---------------------------------------------------------------------------
def run_targets_and_record_ends(create_material_fn, target_points):
    """
    Create an OpenSees uniaxial material (tag = 1), push it through each
    strain in target_points, and return a list containing the stress at the
    end of each segment.
    """
    ops.wipe()
    ops.model("basic", "-ndm", 1, "-ndf", 1)

    # Create the material using the function passed in
    create_material_fn()

    ops.testUniaxialMaterial(1)

    current_strain = 0.0
    end_stresses = []

    for target in target_points:
        # Step smoothly from current_strain to target (skipping the first point)
        strain_steps = np.linspace(current_strain, target, steps_per_segment)[1:]
        for strain_val in strain_steps:
            ops.setStrain(float(strain_val))

        # Record the stress once we reach this target point
        stress_at_end = ops.getStress()
        end_stresses.append(stress_at_end)

        # Next segment starts from this target
        current_strain = target

    return end_stresses


# ---------------------------------------------------------------------------
# 3. Check 1: Normal spring damage rule under cyclic opening/closing
# ---------------------------------------------------------------------------
u1 = ft / kn
uc = fu / kn
ratio = fu / ft
print(f"u1 = f_t/k_n = {u1:.5f} mm, u_c = f_u/k_n = {uc:.4f} mm, ratio {ratio:.1f}")

# Build the loading path: start at -0.30, then repeat (+0.12, -0.30) 5 times
normal_targets = [-0.30]
for _ in range(5):
    normal_targets.append(0.12)
    normal_targets.append(-0.30)

damage_pairs = [
    (0.035, 0.035),
    (0.0, 0.035),
]

for d1, d2 in damage_pairs:
    # Define a simple function that builds the normal material with d1 and d2
    def create_normal():
        il.make_normal_material(
            1, ft, GfI, fu, kn,
            area=1.0,
            damage1=d1,
            damage2=d2,
        )

    end_stresses = run_targets_and_record_ends(create_normal, normal_targets)

    # Even indices (0, 2, 4, ...) correspond to every visit to -0.30 mm.
    # Negate the stress (-v) so compression prints as a positive number.
    formatted_values = []
    for i in range(0, len(end_stresses), 2):
        compression_stress = -end_stresses[i]
        formatted_values.append(f"{compression_stress:.3f}")

    print(f"d1={d1} d2={d2}: stress at -0.30 mm:", " ".join(formatted_values))


# ---------------------------------------------------------------------------
# 4. Check 2: Cohesive shear spring under +-0.5 mm cycles
# ---------------------------------------------------------------------------
# Build the loading path: repeat (+0.5, -0.5) 3 times
shear_targets = []
for _ in range(3):
    shear_targets.append(0.5)
    shear_targets.append(-0.5)


def create_shear():
    il.make_shear_material_hybrid(
        1, 2, cohesion, mu_res, sigma_n, GfII, ks,
        area=1.0,
        damage1=0.035,
        damage2=0.035,
    )


shear_end_stresses = run_targets_and_record_ends(create_shear, shear_targets)

# Even indices (0, 2, 4) correspond to the positive +0.5 mm peaks
formatted_peaks = []
for i in range(0, len(shear_end_stresses), 2):
    formatted_peaks.append(f"{shear_end_stresses[i]:.3f}")

print("cohesive spring at +-0.5 mm (positive peaks):", " ".join(formatted_peaks))


# ---------------------------------------------------------------------------
# 5. Check 3: Sensitivity of PUP2 pushover to middle-joint stiffness
# ---------------------------------------------------------------------------
# Save the original function so we can temporarily swap it out and restore it later
original_derive_stiffnesses = mb.derive_stiffnesses

for k_middle in (400.0, 4000.0):
    # Define a temporary replacement function that overrides kn_mid and ks_mid
    def custom_derive_stiffnesses(p, verbose=True):
        stiff_dict = original_derive_stiffnesses(p, verbose=False)
        stiff_dict["kn_mid"] = k_middle
        stiff_dict["ks_mid"] = k_middle
        return stiff_dict

    # Temporarily replace mb.derive_stiffnesses with our custom version
    mb.derive_stiffnesses = custom_derive_stiffnesses

    # Build the calibrated PUP2 wall model
    mesh, handles = bp.build_calibrated("PUP2", shear_law="B")
    lever_node = handles["lever"]

    # Collect all node tags along the top row (row 12)
    top_nodes = []
    for col in range(mb.N_COLS + 1):
        node_tag = mb.tag(12, col, 0, 1)
        top_nodes.append(node_tag)

    # Apply a horizontal reference load of 1.0 at the lever node
    ops.timeSeries("Linear", 2)
    ops.pattern("Plain", 2, 2)
    ops.load(lever_node, 1.0, 0.0)

    ops.test("NormDispIncr", 1.0e-7, 100, 0)
    ops.algorithm("Newton")

    displacements = []
    base_shears = []

    # Step forward incrementally until target drift is reached or analysis stops
    while mb._try_step(mb.DSTEP, lever_node):
        # Compute average horizontal displacement of the top row of nodes
        top_disp_sum = 0.0
        for node_tag in top_nodes:
            top_disp_sum += ops.nodeDisp(node_tag, 1)
        avg_disp = top_disp_sum / len(top_nodes)

        # Compute total base shear reaction in kN
        ops.reactions()
        reaction_sum = 0.0
        for node_tag in mesh.foundation_nodes.values():
            reaction_sum += ops.nodeReaction(node_tag)[0]
        base_shear_kN = -reaction_sum / 1e3

        displacements.append(avg_disp)
        base_shears.append(base_shear_kN)

        # Stop if drift (%) reaches the target drift
        drift_percent = 100.0 * avg_disp / mb.H_EXP
        if drift_percent >= mb.TARGET_DRIFT:
            break

    peak_force = max(base_shears)
    initial_stiffness = base_shears[0] / displacements[0]

    print(
        f"PUP2 pushover, middle k = {k_middle:.0f}: "
        f"peak {peak_force:.2f} kN, K0 = {initial_stiffness:.2f} kN/mm"
    )

# Restore the original stiffness function
mb.derive_stiffnesses = original_derive_stiffnesses