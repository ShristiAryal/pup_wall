
import sys
import time
from pathlib import Path

import numpy as np
import openseespy.opensees as ops
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

current_dir = Path(__file__).resolve().parent
if (current_dir / "model_builder.py").exists():
    codes_dir = current_dir
else:
    codes_dir = current_dir.parent
sys.path.insert(0, str(codes_dir))

import model_builder as mb
from interface_laws import load_params
from recorded_protocol import load_recorded_protocol


# ---------------------------------------------------------------------------
# 1. Configuration constants
# ---------------------------------------------------------------------------
TWO_CYCLES = [0.36, -0.36, 0.36, -0.36]
mb.MAX_STEPS = 40000             # step limit for long histories (as in stage2_recorded_harness)
DSTEP_RECORDED = 0.0125          # mm, step size for recorded histories (Section 3.2)
THRESH = 0.02                    # % drift threshold for the reversal filter

# Measured test peaks: (V_pos_kN, drift_pos_pct, V_neg_kN, drift_neg_pct)
TEST_PEAK_POS_SHEAR = 177.8
TEST_PEAK_POS_DRIFT = 0.357
TEST_PEAK_NEG_SHEAR = -163.8
TEST_PEAK_NEG_DRIFT = -0.366


# ---------------------------------------------------------------------------
# 2. Helper functions
# ---------------------------------------------------------------------------
def significant_peaks(drift_series, thresh=THRESH):
    """
    Filter a noisy drift recording down to its significant reversal peaks.
    Small oscillations smaller than 'thresh' (% drift) are ignored.
    (Same filter as stage2_recorded_harness.significant_peaks.)
    """
    peaks = [drift_series[0]]
    direction = 0               # 0 = haven't picked a direction yet, +1 = going up, -1 = going down
    last_extreme = drift_series[0]
    last_index = 0

    for i in range(1, len(drift_series)):
        current_val = drift_series[i]

        if direction == 0:
            # Wait until drift moves away from the start by more than 'thresh'
            if abs(current_val - last_extreme) > thresh:
                direction = np.sign(current_val - last_extreme)
                last_extreme = current_val
                last_index = i
        else:
            # Update the running peak if we keep moving in the current direction
            step_direction = np.sign(current_val - drift_series[last_index])
            if step_direction == direction or current_val == drift_series[last_index]:
                last_extreme = current_val
                last_index = i

            # If we reversed by more than 'thresh' in the opposite direction, save the peak
            change_from_peak = current_val - last_extreme
            if change_from_peak * direction < -thresh:
                peaks.append(last_extreme)
                direction = -direction
                last_extreme = current_val
                last_index = i

    # Add the final extreme point at the end of the record
    peaks.append(drift_series[last_index])
    return np.asarray(peaks)


def run_cyclic_simulation(target_peaks, step_size, label):
    """
    Build the PUP2 OpenSees model (two-pass gravity + calibrated shear law),
    run a cyclic analysis through target_peaks, and return:
      (drifts, shears, status, asymmetry_percent)
    """
    ops.wipe()

    params = load_params()
    stiffness = mb.derive_stiffnesses(params, verbose=False)
    mesh = mb.build_geometry()

    # Pass 1: Build model without normal stress map and harvest gravity stresses
    handles_pass1 = mb.build_opensees_model(
        mesh, params, stiffness, wall="PUP2", sigma_map=None, shear_law="B"
    )
    mb.apply_gravity(mesh, handles_pass1["cfg"])
    sigma_map, _ = mb.harvest_sigma(mesh, handles_pass1)

    # Pass 2: Rebuild model using the harvested gravity stresses
    handles_pass2 = mb.build_opensees_model(
        mesh, params, stiffness, wall="PUP2", sigma_map=sigma_map, shear_law="B"
    )
    mb.apply_gravity(mesh, handles_pass2["cfg"])

    # Run the cyclic displacement history and time how long it takes
    start_time = time.time()
    drifts_list, shears_list, status, _ = mb.cyclic(
        mesh, handles_pass2, list(target_peaks), dstep=step_size, reach_frac=1.0
    )
    elapsed_sec = time.time() - start_time

    drifts = np.asarray(drifts_list)
    shears = np.asarray(shears_list)

    # Find indices of maximum positive shear and minimum (most negative) shear
    idx_max = int(shears.argmax())
    idx_min = int(shears.argmin())

    v_pos = shears[idx_max]
    v_neg = shears[idx_min]
    asymmetry_pct = 100.0 * (v_pos - abs(v_neg)) / abs(v_neg)

    print(
        f"RESULT {label}: {status}; "
        f"V+ {v_pos:.1f} kN at {drifts[idx_max]:+.3f}%, "
        f"V- {v_neg:.1f} kN at {drifts[idx_min]:+.3f}%, "
        f"asymmetry {asymmetry_pct:+.2f}% ({elapsed_sec:.0f} s)",
        flush=True,
    )

    return drifts, shears, status, asymmetry_pct


def make_figure(cal_drifts, cal_shears, cal_asym, rec_drifts, rec_shears, rec_asym,
                test_drift, test_force, out_dir, suffix=""):
    """Draw panels (a) and (b) and save the .pdf and .png."""
    # 1x2 comparison figure
    COLOR_BLUE = "#257de0"
    COLOR_INK = "#191919"
    COLOR_GRAY = "#666666"
    COLOR_GRID = "#e6e6e6"

    plt.rcParams.update({
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.edgecolor": COLOR_GRAY,
        "xtick.color": COLOR_GRAY,
        "ytick.color": COLOR_GRAY,
        "axes.linewidth": 0.6,
    })

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), sharey=True)
    ax_cal = axes[0]   # Panel (a): two cycles
    ax_rec = axes[1]   # Panel (b): recorded history

    for ax in (ax_cal, ax_rec):
        ax.grid(True, color=COLOR_GRID, lw=0.5, zorder=0)
        ax.axhline(0, color=COLOR_GRAY, lw=0.6, zorder=1)
        ax.axvline(0, color=COLOR_GRAY, lw=0.6, zorder=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlabel("drift (%)")
        ax.set_xlim(-0.45, 0.45)

    ax_cal.set_ylabel("base shear (kN)")

    # Symmetric y-axis limit with 12% padding above the largest absolute shear
    max_abs_shear = max(
        abs(cal_shears).max(),
        abs(test_force).max(),
        abs(rec_shears).max(),
    )
    y_limit = 1.12 * max_abs_shear
    ax_cal.set_ylim(-y_limit, y_limit)

    # Panel (a) plot
    ax_cal.plot(cal_drifts, cal_shears, color=COLOR_BLUE, lw=1.3, zorder=3, label="model")
    ax_cal.plot(
        [TEST_PEAK_POS_DRIFT, TEST_PEAK_NEG_DRIFT],
        [TEST_PEAK_POS_SHEAR, TEST_PEAK_NEG_SHEAR],
        "o", ms=5, mfc="white", mec=COLOR_INK, mew=1.2, zorder=4, label="test peaks",
    )
    ax_cal.set_title(
        f"(a) Two cycles to $\\pm$0.36%: model {cal_asym:+.2f}%, test +8.5%",
        loc="left",
    )
    ax_cal.legend(loc="upper left", fontsize=7, frameon=False)

    # Panel (b) plot
    ax_rec.plot(test_drift, test_force, color=COLOR_GRAY, lw=0.6, zorder=2, label="test")
    ax_rec.plot(rec_drifts, rec_shears, color=COLOR_BLUE, lw=1.0, zorder=3, label="model")
    ax_rec.set_title(
        f"(b) Recorded history: model {rec_asym:+.2f}%, test +8.5%",
        loc="left",
    )
    ax_rec.legend(loc="upper left", fontsize=7, frameon=False)

    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.14, top=0.9, wspace=0.08)
    fig.savefig(out_dir / f"fig_pup2_calibration{suffix}.pdf")
    fig.savefig(out_dir / f"fig_pup2_calibration{suffix}.png", dpi=300)
    print("saved", out_dir / f"fig_pup2_calibration{suffix}.pdf")


def asymmetry(shears):
    return 100.0 * (shears.max() - abs(shears.min())) / abs(shears.min())


def replot(out_dir, suffix=""):
    """Redraw the figure from the .csv files a full run saved (no OpenSees)."""
    cal = np.loadtxt(out_dir / f"pup2_model_two_cycle{suffix}.csv", delimiter=",", skiprows=1)
    rec = np.loadtxt(out_dir / f"pup2_model_recorded{suffix}.csv", delimiter=",", skiprows=1)
    test = np.loadtxt(out_dir / f"pup2_test{suffix}.csv", delimiter=",", skiprows=1)
    cal_asym, rec_asym = asymmetry(cal[:, 1]), asymmetry(rec[:, 1])
    print(f"replot: two cycles {cal[:, 1].max():.1f} / {cal[:, 1].min():.1f} kN, {cal_asym:+.2f}%; "
          f"recorded {rec[:, 1].max():.1f} / {rec[:, 1].min():.1f} kN, {rec_asym:+.2f}%")
    make_figure(cal[:, 0], cal[:, 1], cal_asym, rec[:, 0], rec[:, 1], rec_asym,
                test[:, 0], test[:, 1], out_dir, suffix)


# ---------------------------------------------------------------------------
# 3. Main workflow
# ---------------------------------------------------------------------------
def main():
    # Optional arguments: an Excel file path, and --as-published to drive the
    # model with the record as published (no re-zeroing, as in Decision 015)
    args = sys.argv[1:]
    as_published = "--as-published" in args
    paths = [a for a in args if not a.startswith("--")]
    xls_path = paths[0] if paths else None
    suffix = "_as_published" if as_published else ""

    out_dir = codes_dir.parent / "results" / "figures"   # 2_Model_Code_OpenSees\results\figures
    out_dir.mkdir(parents=True, exist_ok=True)
    if "--replot" in args:
        replot(out_dir, suffix)
        return

    # Print the default bisection depth configured inside model_builder._try_step
    print("bisection depth in model_builder._try_step:", mb._try_step.__defaults__[1])

    # --- Load and re-zero the experimental test record (Section 3.2 rule) ---
    record = load_recorded_protocol("PUP2", xls_path=xls_path)
    test_drift = record["drift_pct"]
    test_force = record["force_kN"]

    # Find the first reading where |force| exceeds 1.0 kN
    first_active_index = 0
    for i in range(len(test_force)):
        if abs(test_force[i]) > 1.0:
            first_active_index = i
            break

    # Use the reading right before that (if available) as the zero-drift reference
    if first_active_index > 0:
        zero_shift = test_drift[first_active_index - 1]
    else:
        zero_shift = test_drift[0]
    if as_published:
        zero_shift = 0.0
        first_active_index = 0

    # drop the readings before the start of horizontal loading (axial loading only),
    # as blind_predict_Shristi.rezero() does for the blind walls
    start_row = max(first_active_index - 1, 0)
    test_drift = test_drift[start_row:] - zero_shift
    test_force = test_force[start_row:]

    print(
        f"test: {len(test_drift)} readings, re-zero shift {-zero_shift:+.4f}% drift; "
        f"peaks {test_force.max():.1f} / {test_force.min():.1f} kN"
    )

    # Extract significant reversal peaks for the recorded-history simulation
    recorded_peaks = significant_peaks(test_drift)
    if abs(recorded_peaks[0]) < 0.01:
        # Drop the initial near-zero starting value
        recorded_peaks = recorded_peaks[1:]

    print(
        f"recorded schedule: {len(recorded_peaks)} half-cycle peaks, "
        f"{recorded_peaks.min():+.3f} to {recorded_peaks.max():+.3f}%"
    )

    # --- Run 1: Calibration protocol (two cycles to +-0.36%) ---
    cal_drifts, cal_shears, cal_status, cal_asym = run_cyclic_simulation(
        TWO_CYCLES, mb.DSTEP, "two cycles to +-0.36%"
    )

    # Verify the frozen calibration peaks before running the long recorded history
    matches_pos = abs(cal_shears.max() - 204.4) < 0.5
    matches_neg = abs(cal_shears.min() + 188.6) < 0.5
    if not (matches_pos and matches_neg):
        sys.exit(
            "STOP: the two-cycle run does not reproduce the calibration "
            "(204.4 / -188.6 kN). Check the frozen configuration before plotting."
        )

    # --- Run 2: Full recorded history ---
    rec_drifts, rec_shears, rec_status, rec_asym = run_cyclic_simulation(
        recorded_peaks, DSTEP_RECORDED, "recorded history"
    )

    # --- Save numerical results to CSV files ---
    np.savetxt(
        out_dir / f"pup2_model_two_cycle{suffix}.csv",
        np.column_stack((cal_drifts, cal_shears)),
        delimiter=",",
        header="drift_pct,shear_kN",
        comments="",
    )
    np.savetxt(
        out_dir / f"pup2_model_recorded{suffix}.csv",
        np.column_stack((rec_drifts, rec_shears)),
        delimiter=",",
        header="drift_pct,shear_kN",
        comments="",
    )
    np.savetxt(
        out_dir / f"pup2_test{suffix}.csv",
        np.column_stack((test_drift, test_force)),
        delimiter=",",
        header="drift_pct_rezeroed,force_kN",
        comments="",
    )

    make_figure(cal_drifts, cal_shears, cal_asym, rec_drifts, rec_shears, rec_asym,
                test_drift, test_force, out_dir, suffix)

    if "complete" not in rec_status:
        print("NOTE: the recorded-history run did not complete:", rec_status)


if __name__ == "__main__":
    main()