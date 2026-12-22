

import re
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# Paths are relative to this code folder. Expected layout (see DATA.md):
#   <folder>\pup_wall\Codes\optical_data.py      (this file)
#   <folder>\Data\PUP2\processed_data\...         (the dataset's wall folders)
_REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = BASE_DIR = _REPO_ROOT.parent / "Data"
FIG_DIR = _REPO_ROOT / "results" / "figures"

WALL_L = 2010.0   
WALL_H = 2250.0   

N_COLS = 13
N_ROWS = 24
N_LEDS = N_COLS * N_ROWS  

RAMP_THRESHOLD_KN = 50.0   
WINDOW_TRIM = 10           
MIN_VALID_SAMPLES = 20     

LS0_CONFIG = {
    "PUP1": {"mode": "preramp"},
    "PUP2": {"mode": "ls1_reference"},
    "PUP3": {"mode": "preramp"},
    "PUP4": {"mode": "preramp"},
    "PUP5": {"mode": "preramp", "window": (3, 32)},
    "PUP6": {"mode": "preramp", "window": (3, 52)},
}

def load_optical(wall, base_dir=BASE_DIR, variant="at_LS"):
    
    pd_dir = base_dir / wall / "processed_data"
    files = sorted(pd_dir.glob(f"{wall}_LED_*_{variant}.asc"))
    if len(files) != N_LEDS:
        raise ValueError(f"{wall}: expected {N_LEDS} LED files, found {len(files)}")

    frames = []
    for f in files:
        m = re.search(r"C(\d+)_R(\d+)", f.name)
        c, r = int(m.group(1)), int(m.group(2))
        df = pd.read_csv(f, sep="\t", skiprows=[1])   
        df.columns = ["x", "y", "z"]
        df["C"], df["R"] = c, r
        df["LS"] = range(len(df))
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)[["LS", "C", "R", "x", "y", "z"]]

    counts = out.groupby("LS")["C"].count()
    if not (counts == N_LEDS).all():
        raise ValueError(f"{wall}: point count per LS not {N_LEDS}:\n"
                         f"{counts[counts != N_LEDS]}")
    return out


def load_conventional_at_ls(wall, base_dir=BASE_DIR):
    """Conventional _at_LS file (forces, displacements at the same holds)."""
    f = base_dir / wall / "processed_data" / f"{wall}_conventional_at_LS.asc"
    df = pd.read_csv(f, sep="\t", skiprows=[1])
    return df.loc[:, ~df.columns.str.startswith("empty")]


def load_conventional_continuous(wall, base_dir=BASE_DIR):
    """Conventional continuous recording (full test incl. pre-load phase)."""
    f = base_dir / wall / "processed_data" / f"{wall}_conventional.asc"
    df = pd.read_csv(f, sep="\t", skiprows=[1])
    return df.loc[:, ~df.columns.str.startswith("empty")]


def load_led_continuous(wall, c, r, base_dir=BASE_DIR):
    """Continuous recording for ONE LED marker (column c, row r)."""
    f = (base_dir / wall / "processed_data"
         / f"{wall}_LED_C{c:02d}_R{r:02d}.asc")
    df = pd.read_csv(f, sep="\t", skiprows=[1])
    df.columns = ["x", "y", "z"]
    return df


def find_preramp_window(wall, base_dir=BASE_DIR,
                        threshold=RAMP_THRESHOLD_KN, trim=WINDOW_TRIM):
    
    conv_full = load_conventional_continuous(wall, base_dir)
    ramp_start = int((conv_full["N"].abs() > threshold).idxmax())
    if ramp_start <= 2 * trim + MIN_VALID_SAMPLES:
        raise ValueError(
            f"{wall}: pre-ramp window too short (ramp starts at row "
            f"{ramp_start}) — supply an explicit window in LS0_CONFIG.")
    return trim, ramp_start - trim


def load_ls0(wall, base_dir=BASE_DIR, window=None):
    
    if window is None:
        start, stop = find_preramp_window(wall, base_dir)
    else:
        start, stop = window
    pd_dir = base_dir / wall / "processed_data"

    records = []
    for c in range(1, N_COLS + 1):
        for r in range(1, N_ROWS + 1):
            f = pd_dir / f"{wall}_LED_C{c:02d}_R{r:02d}.asc"
            df = pd.read_csv(f, sep="\t", skiprows=[1])
            df.columns = ["x", "y", "z"]
            win = df.iloc[start:stop].dropna()
            records.append({
                "C": c, "R": r,
                "x": win["x"].mean(),
                "y": win["y"].mean(),
                "z": win["z"].mean(),
                "n_valid": len(win),
            })

    ls0 = pd.DataFrame(records)

    n_bad = (ls0["n_valid"] < MIN_VALID_SAMPLES).sum()
    if n_bad:
        print(f"NOTE {wall}: {n_bad} markers with < {MIN_VALID_SAMPLES} valid "
              f"pre-ramp samples (expected for steel-plate placeholder rows "
              f"R01/R24 on PUP1/PUP2; verify otherwise).")

    return ls0


def load_reference(wall, base_dir=BASE_DIR):
    
    cfg = LS0_CONFIG[wall]
    if cfg["mode"] == "preramp":
        ref = load_ls0(wall, base_dir, window=cfg.get("window"))
        return ref, "preramp"
    # ls1_reference (PUP2): first row of the _at_LS data = paper LS1
    opt = load_optical(wall, base_dir)
    ref = (opt[opt["LS"] == 0][["C", "R", "x", "y", "z"]]
           .reset_index(drop=True))
    return ref, "ls1_reference"


def plot_led_grid(opt, wall, ls=0, ax=None, ls0=None):
    
    pts = opt[opt["LS"] == ls]
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 7))
    half_l = WALL_L / 2
    ax.plot([-half_l, half_l, half_l, -half_l, -half_l],
            [0, 0, WALL_H, WALL_H, 0], "k-", lw=1.5)
    if ls0 is not None:
        ax.scatter(ls0["x"], ls0["y"], s=26, facecolors="none",
                   edgecolors="tab:blue", label="Reference config")
    n_tracked = pts[["x", "y"]].notna().all(axis=1).sum()
    ax.scatter(pts["x"], pts["y"], s=12, c="tab:red",
               label=f"LS index {ls} ({n_tracked} tracked)")
    ax.set_aspect("equal")
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
    ax.set_title(wall)
    ax.legend(loc="upper right", fontsize=7)
    return ax


if __name__ == "__main__":
    walls = ["PUP1", "PUP2", "PUP3", "PUP4", "PUP5", "PUP6"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 11))

    for wall, ax in zip(walls, axes.flat):
        print("=" * 60)
        opt = load_optical(wall)
        conv = load_conventional_at_ls(wall)
        ref, mode = load_reference(wall)

        n_ls = opt["LS"].nunique()
        nan_frac = opt[["x", "y"]].isna().any(axis=1).mean()
        n_dead = ref[["x", "y"]].isna().any(axis=1).sum()
        rows_match = len(conv) == n_ls

        print(f"{wall}: {n_ls} LS (conv rows match: {rows_match}), "
              f"NaN {nan_frac:.1%}, reference: {mode}, "
              f"NaN ref markers: {n_dead}")

        plot_led_grid(opt, wall, ls=0, ax=ax, ls0=ref)

    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    outpath = FIG_DIR / "led_grids_all_walls.png"
    plt.savefig(outpath, dpi=150)
    print("=" * 60)
    print(f"Figure saved: {outpath}")
    plt.show()