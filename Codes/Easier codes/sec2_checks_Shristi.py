
import sys
from pathlib import Path

import pandas as pd

H = 2.25  # m, wall height

if len(sys.argv) > 1:
    DATA = Path(sys.argv[1])
else:
    DATA = Path(__file__).resolve().parents[2] / "Data"


def at_ls(wall):
    f = DATA / wall / "processed_data" / f"{wall}_conventional_at_LS.asc"
    df = pd.read_csv(f, sep="\t", skiprows=[1])  # row 2 holds the units

    # Keep only columns that do not start with "empty"
    keep_cols = []
    for col in df.columns:
        if not col.startswith("empty"):
            keep_cols.append(col)

    return df[keep_cols]


# 1. PUP1 shear span per load step (from load step 2 on: the half-cycle peaks)
pup1 = at_ls("PUP1")
print("PUP1: H0/H = 1 + Mtop/(F1*H) at each load step")

h0 = {}
for ls in range(2, len(pup1)):
    r = pup1.iloc[ls]
    h0[ls] = 1.0 + r["Mtop"] / (r["F1"] * H)
    print(f"  load step {ls:2d}  drift {r['Drift_TP']:+.3f}%  F1 {r['F1']:+7.1f} kN  H0/H {h0[ls]:.2f}")

early = []
for ls in range(2, 14):
    early.append(h0[ls])
print(f"  load steps 2-13 (cycles up to 0.1%): H0/H between {min(early):.2f} and {max(early):.2f}")

late_texts = []
for ls in range(14, 18):
    late_texts.append(f"{h0[ls]:.2f}")
print("  load steps 14-17: " + ", ".join(late_texts))

# 2. The relation Mbot = Mtop + F1*H checked on PUP2
pup2 = at_ls("PUP2")
count_steps = 0
max_diff = 0.0
max_mbot = 0.0

for ls in range(2, len(pup2)):
    r = pup2.iloc[ls]
    if abs(r["F1"]) > 20:
        count_steps += 1
        diff_val = abs(r["Mtop"] + r["F1"] * H - r["Mbot"])
        if diff_val > max_diff:
            max_diff = diff_val
        mbot_abs = abs(r["Mbot"])
        if mbot_abs > max_mbot:
            max_mbot = mbot_abs

print(f"\nPUP2: |Mtop + F1*H - Mbot| at {count_steps} load steps: max {max_diff:.2f} kNm "
      f"(|Mbot| up to {max_mbot:.0f} kNm)")

# 3. Axial force at load step 1 (processed actuator forces include the loading beam)
print("\nAxial force at load step 1, -(F2 + F3):")
walls = [
    ("PUP1", 419),
    ("PUP2", 419),
    ("PUP3", 419),
    ("PUP4", 619),
    ("PUP5", 219),
]
for wall, n_tab in walls:
    df = at_ls(wall)
    n0 = -(df["F2"].iloc[0] + df["F3"].iloc[0])
    n1 = -(df["F2"].iloc[1] + df["F3"].iloc[1])
    print(f"  {wall}: {n1:6.1f} kN (Table 1: {n_tab} kN; at load step 0, actuators disconnected: {n0:.1f} kN)")