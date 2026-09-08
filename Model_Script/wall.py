
from pathlib import Path

import pandas as pd

from optical_data import load_conventional_at_ls, BASE_DIR

WALLS = ["PUP1", "PUP2", "PUP3", "PUP4", "PUP5", "PUP6"]

_RENAME = {
    "Drift_TP": "drift_percent",
    "Disp_TP": "top_plate_disp_mm",
}
_FORCE_COMPONENTS = ("F1",)   


def load_wall(wall, variant="_at_LS", base_dir=BASE_DIR):
    
    if variant != "_at_LS":
        raise NotImplementedError(
            f"wall.load_wall: only variant '_at_LS' is implemented "
            f"(requested {variant!r}). The optical harness and backbone check "
            f"use _at_LS only.")

    df = load_conventional_at_ls(wall, base_dir=base_dir).copy()

    missing = [c for c in ("Drift_TP", "Disp_TP") if c not in df.columns]
    if missing:
        raise KeyError(
            f"{wall}: expected column(s) {missing} not found in "
            f"{wall}_conventional_at_LS.asc. Columns present: "
            f"{list(df.columns)}")

    for raw, new in _RENAME.items():
        df[new] = pd.to_numeric(df[raw], errors="coerce")


    have = [c for c in _FORCE_COMPONENTS if c in df.columns]
    if len(have) == len(_FORCE_COMPONENTS):
        df["force_horizontal_kN"] = sum(
            pd.to_numeric(df[c], errors="coerce") for c in have)
    else:
    
        df["force_horizontal_kN"] = float("nan")
        print(f"NOTE {wall}: horizontal-force components {_FORCE_COMPONENTS} "
              f"not all present (found {have}); force_horizontal_kN set NaN. "
              f"decompose_drift does not use this column, so the Day-2 optical "
              f"harness is unaffected; only the backbone check is.")

    return df


if __name__ == "__main__":
    
    for w in ("PUP2", "PUP3"):
        d = load_wall(w)
        print(f"{w}: {len(d)} rows  "
              f"drift_percent[0]={d['drift_percent'].iloc[0]:+.5f}  "
              f"Disp_TP[0]={d['top_plate_disp_mm'].iloc[0]:+.5f}  "
              f"F1[1]={d['force_horizontal_kN'].iloc[1]:+.3f} kN")
        assert abs(d["drift_percent"].iloc[0]) < 1e-3, \
            f"{w}: row 0 should be LS1 (drift ~ 0)"
    print("wall.py self-check OK (row 0 = paper LS1, drift ~ 0).")
