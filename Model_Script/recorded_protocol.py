
from pathlib import Path
import numpy as np
import pandas as pd


DEFAULT_XLS = Path(__file__).resolve().parents[1] / "data" / \
    "PUP_force_displ_hystereses_incl_vert_displ.xls"

COLS = ["drift_pct", "force_kN", "axial_kN", "Mtop_kNm", "Mbot_kNm",
        "vert_LED_mm", "vert_LVDT_mm"]


def load_recorded_protocol(wall="PUP2", xls_path=None):
    
    xls_path = Path(xls_path) if xls_path else DEFAULT_XLS
    raw = pd.read_excel(xls_path, sheet_name=wall, header=None)
    
    c0 = pd.to_numeric(raw.iloc[:, 0], errors="coerce")
    first = c0.first_valid_index()
    if first is None:
        raise ValueError(f"{wall}: no numeric data found in column 0")
    block = raw.iloc[first:, :7].apply(pd.to_numeric, errors="coerce")
    
    block = block[block.iloc[:, 0].notna() & block.iloc[:, 1].notna()]
    out = {COLS[i]: block.iloc[:, i].to_numpy(dtype=float)
           for i in range(min(7, block.shape[1]))}
    out["n"] = len(out["drift_pct"])
    f = out["force_kN"]
    out["peak_abs_force"] = float(max(abs(np.nanmin(f)), abs(np.nanmax(f))))
    out["first_row"] = int(first)
    out["wall"] = wall
    return out


def reversal_peaks(drift, tol=1e-6):
    
    d = np.asarray(drift)
    dd = np.diff(d)
    sign = np.sign(dd)

    idx = []
    last = 0
    for i in range(1, len(sign)):
        if sign[i] != 0 and sign[i] != sign[last]:
            idx.append(i)
            last = i
        elif sign[i] != 0:
            last = i
    return np.asarray(idx, dtype=int)


def summarise(wall="PUP2", xls_path=None):
    r = load_recorded_protocol(wall, xls_path)
    d = r["drift_pct"]
    peaks = reversal_peaks(d)
    print(f"{wall}: first_row {r['first_row']}  n {r['n']}  "
          f"drift {d.min():+.3f}..{d.max():+.3f}%  "
          f"force {r['force_kN'].min():+.1f}..{r['force_kN'].max():+.1f} kN  "
          f"peak|F| {r['peak_abs_force']:.1f}  reversals {len(peaks)}")
    return r


if __name__ == "__main__":
    import sys
    xls = sys.argv[1] if len(sys.argv) > 1 else \
        "/mnt/user-data/uploads/PUP_force_displ_hystereses_incl_vert_displ.xls"
    for w in ["PUP1", "PUP2", "PUP3", "PUP4", "PUP5", "PUP6"]:
        summarise(w, xls)
