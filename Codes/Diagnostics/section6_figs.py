
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent            # Codes/Diagnostics
ap = argparse.ArgumentParser()
ap.add_argument("--res", default=str(HERE.parents[1] / "results" / "diagnostics"),
                help="folder with the s6_* files")
ap.add_argument("--data", default=str(HERE.parents[2] / "Data"),
                help="dataset folder (for PUP3's top displacement at load step 1)")
ap.add_argument("--out", default=str(HERE.parents[1] / "results" / "figures"))
args = ap.parse_args()
RES, DATA, OUT = Path(args.res), Path(args.data), Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300})
C_T, C_A, C_B = "k", "#c0392b", "#2471a3"
H = 2250.0
WALLS = ("PUP2", "PUP3", "PUP5")
# Table 2 of the paper (first observation, % drift); only the states drawn
DS = {"PUP2": {"S1": 0.10, "S2": 0.10},
      "PUP3": {"F2": 0.35, "S1": 0.45},
      "PUP5": {"S1": 0.15, "F2": 0.15}}


def scalars(w):
    s = pd.read_csv(RES / f"s6_{w}_scalars.csv")
    s = s[s.ls >= 2]
    if w == "PUP5":
        s = s[s.ls != 37]                          # hydraulic loss, excluded
    return s.reset_index(drop=True)


def top_disp(w, s):
    """Measured top displacement; PUP3 counted from load step 1 (re-zeroed)."""
    if w != "PUP3":
        return s.disp_tp_mm
    df = pd.read_csv(DATA / w / "processed_data" / f"{w}_conventional_at_LS.asc",
                     sep="\t", skiprows=[1])
    return s.disp_tp_mm - float(df["Disp_TP"].iloc[1])


def damage_lines(ax, w, ytext):
    lab = {}
    for k, v in DS[w].items():
        lab.setdefault(v, []).append(k)
    for v, ks in lab.items():
        ax.axvline(v, color="0.45", lw=0.6, ls=":")
        ax.text(v, ytext, ",".join(ks), fontsize=6.5, ha="center", va="bottom", color="0.3")


def fig8():
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.6), sharex="col")
    for j, w in enumerate(WALLS):
        s = scalars(w)
        a = s.drift_reached.abs()
        pos = s.drift_reached > 0
        # top: error of theta_base
        ax = axs[0, j]
        k = a >= 0.02
        e = 100.0 * (s.theta_A_mrad / s.theta_opt_mrad - 1.0)
        ax.axhspan(-20, 20, color="0.92", lw=0)
        ax.axhline(0, color="0.6", lw=0.5)
        ax.plot(a[k & pos], e[k & pos], "o", ms=3, color=C_A, label="positive direction")
        ax.plot(a[k & ~pos], e[k & ~pos], "s", ms=3, mfc="none", mec=C_A, label="negative direction")
        ax.set_ylim(-25, 62)
        damage_lines(ax, w, 55)
        ax.set_title(w, loc="left", fontsize=9)
        # bottom: theta_base * H / top displacement
        ax = axs[1, j]
        k = a >= 0.04
        r_t = s.theta_opt_mrad * 1e-3 * H / top_disp(w, s)
        r_m = s.theta_A_mrad * 1e-3 / (s.drift_reached / 100.0)
        ax.axhline(1.0, color="0.7", lw=0.5)
        ax.plot(a[k], r_t[k], "o", ms=3, mfc="none", mec=C_T, label="test (LEDs)")
        ax.plot(a[k], r_m[k], "s", ms=3, color=C_A, label="model (Method A)")
        ax.set_ylim(0.55, 1.12)
        damage_lines(ax, w, 1.06)
        ax.set_xlabel("|drift| (%)")
    axs[0, 0].set_ylabel(r"$\theta_\mathrm{base}$, model / LEDs $-$ 1 (%)")
    axs[1, 0].set_ylabel(r"$\theta_\mathrm{base}\,H\,/\,u_\mathrm{top}$")
    axs[0, 0].legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.9))
    axs[1, 0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig8_base_rotation.png")
    plt.close(fig)


def fig9():
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.6), sharey=True)
    for j, w in enumerate(WALLS):
        s = scalars(w)
        s = s[s.drift_reached.abs() >= 0.02]       # PUP3 load step 3 is at -0.001%
        first = s[s.drift_reached.abs() >= 0.13].ls.min()
        for i, fl in enumerate((0, 700)):
            ax = axs[i, j]
            ax.axvspan(first - 0.5, s.ls.max() + 0.5, color="0.93", lw=0)
            ax.plot(s.ls, s[f"sh_frac_{fl}_opt"], "o", ms=3.2, mfc="none", mec=C_T, label="LEDs")
            ax.plot(s.ls, s[f"sh_frac_{fl}_A"], "s", ms=2.8, color=C_A, label="model, Method A")
            ax.plot(s.ls, s[f"sh_frac_{fl}_B"], "^", ms=3, mfc="none", mec=C_B, label="model, Method B")
            ax.set_ylim(-0.03, 1.03)
            ax.set_title(f"{w}, " + ("all bands" if fl == 0 else "bands below 700 mm left out"),
                         loc="left", fontsize=8)
            if i == 1:
                ax.set_xlabel("load step")
        axs[0, 0].set_ylabel("shear fraction")
        axs[1, 0].set_ylabel("shear fraction")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.5, frameon=False, loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "fig9_shear_fraction.png")
    plt.close(fig)


def fig10(steps=(10, 14, 18, 22, 30, 31)):
    cmap = plt.get_cmap("Reds").copy()
    cmap.set_bad("0.75")                           # grey: no LED data
    rows = [("PUP2", "opt", "PUP2, LEDs"), ("PUP2", "A", "PUP2, model"),
            ("PUP5", "opt", "PUP5, LEDs"), ("PUP5", "A", "PUP5, model")]
    fig, axs = plt.subplots(4, len(steps), figsize=(7.0, 5.9), sharex=True, sharey=True)
    data = {w: (np.load(RES / f"s6_{w}_maps.npz"),
                pd.read_csv(RES / f"s6_{w}_scalars.csv").set_index("ls")) for w in ("PUP2", "PUP5")}
    for i, (w, src, lab) in enumerate(rows):
        M, S = data[w]
        xm = 1005.0 - M["x_cols"]                  # model frame
        yb = M["y_bands"]
        dy = np.diff(yb)
        yedges = np.r_[yb[0] - dy[0] / 2, 0.5 * (yb[:-1] + yb[1:]), yb[-1] + dy[-1] / 2]
        for j, ls in enumerate(steps):
            ax = axs[i, j]
            g = 1e3 * np.abs(M[f"gq_{src}_{ls}"])
            g = np.ma.masked_invalid(np.clip(g, 0, 10))
            pc = ax.pcolormesh(xm[::-1], yedges, g[:, ::-1], cmap=cmap, vmin=0, vmax=10,
                               shading="flat")
            dv = M[f"dv_{src}_{ls}"]
            jj, cc = np.nonzero(np.nan_to_num(dv) > 0.1)
            for a, c in zip(jj, cc):
                ax.plot(xm[c], yb[a], "o", ms=1.2 + 3 * min(dv[a, c], 1.0),
                        mfc="none", mec="k", mew=0.6)
            ax.plot([0, 2010, 2010, 0, 0], [0, 0, 2250, 2250, 0], color="0.5", lw=0.5)
            ax.set_xlim(-40, 2050); ax.set_ylim(-40, 2290); ax.set_aspect("equal")
            ax.set_xticks([0, 1005, 2010]); ax.set_yticks([0, 1125, 2250])
            ax.tick_params(labelsize=6.5)
            if src == "opt":
                ax.set_title(f"LS{ls} ({S.loc[ls, 'drift_reached']:+.2f}%)", fontsize=7.5)
            if j == 0:
                ax.set_ylabel(lab + "\ny (mm)", fontsize=7.5)
    for ax in axs[-1]:
        ax.set_xlabel("x (mm)", fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 0.9, 1))
    cax = fig.add_axes([0.915, 0.35, 0.015, 0.3])
    cb = fig.colorbar(pc, cax=cax)
    cb.set_label(r"$|\gamma|$ ($10^{-3}$)", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    fig.savefig(OUT / "fig10_maps.png")
    plt.close(fig)


if __name__ == "__main__":
    fig8()
    fig9()
    fig10()
    print("written to", OUT)
