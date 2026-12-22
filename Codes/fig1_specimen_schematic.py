
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})

L, H = 2.01, 2.25            # m
N_COURSES, N_COLS = 11, 13
h = L / N_COLS               # half-module width (LED column spacing)
cH = H / N_COURSES           # course height in the schematic
PT = 0.095                   # steel-plate thickness drawn
PO = 0.045                   # plate overhang each side
H0 = 0.75 * H

fig, ax = plt.subplots(figsize=(6.0, 5.6), dpi=200)

# brick coursing (running bond; half unit at the right end of odd courses,
# at the left end of even courses, counting from the bottom)
for k in range(1, N_COURSES):
    ax.plot([0, L], [k * cH, k * cH], color="0.8", lw=0.7, zorder=1)
for k in range(N_COURSES):
    y0, y1 = k * cH, (k + 1) * cH
    joints = [2 * h * j for j in range(1, 7)] if k % 2 == 0 else [h + 2 * h * j for j in range(6)]
    for x in joints:
        ax.plot([x, x], [y0, y1], color="0.8", lw=0.7, zorder=1)

# wall outline and steel plates
ax.add_patch(Rectangle((0, 0), L, H, fill=False, lw=1.6, ec="k", zorder=3))
for y in (H, -PT):
    ax.add_patch(Rectangle((-PO, y), L + 2 * PO, PT, fc="0.75", ec="k", lw=1.2, zorder=3))

# foundation line with hatching
yf = -PT
ax.plot([-PO - 0.05, L + PO + 0.05], [yf, yf], color="k", lw=1.2, zorder=3)
xs = [(-PO + 0.1 * i) for i in range(int((L + 2 * PO) / 0.1) + 1)]
for x in xs:
    ax.plot([x, x - 0.05], [yf, yf - 0.07], color="k", lw=0.8)

# LED grid: 13 columns x 24 rows
cols = [(c + 0.5) * h for c in range(N_COLS)]
rows = [-PT / 2]                                         # row 1, bottom plate
for k in range(N_COURSES):                               # rows 2-23, two per course
    rows += [k * cH + 0.25 * cH, k * cH + 0.75 * cH]
rows += [H + PT / 2]                                     # row 24, top plate
assert len(rows) == 24
for y in rows:
    ax.plot(cols, [y] * N_COLS, "o", color="k", ms=2.6, zorder=4)

# loads and boundary conditions
ytop = H + PT / 2
ax.annotate("", xy=(L / 2, H + PT + 0.03), xytext=(L / 2, H + PT + 0.42),
            arrowprops=dict(arrowstyle="-|>", lw=1.6, color="k", mutation_scale=16))
ax.text(L / 2, H + PT + 0.47, "$N$", ha="center", va="bottom", fontsize=16)
ax.annotate("", xy=(-PO - 0.03, ytop), xytext=(-PO - 0.55, ytop),
            arrowprops=dict(arrowstyle="-|>", lw=1.6, color="k", mutation_scale=16))
ax.text(-PO - 0.6, ytop, "$F_1$", ha="right", va="center", fontsize=16)
ax.text(L + PO + 0.1, ytop, r"$M_{\mathrm{top}}$", ha="left", va="center", fontsize=14)

# dimensions
def dim(x0, y0, x1, y1, color="k"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="<|-|>", lw=1.0, color=color, mutation_scale=10,
                                shrinkA=0, shrinkB=0))
dim(-0.34, 0, -0.34, H)
ax.text(-0.42, H / 2, r"$H = 2.25$ m", rotation=90, ha="right", va="center", fontsize=13)
dim(0, -PT - 0.25, L, -PT - 0.25)
ax.text(L / 2, -PT - 0.31, r"$L = 2.01$ m", ha="center", va="top", fontsize=13)
dim(L + 0.9, 0, L + 0.9, H0, color="0.4")
ax.text(L + 0.98, H0 / 2, "$H_0$", rotation=90, ha="left", va="center", fontsize=14, color="0.4")
ax.text(L + PO + 0.1, -PT / 2, "bolted to\nfoundation", ha="left", va="center", fontsize=10)

ax.set_xlim(-1.05, L + 1.2)
ax.set_ylim(-0.62, H + 0.75)
ax.set_aspect("equal")
ax.axis("off")
fig.tight_layout()
fig.savefig(sys.argv[1])
print("saved", sys.argv[1], "| LED positions:", len(rows) * len(cols))
