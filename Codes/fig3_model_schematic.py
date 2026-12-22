
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("fig3_model_schematic_rev.png")
codes = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent
sys.path.insert(0, str(codes))
import model_builder as mb  # noqa: E402

m = mb.build_geometry()
h, DY, L = mb.H_HALF, mb.DY, mb.WALL_L
HM, BEAM, HEXP, NC = mb.H_MASONRY, mb.BEAM_H, mb.H_EXP, mb.N_COURSES

FS = 10.6                      # base font size; prints at about 7.5 pt at 174 mm width
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS})
C_BED, C_HEAD, C_MID, C_BT = "#1f5c99", "#c0392b", "#2e8b57", "#6a4c93"
C_UNIT, C_HALF, C_EDGE, C_LEV = "#ece4d8", "#cdbda4", "#8a7f72", "#111111"
DASH_MID, DASH_LEV = (0, (3, 2)), (0, (4, 2.5))


def arrow(ax, p0, p1, color="#222", lw=1.2, style="-|>", ms=10, z=8):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms,
                                 color=color, lw=lw, zorder=z, shrinkA=0, shrinkB=0))


def dim(ax, p0, p1, text, rot=0):
    arrow(ax, p0, p1, style="<|-|>", lw=0.9, ms=8)
    ax.text((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, text, rotation=rot, ha="center",
            va="center", bbox=dict(fc="white", ec="none", pad=1.0), zorder=9)


fig = plt.figure(figsize=(10.0, 6.9))

# ---------------------------------------------------------------- panel (a)
ax = fig.add_axes([0.0, 0.0, 0.56, 1.0])
ax.set_aspect("equal")
ax.axis("off")

for (course, brick), info in m.bricks.items():
    c0, nc = info["col_start"], info["ncols"]
    ax.add_patch(Rectangle((c0 * h, (course - 1) * DY), nc * h, DY,
                           fc=C_UNIT if nc == 2 else C_HALF, ec="none", zorder=1))
for k in range(1, NC):                                   # bed joints between courses
    ax.plot([0, L], [k * DY] * 2, color=C_BED, lw=1.7, zorder=3)
for course in range(1, NC + 1):                          # head and middle joints
    lay = mb.course_layout(course)
    y0, y1 = (course - 1) * DY, course * DY
    for _, (_, c2, _) in zip(lay[:-1], lay[1:]):
        ax.plot([c2 * h] * 2, [y0, y1], color=C_HEAD, lw=1.7, zorder=3)
    for _, c0, nc in lay:
        if nc == 2:
            ax.plot([(c0 + 1) * h] * 2, [y0, y1], color=C_MID, lw=1.3, ls=DASH_MID, zorder=3)
for y in (0.0, HM):                                      # base and top joints
    ax.plot([0, L], [y, y], color=C_BT, lw=3.2, solid_capstyle="butt", zorder=4)
ax.add_patch(Rectangle((0, 0), L, HM, fc="none", ec=C_EDGE, lw=0.8, zorder=2))

# foundation, loading beam, axial load
ax.add_patch(Rectangle((-90, -170), L + 180, 170, fc="#ddd8d0", ec=C_EDGE, lw=0.8,
                       hatch="////", zorder=2))
ax.text(L / 2, -85, "foundation: nodes fixed in x and y", ha="center", va="center",
        fontsize=FS - 0.6, bbox=dict(fc="#ddd8d0", ec="none", pad=0.6), zorder=5)
ax.add_patch(Rectangle((0, HM), L, BEAM, fc="#d4cfc7", ec=C_EDGE, lw=0.8, zorder=2))
ax.text(L / 2, HM + BEAM / 2, "loading beam, $E = 50\\,E_b$", ha="center", va="center",
        fontsize=FS - 0.6, zorder=5)
for x in (450, 730, L / 2, L - 730, L - 450):
    arrow(ax, (x, HM + BEAM + 250), (x, HM + BEAM + 8), lw=1.1, ms=9)
ax.text(L / 2, HM + BEAM + 275, "$N = \\sigma_0 L T$", ha="center", va="bottom", fontsize=FS + 1)

# lever nodes and trusses (to the two beam-top corners)
xl, yh, ylow = L / 2, 1.5 * HEXP, 0.75 * HEXP
for y, ls in ((yh, "-"), (ylow, DASH_LEV)):
    for xc in (0.0, L):
        ax.plot([xl, xc], [y, HM + BEAM], color=C_LEV, lw=1.3, ls=ls, zorder=7)
    ax.plot(xl, y, "o", ms=6.5, color=C_LEV, zorder=8)
arrow(ax, (xl, yh), (xl + 420, yh), lw=1.4, ms=11)
ax.text(xl + 440, yh, "imposed horizontal\ndisplacement", ha="left", va="center")

# dimensions (H0 measured from the foundation, y = 0)
for y, txt, xo in ((yh, "$H_0 = 1.5H = 3375$ mm  ($H = 2250$ mm, test height)", -330),
                   (ylow, "$H_0 = 0.75H = 1688$ mm", -160)):
    ax.plot([xo - 40, xl], [y, y], color="#777", lw=0.6, ls=":", zorder=1)
    dim(ax, (xo, 0), (xo, y), txt, rot=90)
dim(ax, (L + 190, 0), (L + 190, HM), "11 courses × 200 mm = 2200 mm", rot=90)
dim(ax, (0, -330), (L, -330), "$L = 2010$ mm = 13 × 154.6 mm")

# model frame: directions in the empty upper-left corner, origin O at the wall corner
fx, fy = -230, 2560
arrow(ax, (fx, fy), (fx + 260, fy), lw=1.0, ms=8)
arrow(ax, (fx, fy), (fx, fy + 260), lw=1.0, ms=8)
ax.text(fx + 280, fy, "x", va="center")
ax.text(fx, fy + 280, "y", ha="center", va="bottom")
ax.text(fx - 20, fy + 470, "model frame,\norigin O", ha="left", va="bottom",
        fontsize=FS - 0.6, color="#333", linespacing=1.1)
ax.plot(0, 0, "o", ms=4.5, color="#111", zorder=9)
ax.text(-28, 45, "O", ha="right", va="bottom", fontsize=FS, zorder=9)

ax.set_xlim(-520, L + 330)
ax.set_ylim(-1150, yh + 420)
ax.text(-520, yh + 400, "(a) Mesh, joint families, loading beam and lever", fontsize=FS + 2,
        ha="left", va="top")

legend = [Patch(fc=C_UNIT, ec=C_EDGE, lw=0.6, label="full unit (2 quadrilaterals)"),
          Patch(fc=C_HALF, ec=C_EDGE, lw=0.6, label="half unit (1 quadrilateral)"),
          Line2D([], [], color=C_BED, lw=1.7, label="bed joint (500 links)"),
          Line2D([], [], color=C_HEAD, lw=1.7, label="head joint (132 links)"),
          Line2D([], [], color=C_MID, lw=1.3, ls=DASH_MID, label="middle joint (132 links)"),
          Line2D([], [], color=C_BT, lw=3.2, label="base / top joint (26 / 26 links)"),
          Line2D([], [], color=C_LEV, lw=1.3, marker="o", ms=5,
                 label="lever, $H_0 = 1.5H$ (PUP3, PUP4)"),
          Line2D([], [], color=C_LEV, lw=1.3, ls=DASH_LEV, marker="o", ms=5,
                 label="lever, $H_0 = 0.75H$ (PUP2, PUP5)")]
ax.legend(handles=legend, loc="lower left", bbox_to_anchor=(0.03, 0.0), ncol=2,
          frameon=False, fontsize=FS - 0.6, handlelength=2.2, columnspacing=1.0)

# ---------------------------------------------------------------- panel (b)
bx = fig.add_axes([0.575, 0.0, 0.425, 1.0])
bx.set_aspect("equal")
bx.axis("off")
bx.set_xlim(0, 10)
bx.set_ylim(0, 16.2)
bx.text(0.0, 16.0, "(b) Links at one interior node line of a bed joint", fontsize=FS + 2,
        ha="left", va="top")

# exploded blocks: units A and B above (head joint between), unit C's halves below
gx, gy = 0.9, 1.3            # drawn gaps (the joints have zero thickness)
xa0, xa1 = 0.6, 4.55 - gx / 2
xb0, xb1 = 4.55 + gx / 2, 8.5
yu0, yu1 = 12.4, 14.65
yl0, yl1 = yu0 - gy - 2.25, yu0 - gy
for (x0, x1, y0, y1, lab) in ((xa0, xa1, yu0, yu1, "unit A"), (xb0, xb1, yu0, yu1, "unit B"),
                              (xa0, xa1, yl0, yl1, "unit C,\nleft half"),
                              (xb0, xb1, yl0, yl1, "unit C,\nright half")):
    bx.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=C_UNIT, ec=C_EDGE, lw=0.9, zorder=1))
    bx.text((x0 + x1) / 2, (y0 + y1) / 2, lab, ha="center", va="center")
xm = 4.55
bx.plot([xm, xm], [yu0 + 0.05, yu1], color=C_HEAD, lw=1.7, zorder=2)
bx.text(xm, yu1 + 0.15, "head joint", ha="center", va="bottom", fontsize=FS - 0.6, color=C_HEAD)
bx.plot([xm, xm], [yl0, yl1 - 0.05], color=C_MID, lw=1.3, ls=DASH_MID, zorder=2)
bx.text(xm, yl0 - 0.15, "middle joint", ha="center", va="top", fontsize=FS - 0.6, color=C_MID)
bx.plot([xa0, xb1], [(yu0 + yl1) / 2] * 2, color=C_BED, lw=1.0, ls=(0, (1, 2)), zorder=1)
bx.text(xb1 + 0.1, (yu0 + yl1) / 2, "bed\njoint", ha="left", va="center", fontsize=FS - 0.6,
        color=C_BED)

na, nb = (xa1, yu0), (xb0, yu0)          # upper nodes: corners of A and B
nc_, nd = (xa1, yl1), (xb0, yl1)         # lower nodes: either side of C's middle joint
for p, q in ((na, nc_), (nb, nd), (na, nd), (nb, nc_)):
    bx.plot([p[0], q[0]], [p[1], q[1]], color=C_BED, lw=1.8, zorder=3)
for p, lab, dx, ha in ((na, "a", -0.18, "right"), (nb, "b", 0.18, "left"),
                       (nc_, "c", -0.18, "right"), (nd, "d", 0.18, "left")):
    bx.plot(*p, "o", ms=6.5, mfc="white", mec="#222", mew=1.3, zorder=4)
    bx.text(p[0] + dx, p[1], lab, ha=ha, va="center", fontsize=FS + 1, style="italic")
bx.text(0.6, yl0 - 0.85,
        "Nodes a, b, c and d coincide at one point of the\n"
        "bed joint (drawn apart). Four links, a–c, a–d,\n"
        "b–c and b–d, each with area $hT/4$; at a wall\n"
        "edge, one link with area $hT/2$.",
        ha="left", va="top", fontsize=FS - 0.4)

# one link: normal spring, and cohesive spring parallel to the friction floor
bx.text(0.0, 5.95, "Springs in each link, between nodes $i$ and $j$\n"
        "(zero length, drawn apart; the normal and\ntangential directions do not interact)",
        ha="left", va="top", fontsize=FS - 0.4)
y_i, y_j, xs = 1.0, 3.6, 1.15
for y, lab in ((y_i, "i"), (y_j, "j")):
    bx.plot(xs, y, "o", ms=6.5, mfc="white", mec="#222", mew=1.3, zorder=4)
    bx.text(xs - 0.25, y, lab, ha="right", va="center", fontsize=FS + 1, style="italic")
zz_y = [y_i + 0.25 + k * (y_j - y_i - 0.5) / 8 for k in range(9)]
zz_x = [xs + (0.22 if k % 2 else -0.22) if 0 < k < 8 else xs for k in range(9)]
bx.plot([xs, xs], [y_i, y_i + 0.25], color="#333", lw=1.2)
bx.plot(zz_x, zz_y, color="#333", lw=1.2)
bx.plot([xs, xs], [y_j - 0.25, y_j], color="#333", lw=1.2)
bx.text(xs + 0.42, (y_i + y_j) / 2, "normal spring\n(vertical in a\nbed joint):\ntension softening,\ncompression cap",
        ha="left", va="center", fontsize=FS - 0.6, linespacing=1.15)

# tangential pair, drawn horizontally between a bar on node i and a bar on node j
xl0, xl1 = 5.3, 9.1
yc, yf = 2.85, 1.75
bx.plot([xl0, xl0], [yf - 0.35, yc + 0.35], color="#333", lw=1.4)
bx.plot([xl1, xl1], [yf - 0.35, yc + 0.35], color="#333", lw=1.4)
zx = [xl0 + 0.5 + k * (xl1 - xl0 - 1.0) / 10 for k in range(11)]
zy = [yc + (0.2 if k % 2 else -0.2) if 0 < k < 10 else yc for k in range(11)]
bx.plot([xl0, xl0 + 0.5], [yc, yc], color="#333", lw=1.2)
bx.plot(zx, zy, color="#333", lw=1.2)
bx.plot([xl1 - 0.5, xl1], [yc, yc], color="#333", lw=1.2)
xf = (xl0 + xl1) / 2 - 0.35
bx.plot([xl0, xf], [yf, yf], color="#333", lw=1.2)
bx.add_patch(Rectangle((xf, yf - 0.28), 0.7, 0.56, fc="white", ec="#333", lw=1.2))
bx.plot([xf + 0.7, xl1], [yf - 0.08, yf - 0.08], color="#333", lw=1.2)
bx.text((xl0 + xl1) / 2, yc + 0.3, "cohesive spring:\npeak $c\\,A$, softens to 0",
        ha="center", va="bottom", fontsize=FS - 0.6)
bx.text((xl0 + xl1) / 2, yf - 0.42, "friction floor $\\mu_{res}\\,\\sigma_n A$;\n"
        "$\\sigma_n$ fixed before\nlateral loading", ha="center", va="top", fontsize=FS - 0.6)
bx.text((xl0 + xl1) / 2, 4.35, "tangential direction", ha="center", va="bottom",
        fontsize=FS - 0.4, color="#444")

fig.savefig(out, dpi=300, facecolor="white")
print("written", out)
