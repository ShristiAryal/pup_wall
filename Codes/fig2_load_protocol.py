
import sys  # usage: python fig2_load_protocol.py <output.png>
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})

amps = [0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.6, 0.8, 1.0]
ls, drift = [0, 1], [0.0, 0.0]
for a in amps:
    for sign in (+1, -1, +1, -1):          # two full cycles per amplitude
        ls.append(len(ls))
        drift.append(sign * a)
assert ls[-1] == 45 and drift[2] == 0.025 and ls[drift.index(-0.6) + 2] == 37  # LS37 = end of 2nd 0.6% cycle

fig, ax = plt.subplots(figsize=(7.0, 3.2), dpi=200)
ax.axhline(0, color="0.6", lw=0.6)
ax.plot(ls, drift, "-", color="k", lw=1.0)
ax.plot(ls[2:], drift[2:], "o", color="k", ms=2.5)
ax.plot(ls[:2], drift[:2], "o", mfc="white", mec="k", ms=3.0)
for k, a in enumerate(amps):
    x = 2 + 4 * k
    ax.annotate(f"{a:g}", (x, a), textcoords="offset points", xytext=(0, 4),
                ha="center", fontsize=6.5, color="0.35")
ax.set_xlabel("Load step")
ax.set_ylabel("Nominal drift (%)")
ax.set_xlim(-1, 46.5)
ax.set_ylim(-1.15, 1.15)
ax.set_xticks(range(0, 46, 5))
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(sys.argv[1])
print("saved", sys.argv[1])
