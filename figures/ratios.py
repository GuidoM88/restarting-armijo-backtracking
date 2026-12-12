"""Figure of the paper: certified lower bounds on D_R / D_M along kappa and along theta.

For each piece of the exact summaries (exact/kappa_interval.json, exact/theta_octave.json),
read from the certificate and witness files and not from the summary, the restart witness (m trials, p iterations,
rho = s^2 per period) and the memory certificate (factor r per iteration) give

    D_R / D_M >= (m + p w) ln(1/r) / ((2 + w) ln(1/rho)),

which is constant on the piece. The figure draws this bound at w = 1, 2, 4; above 1 the separation is
proved (verify.py checks the thresholds in exact arithmetic). The jumps fall where the witness or the
certificate changes; at the common endpoints both bounds hold.

Usage, from the repository root:  python figures/ratios.py   -> figures/ratios.pdf
"""
import json
import math
import sys
from fractions import Fraction as Fr
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PRICES = (1, 2, 4)
# single-hue ordinal ramp (light -> dark with w), plus line styles for grayscale printing
COLORS = {1: "#84b9f3", 2: "#257de0", 4: "#0e3d7e"}
STYLES = {1: "-", 2: (0, (5, 2)), 4: (0, (5, 1.5, 1.5, 1.5))}
INK, SECONDARY, GRID = "#1f2328", "#59636e", "#d8dee4"


def pieces(summary, dict_key, scale):
    d = json.load(open(ROOT / summary))
    out = []
    for t in d["pieces"]:
        a, b = (Fr(v) * scale for v in t[dict_key])
        g = json.load(open(ROOT / t["witness"]))
        cycle = g["cycle"].split("|")
        m, p = sum(len(it.split(",")) for it in cycle), len(cycle)
        c = json.load(open(ROOT / t["certificate"]))
        # r and s from the certificate and witness files, the same ones that verify.py checks
        ln_r = math.log(1 / float(Fr(c["r"])))
        ln_rho = math.log(1 / float(Fr(g["s"]) ** 2))
        out.append((float(a), float(b), {w: (m + p * w) * ln_r / ((2 + w) * ln_rho) for w in PRICES}))
    return out


def main(output=ROOT / "figures" / "ratios.pdf"):
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
                         "pdf.fonttype": 42, "axes.edgecolor": SECONDARY, "axes.labelcolor": INK,
                         "xtick.color": SECONDARY, "ytick.color": SECONDARY})
    panels = (("exact/kappa_interval.json", "L", 1, r"(a) $t_0=1/\mu$, condition number $\kappa$",
               r"$\kappa$"),
              ("exact/theta_octave.json", "u", 7, r"(b) $\kappa=7$, first trial $\theta=t_0L$", r"$\theta$"))
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.55), sharey=True, layout="constrained")
    for i, (ax, (summary, dict_key, scale, title, tag)) in enumerate(zip(axes, panels)):
        data = pieces(summary, dict_key, scale)
        borders = [a for a, _, _ in data] + [data[-1][1]]
        ax.axhline(1, color=SECONDARY, linewidth=0.8, zorder=1)
        for w in PRICES:
            vals = [v[w] for _, _, v in data]
            ax.stairs(vals, borders, baseline=None, color=COLORS[w], linestyle=STYLES[w], linewidth=1.6,
                      label=rf"$w={w}$", zorder=3)
            if i == len(panels) - 1:                 # direct labels only on the right; the legend on the left
                ax.annotate(rf"$w={w}$", (borders[-1], vals[-1]), xytext=(3, 0), textcoords="offset points",
                            va="center", ha="left", fontsize=8, color=INK, annotation_clip=False)
        ax.set_xlim(borders[0], borders[-1])
        ax.set_ylim(0.98, 1.66)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel(tag)
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2.5)
    axes[0].set_ylabel(r"certified lower bound on $D_\mathrm{R}/D_\mathrm{M}$")
    axes[0].legend(loc="upper left", frameon=False, ncols=3, fontsize=8, handlelength=2.4, columnspacing=1.0)
    fig.savefig(output)
    if len(sys.argv) > 1:                              # raster preview to check the layout
        fig.savefig(sys.argv[1], dpi=200)
    plt.close(fig)
    print(f"figure saved to {output}")


if __name__ == "__main__":
    main()
