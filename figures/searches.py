"""First figure of the paper: worst-case costs per decade at kappa = 7 of the searches with the iterates of R.

Relative to D_P(w) = D_M(w) = (2 + w) c0, with c0 = ln10 / ln(16/9):
- R, restarting: (3 + w) / (2 + w), exact (Theorem 5);
- T, two-way, on the whole class: certified band of Proposition 12. Below,
  max{(2 + w) c0, (7 + 2w) h}, with h = ln10 / ln(1/s^2) and s from the witness exact/searches/witness_T_AC_L7.json.
  Above, (4 + w) U / 5 for w <= 1, with U = ln10 / ln(1/q) and q from the certificate at w = 1; between 1 and W = 19/6
  the chord between U and (2 + W) c0 (convexity, Lemma 1); from W on, (2 + w) c0 (certificate at W);
- T on quadratics only: certified band of Proposition 13, built in the same way with the alternating quadratic
  (k = 1298/291) below and the polynomial certificates of exact/searches/quadratics_T.json above
  (w = 1 and w = 3/2), plus the line 7 (4 + w) c0 / 11 for w <= 3/2;
- the gray bands contain the thresholds w_Q (quadratics: between the crossing of the lower bound of the alternating
  quadratic and 3/2) and w* (general class: between the crossing w0 of the witness and W).

Usage, from the repository root:  python figures/searches.py   -> figures/searches.pdf
"""
import json
import math
import sys
from fractions import Fraction as Fr
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEARCHES = ROOT / "exact" / "searches"
# categorical hues (T blue, R orange) checked with a palette validator; text and axes as in ratios.py
BLUE, LIGHT_BLUE, PALE_BLUE, ORANGE = "#257de0", "#cce3fd", "#eef5fd", "#f47230"
INK, SECONDARY, GRID, THRESHOLD = "#1f2328", "#59636e", "#d8dee4", "#eef1f4"


def constants():
    c0 = math.log(10) / math.log(16 / 9)
    s = Fr(json.load(open(SEARCHES / "witness_T_AC_L7.json"))["s"])
    q = Fr(json.load(open(SEARCHES / "certificate_T_L7_w1.json"))["q"])
    W = float(Fr(json.load(open(SEARCHES / "certificate_T_L7_w19_6.json"))["w"]))
    general = dict(h=math.log(10) / -math.log(float(s * s)), U=math.log(10) / -math.log(float(q)), W=W)
    general["w0"] = (7 * general["h"] - 2 * c0) / (c0 - 2 * general["h"])
    # quadratics: polynomial certificates at L = 7 (w = 1 with factors q^(m+1), w = 3/2) and alternating quadratic
    cert = {(Fr(d["L"]), Fr(d["w"])): d for d in json.load(open(SEARCHES / "quadratics_T.json"))}
    q_q = math.sqrt(float(Fr(cert[(7, 1)]["factors_per_trial_count"][0])))     # rho_1 = q^2
    k = Fr(1298, 291)
    a = 6 * (k - 1) / (1 + k * k)
    s_q = (1 - (2 - a) / 2) * (1 - (2 - a) / 8)
    quadratics = dict(h=math.log(10) / -math.log(float(s_q * s_q)), U=math.log(10) / -math.log(q_q),
                      W=float(Fr(next(d["w"] for (L, w), d in cert.items() if L == 7 and w != 1))))
    quadratics["w0"] = (7 * quadratics["h"] - 2 * c0) / (c0 - 2 * quadratics["h"])
    return c0, general, quadratics


def band(w, c0, h, U, W, straight_line=None):
    """Certified endpoints of the band of T (general class or quadratics), divided by (2 + w) c0."""
    base = (2 + w) * c0
    low = np.maximum(base, (7 + 2 * w) * h)
    chord = U + (w - 1) * ((2 + W) * c0 - U) / (W - 1)
    high = np.where(w <= 1, (4 + w) * U / 5, np.where(w <= W, np.minimum(chord, U + (w - 1) * c0), base))
    if straight_line is not None:
        high = np.where(w <= W, np.minimum(high, straight_line(w)), high)
    return low / base, high / base


def main(output=ROOT / "figures" / "searches.pdf"):
    c0, gen, quad = constants()
    w = np.linspace(0.01, 5, 1200)
    g_low, g_high = band(w, c0, gen["h"], gen["U"], gen["W"])
    q_low, q_high = band(w, c0, quad["h"], quad["U"], quad["W"], straight_line=lambda x: 7 * (4 + x) * c0 / 11)

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
                         "pdf.fonttype": 42, "axes.edgecolor": SECONDARY, "axes.labelcolor": INK,
                         "xtick.color": SECONDARY, "ytick.color": SECONDARY})
    fig, ax = plt.subplots(figsize=(6.3, 2.6), layout="constrained")
    for data, name in ((gen, r"$w_*$"), (quad, r"$w_Q$")):     # intervals that contain the two thresholds
        ax.axvspan(data["w0"], data["W"], color=THRESHOLD, zorder=0, linewidth=0)
        ax.text((data["w0"] + data["W"]) / 2, 1.535, name, ha="center", va="top", fontsize=9, color=INK)
    ax.axhline(1, color=SECONDARY, linewidth=0.8, zorder=2)
    ax.fill_between(w, g_low, g_high, color=LIGHT_BLUE, linewidth=0, zorder=2)
    for border in (g_low, g_high):
        ax.plot(w, border, color=BLUE, linewidth=1.0, zorder=3)
    ax.fill_between(w, q_low, q_high, color=PALE_BLUE, linewidth=0, zorder=2)
    for border in (q_low, q_high):
        ax.plot(w, border, color=BLUE, linewidth=0.9, linestyle=(0, (4, 2)), zorder=3)
    ax.plot(w, (3 + w) / (2 + w), color=ORANGE, linewidth=1.6, zorder=4)
    # direct labels on the right (in the text color); legend for the two bands of T
    ax.annotate("R, restart", (5, 8 / 7), xytext=(4, 0), textcoords="offset points", va="center", ha="left",
                fontsize=8, color=INK, annotation_clip=False)
    ax.annotate("P (same cost as M)", (5, 1), xytext=(4, 0), textcoords="offset points", va="center", ha="left",
                fontsize=8, color=INK, annotation_clip=False)
    handles = [matplotlib.patches.Patch(facecolor=LIGHT_BLUE, edgecolor=BLUE, linewidth=1.0),
               matplotlib.patches.Patch(facecolor=PALE_BLUE, edgecolor=BLUE, linewidth=0.9, linestyle=(0, (4, 2)))]
    ax.legend(handles, ["T, all functions", "T, quadratics only"], loc="upper right", bbox_to_anchor=(1.0, 0.82),
              frameon=False, fontsize=8, handlelength=2.2)
    ax.set_xlim(0, 5)
    ax.set_ylim(0.98, 1.54)
    ax.set_xlabel(r"price of a gradient $w$")
    ax.set_ylabel(r"$D_\pi(w)\,/\,D_\mathrm{P}(w)$")
    ax.set_title(r"$\kappa=7$, $t_0=1/\mu$: R, P and T have the same iterates", fontsize=9, color=INK,
                 loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.5)
    fig.savefig(output)
    if len(sys.argv) > 1:                              # raster preview to check the layout
        fig.savefig(sys.argv[1], dpi=200)
    plt.close(fig)
    print(f"figure saved to {output}")


if __name__ == "__main__":
    main()
