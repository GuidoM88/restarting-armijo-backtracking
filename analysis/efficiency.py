"""Cost per decade in the asymptotic worst case, as a function of the gradient price w.

Reads the CSV files written by cycles.py. By repeating a feasible cycle, the adversary
imposes a cost of

    D(w) = ln(10) * (trials + w * iterations) / (-ln rho)

budget units to reduce the error by a factor 10. D is a straight line in w. The
worst cost of a rule is the upper envelope of the lines of its cycles: it is a
lower bound on the true asymptotic worst case, because only the computed cycles
are considered.
"""
import argparse
import csv
import math
from pathlib import Path

LN10 = math.log(10)


def straight_lines(routes):
    """{(mu, L): {rule: [(intercept, slope, period, rho, variation), ...]}}.

    variation is the relative difference between the last two ratios: it measures
    how far the estimate of rho still is from convergence. If the same cycle
    appears in several files, the estimate with more repetitions is kept.
    """
    best_ones = {}
    for route in routes:
        with open(route, newline="") as fh:
            for r in csv.DictReader(fh):
                if r["feasible"] != "True":
                    continue
                dict_key = (float(r["mu"]), float(r["L"]), r["rule"], r["period"])
                if int(r["repetitions"]) > int(best_ones.get(dict_key, {"repetitions": -1})["repetitions"]):
                    best_ones[dict_key] = r
    out = {}
    for (mu, L, rule, period), r in best_ones.items():
        rho, prec = float(r["rho"]), float(r["rho_previous"])
        a = LN10 / (-math.log(rho))
        variation = abs(rho - prec) / rho if not math.isnan(prec) else float("nan")
        out.setdefault((mu, L), {}).setdefault(rule, []).append(
            (a * int(r["period_trials"]), a * int(r["period_iterations"]), period, rho, variation))
    return out


def envelope(lines, wmax):
    """Upper envelope of the lines q + m*w on [0, wmax]: list of (w_start, line)."""
    w, out = 0.0, []
    while True:
        best = max(lines, key=lambda l: (l[0] + w * l[1], l[1]))
        out.append((w, best))
        cuts = [(l[0] - best[0]) / (best[1] - l[1])
                for l in lines if l[1] > best[1]]
        cuts = [t for t in cuts if t > w + 1e-12]
        if not cuts or min(cuts) > wmax:
            return out
        w = min(cuts)


def evaluate(inv, w):
    q, m = max((chunk[1][:2] for chunk in inv), key=lambda l: l[0] + w * l[1])
    return q + m * w


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", nargs="+", type=Path)
    p.add_argument("--wmax", type=float, default=40.0)
    p.add_argument("--w", type=float, nargs="+", default=[1, 2, 3, 4, 6, 8, 12, 16, 24, 32])
    p.add_argument("--max-variation", type=float, default=0.02,
                   help="exclude from the envelope the cycles whose rho has not converged yet")
    a = p.parse_args()
    for (mu, L), per_rule in sorted(straight_lines(a.csv).items()):
        print(f"\n=== mu = {mu:g}, L = {L:g} ===")
        reliable = {}
        for rule in ("restart", "memory"):
            print(f"{rule}: feasible cycles")
            reliable[rule] = []
            for line in sorted(per_rule[rule], key=lambda l: l[2]):
                q, m, period, rho, var = line
                ok = not math.isnan(var) and var <= a.max_variation
                if ok:
                    reliable[rule].append(line)
                print(f"   [{period}]  rho = {rho:.6f}  variation {100 * var:.2f}%"
                      f"  D(w) = {q:.4f} + {m:.4f} w{'' if ok else '  (excluded: not converged)'}")
        inv = {}
        for rule in ("restart", "memory"):
            inv[rule] = envelope(reliable[rule], a.wmax)
            print(f"{rule}: worst cycle on each range of w")
            for w0, (q, m, period, rho, var) in inv[rule]:
                print(f"   from w = {w0:7.3f}: [{period}]  D(w) = {q:.4f} + {m:.4f} w"
                      f"  (variation of rho {100 * var:.2f}%)")
        print("   w     D restart      D memory    ratio")
        for w in a.w:
            dr, dm = evaluate(inv["restart"], w), evaluate(inv["memory"], w)
            print(f"{w:6g}   {dr:11.4f}   {dm:9.4f}   {dr / dm:8.4f}")


if __name__ == "__main__":
    main()
