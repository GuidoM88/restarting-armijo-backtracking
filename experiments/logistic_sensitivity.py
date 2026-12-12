"""Sensitivity to the data of the comparison between T and M on logistic regression (Table 8 of the paper).

As in compare_searches.py, with κ = 100, c in {1/4, 1e-4}, the same 50 starting points (seed 416) and the same
threshold; only the data seed (matrix and labels) changes, from 0 to 9. Seed 7 is the one of
compare_searches.py. For each data set and each c: median of the paired ratios C_T/C_M at w = 1, number of
starting points where T costs strictly less than M, as much as M and strictly more than M (at w = 1), and median
of C_T/C_M at w = 4, with the same counts N_f, N_g reweighted. The cost excludes the common initial evaluation.
Usage: python experiments/logistic_sensitivity.py > experiments/logistic_sensitivity.csv
"""
import numpy as np

from compare_searches import W, single_run, logistic


def counts(f, grad, x0, t0, c, fstar, search):
    """(N_f, N_g) of a run; single_run() returns N_f + W N_g and the accepted levels."""
    cost, levels = single_run(f, grad, x0, t0, c, fstar, search)
    ng = len(levels)
    return int(cost - W * ng), ng


def main():
    starting_points = np.random.default_rng(416).normal(size=(50, 50))
    print("seed,c,median_T_over_M_w1,T_wins,ties,M_wins,median_T_over_M_w4")
    for seed in range(10):
        f, grad, fstar, t0 = logistic(100, seed=seed)
        for c in (0.25, 1e-4):
            tallies = {r: np.array([counts(f, grad, x0, t0, c, fstar, r) for x0 in starting_points]) for r in ("M", "T")}
            cost_t, cost_m = tallies["T"].sum(axis=1), tallies["M"].sum(axis=1)
            a_four = np.median((tallies["T"] @ (1, 4)) / (tallies["M"] @ (1, 4)))
            print(f"{seed},{c:g},{np.median(cost_t / cost_m):.6f},{int((cost_t < cost_m).sum())},"
                  f"{int((cost_t == cost_m).sum())},{int((cost_t > cost_m).sum())},{a_four:.6f}", flush=True)


if __name__ == "__main__":
    main()
