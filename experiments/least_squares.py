"""Actual cost of the two rules on least squares (second implementation of R and M, Section 4).

f(x) = 1/2 sum_i lambda_i x_i^2 in 32 dimensions, with eigenvalues equally spaced on a logarithmic scale
between 1 and kappa; 50 Gaussian initial points (seed 416), the same for every configuration.
Both rules use t0 = 1 (that is, 1/mu), beta = 1/2, w = 1 and stop at the first relative gap
<= 1e-8. For each configuration: median, minimum and maximum of the paired ratio
cost(restart) / cost(memory), with cost = N_f + w N_g.

This is a finite-precision check on typical instances, not an estimate of the worst case.
Usage: python experiments/least_squares.py
"""
import numpy as np

W = 1


def cost(x, lam, c, memory):
    x = x.copy()
    gap = lam @ (x * x) / 2
    threshold = 1e-8 * gap
    nf = ng = 0
    prec = 1.0
    while gap > threshold:
        g = lam * x
        ng += 1
        t = min(1.0, 2 * prec) if memory else 1.0
        gg = g @ g
        while True:
            trial = x - t * g
            new = lam @ (trial * trial) / 2
            nf += 1
            if new <= gap - c * t * gg:
                break
            t /= 2
        x, gap, prec = trial, new, t
    return nf + W * ng


def main():
    starting_points = np.random.default_rng(416).normal(size=(50, 32))
    print("kappa,c,median,minimum,maximum,memory_cheaper")
    for kappa in (20, 50, 100):
        lam = np.geomspace(1, kappa, starting_points.shape[1])
        for c in (0.25, 1e-4):
            r = np.array([cost(x, lam, c, False) / cost(x, lam, c, True) for x in starting_points])
            print(f"{kappa},{c:g},{np.median(r):.3f},{r.min():.3f},{r.max():.3f},{int((r > 1).sum())}/{len(r)}")


if __name__ == "__main__":
    main()
