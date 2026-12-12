"""The four searches of the paper on typical problems (Section 4, Tables 6 and 7).

Searches (Algorithm 2 of the paper): R restarts from the cap, M starts one level above the previous
step, P tries beta*t0 first and then t0, T starts from the previous level and moves in both directions.
P and T return the step of R: the script checks that the accepted levels, and hence the iterates,
coincide with those of R in every run.

Problems, with cap t0 = 1/mu, c in {1/4, 1e-4}, beta = 1/2, w = 1, stopping at the first relative gap
<= 1e-8, 50 Gaussian initial points (seed 416) shared by the searches:
- least squares: f(x) = 1/2 sum_i lambda_i x_i^2 in dimension 32, eigenvalues equally spaced on a logarithmic
  scale between 1 and kappa (mu = 1, L = kappa);
- regularized logistic regression: f(x) = (1/n) sum_i log(1 + exp(-y_i a_i^T x)) + lam/2 |x|^2 with
  n = 500, d = 50, Gaussian data (seed 7); lam = L_data/(kappa - 1), where L_data = |A|^2/(4n), so
  mu = lam and L <= kappa * lam. The minimum f* is computed with Newton's method.

The cost of a run is N_f + w N_g, with N_f the number of trials (the initial evaluation, the same for all
searches, is not counted, as in least_squares.py; the paper counts it, and adding it moves the medians of
the ratios by at most 0.007); the value at the accepted point is kept, so each trial is a single
evaluation of f. The initial points of least squares are those of least_squares.py.
The columns T_wins, ties and M_wins count the starting points where T costs strictly less than M, as much as M,
strictly more than M. R/M_min and R/M_max are the minimum and the maximum of the 50 ratios C_R/C_M; iterations_R/M
is the median of the ratios between the numbers of iterations (that is, of gradients) of R and of M, which is also
that of P and of T, because they have the iterates of R; trials_R, trials_M, trials_P and trials_T are the medians of
the trials per iteration, N_f/N_g. The tables of the experiments section of the paper report these columns, and
check.py checks that they coincide. The last three columns are used in the text of the section:
M_fewer_gradients and M_more_gradients count the starting points where M uses fewer gradients than R and more
gradients than R; threshold_w_R/M is the largest price v such that C_M < C_R at every starting point for every
0 < w < v (inf if this holds for every w). The searches do not depend on w, so the counts N_f and N_g of a run
give its cost at every price.
A run that reaches max_iter iterations without the required precision is an error.
For simplicity the script keeps all the trial points of an iteration and the history of the levels; an
implementation with O(d) memory keeps only the last admissible trial and the current trial point.
Usage: python experiments/compare_searches.py > experiments/compare_searches.csv
"""
import numpy as np

BETA, W, EPS = 0.5, 1.0, 1e-8
SEARCHES = ("R", "M", "P", "T")


def single_run(f, grad, x0, t0, c, fstar, search, max_iter=10 ** 6):
    x = x0.copy()
    fx = f(x)
    nf, ng, j, levels = 0, 0, 0, []
    threshold = fstar + EPS * (fx - fstar)
    while fx > threshold and ng < max_iter:
        g = grad(x)
        ng += 1
        gg = g @ g
        trials = {}

        def test(i):
            nonlocal nf
            if i not in trials:
                t = t0 * BETA ** i
                y = x - t * g
                fy = f(y)
                nf += 1
                trials[i] = (y, fy, fy <= fx - c * t * gg)
            return trials[i][2]

        if search == "R":
            j = 0
            while not test(j):
                j += 1
        elif search == "M":
            j = max(j - 1, 0)
            while not test(j):
                j += 1
        elif search == "P":
            if test(1):
                j = 0 if test(0) else 1
            else:
                j = 2
                while not test(j):
                    j += 1
        else:                                   # T
            if test(j):
                while j > 0 and test(j - 1):
                    j -= 1
            else:
                j += 1
                while not test(j):
                    j += 1
        x, fx, _ = trials[j]
        levels.append(j)
    if fx > threshold:
        raise RuntimeError(f"search {search}: {max_iter} iterations without reaching the required precision")
    return nf + W * ng, levels


def least_squares(kappa, d=32):
    lam = np.geomspace(1, kappa, d)
    return (lambda x: lam @ (x * x) / 2), (lambda x: lam * x), 0.0, 1.0


def logistic(kappa, n=500, d=50, seed=7):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, d))
    y = np.sign(A @ rng.normal(size=d) + 0.5 * rng.normal(size=n))
    L_data = np.linalg.norm(A, 2) ** 2 / (4 * n)
    lam = L_data / (kappa - 1)
    M = y[:, None] * A

    def f(x):
        return np.mean(np.logaddexp(0, -M @ x)) + lam / 2 * (x @ x)

    def grad(x):
        s = 0.5 * (1 - np.tanh(0.5 * (M @ x)))        # sigmoid of -m_i^T x, stable
        return -(M.T @ s) / n + lam * x

    x = np.zeros(d)                                   # f* with Newton's method
    for _ in range(100):
        z = M @ x
        s = 0.5 * (1 - np.tanh(0.5 * z))
        H = (M.T * (s * (1 - s))) @ M / n + lam * np.eye(d)
        x = x - np.linalg.solve(H, grad(x))
    return f, grad, f(x), 1 / lam


def main():
    print("problem,kappa,c,R/M,R/P,R/T,P/M,T/M,P_iterates_of_R,T_iterates_of_R,T_wins,ties,M_wins,"
          "R/M_min,R/M_max,iterations_R/M,trials_R,trials_M,trials_P,trials_T,M_fewer_gradients,M_more_gradients,"
          "threshold_w_R/M")
    for name, builder, dim in (("least_squares", least_squares, 32), ("logistic", logistic, 50)):
        for kappa in (20, 50, 100):
            f, grad, fstar, t0 = builder(kappa)
            for c in (0.25, 1e-4):
                costs = {r: [] for r in SEARCHES}
                iterations = {r: [] for r in SEARCHES}
                equal_ones = {"P": 0, "T": 0}
                for x0 in np.random.default_rng(416).normal(size=(50, dim)):
                    results = {r: single_run(f, grad, x0, t0, c, fstar, r) for r in SEARCHES}
                    for r in SEARCHES:
                        costs[r].append(results[r][0])
                        iterations[r].append(len(results[r][1]))
                    for r in ("P", "T"):
                        equal_ones[r] += results[r][1] == results["R"][1]
                C = {r: np.array(v) for r, v in costs.items()}
                N_g = {r: np.array(v) for r, v in iterations.items()}
                trials = {r: np.median((C[r] - W * N_g[r]) / N_g[r]) for r in SEARCHES}     # N_f / N_g
                rm = C["R"] / C["M"]
                saving = (C["R"] - W * N_g["R"]) - (C["M"] - W * N_g["M"])     # trials of R minus trials of M
                excess = N_g["M"] - N_g["R"]                                    # gradients of M minus those of R
                # at starting point k, C_R - C_M = saving_k - w excess_k: threshold_k is the largest v such that
                # C_M < C_R for every 0 < w < v
                thresholds = np.full(saving.shape, np.inf)
                # With the same trials, M costs less for every w > 0 if it uses fewer gradients.
                no_interval = (saving < 0) | ((saving == 0) & (excess >= 0))
                thresholds[no_interval] = 0.0
                crossing = (saving > 0) & (excess > 0)
                thresholds[crossing] = saving[crossing] / excess[crossing]
                med = lambda a, b: np.median(C[a] / C[b])
                print(f"{name},{kappa},{c:g},{med('R', 'M'):.3f},{med('R', 'P'):.3f},{med('R', 'T'):.3f},"
                      f"{med('P', 'M'):.3f},{med('T', 'M'):.3f},{equal_ones['P']}/50,{equal_ones['T']}/50,"
                      f"{int((C['T'] < C['M']).sum())},{int((C['T'] == C['M']).sum())},"
                      f"{int((C['T'] > C['M']).sum())},{rm.min():.3f},{rm.max():.3f},"
                      f"{np.median(N_g['R'] / N_g['M']):.3f}," + ",".join(f"{trials[r]:.2f}" for r in SEARCHES)
                      + f",{int((excess < 0).sum())},{int((excess > 0).sum())},{thresholds.min():g}", flush=True)


if __name__ == "__main__":
    main()
