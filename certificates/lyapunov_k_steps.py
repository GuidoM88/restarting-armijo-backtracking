"""k-step Lyapunov certificates for the worst-case cost per decade.

Generalizes lyapunov_two_steps.py (which corresponds to k = 2). The potential
depends on the last k - 1 iterations W = (tau_1, ..., tau_{k-1}): starting
points, trials, accepted points, gradients and values of f. In local
coordinates, with basis (x_0 - x*, g(x_0), gradients at the trials):

    V_W = sum_i a_W,i (f(z_i) - f*) + <Q_W, Gram>,

with Q_W any symmetric matrix. For every window of k consecutive iterations
compatible with the rule, (tau_1, ..., tau_k), the program asks for

    V_(tau_2..tau_k) <= r^(cost of tau_k) V_(tau_1..tau_{k-1})

on the whole class F_{mu,L}, and for every W it asks for V_W >= c (f(last point) - f*).
For fixed r this is an SDP feasibility problem (dual of the PEPs on the windows);
the smallest r is found by bisection and the certificate is checked again
with the primal PEPs. With w = inf the cost of every transition is 1 and r is the
worst-case contraction per iteration.
"""
import argparse
import math

import cvxpy as cp
import numpy as np

from lyapunov import LN10, solve_problem, transitions
from lyapunov_two_steps import POSITIVITY, dual_block, exponent, scatter, pep_constraints


def window(step_list):
    """Geometry of consecutive iterations.

    step_list: for each iteration, the trials [rejected..., accepted].
    Points: x*, x_0, then the trials of each iteration.
    Basis: x_0 - x*, g(x_0), gradients at the trials.
    Also returns, for each iteration, the index of its starting point.
    """
    n = 2 + sum(len(p) for p in step_list)
    X, Gr = np.zeros((n, n)), np.zeros((n, n))
    X[1, 0] = Gr[1, 1] = 1.0
    armijo, starts = [], []
    current, k = 1, 2
    for p in step_list:
        starts.append(current)
        for i, t in enumerate(p):
            X[k] = X[current] - t * Gr[current]
            Gr[k, k] = 1.0
            armijo.append((current, k, t, i == len(p) - 1))
            k += 1
        current = k - 1
    return X, Gr, armijo, starts


def sequences(trans, seq_length):
    """Sequences of compatible consecutive transitions (the arrival state is the next starting state)."""
    out = [(t,) for t in range(len(trans))]
    for _ in range(seq_length - 1):
        out = [s + (t,) for s in out for t in range(len(trans)) if trans[t][0] == trans[s[-1]][1]]
    return out


def admissible(rule, mu, L, w, r, k):
    states, trans = transitions(rule, mu, L)
    steps = [list(rej) + [t_acc] for _, _, rej, t_acc in trans]
    windows = sequences(trans, k - 1)
    index_of = {W: i for i, W in enumerate(windows)}
    dim = [2 + sum(len(steps[t]) for t in W) for W in windows]
    a = [cp.Variable(d - 1) for d in dim]                       # points excluding x*
    Q = [cp.Variable((d, d), symmetric=True) for d in dim]
    fvec = [cp.hstack([-cp.sum(ai), ai]) for ai in a]
    constraints = []
    for i, W in enumerate(windows):                            # positivity
        X, Gr, armijo, _ = window([steps[t] for t in W])
        Cs, bs = pep_constraints(X, Gr, armijo, mu, L)
        n = len(X)
        e = np.eye(n)
        constraints += dual_block(Cs, bs, -Q[i], POSITIVITY * (e[n - 1] - e[0]) - fvec[i])
    for S in sequences(trans, k):                                # decrease
        first, second = index_of[S[:-1]], index_of[S[1:]]
        X, Gr, armijo, starts = window([steps[t] for t in S])
        Cs, bs = pep_constraints(X, Gr, armijo, mu, L)
        n = len(X)
        rho = r ** exponent(trans[S[-1]][2], w)
        n1 = dim[first]                                         # the first window takes the first n1 points
        P1 = np.eye(n)[:, :n1]
        idx1 = list(range(n1))
        s = starts[1]                                            # start of the second window
        idx2 = [0, s] + list(range(s + 1, n))
        P2 = np.column_stack([X[s], Gr[s]] + [Gr[j] for j in range(s + 1, n)])
        Phi = P2 @ Q[second] @ P2.T - rho * (P1 @ Q[first] @ P1.T)
        phiF = scatter(idx2, n) @ fvec[second] - rho * (scatter(idx1, n) @ fvec[first])
        constraints += dual_block(Cs, bs, Phi, phiF)
    prob = cp.Problem(cp.Minimize(0), constraints)
    if not solve_problem(prob):
        return False, None
    return True, (windows, [ai.value for ai in a], [Qi.value for Qi in Q])


def primal_check(rule, mu, L, w, r, k, pot):
    """For each window of k iterations: max V_after with V_before = 1, divided by r^cost."""
    states, trans = transitions(rule, mu, L)
    steps = [list(rej) + [t_acc] for _, _, rej, t_acc in trans]
    windows, a, Q = pot
    index_of = {W: i for i, W in enumerate(windows)}
    worst = 0.0
    for S in sequences(trans, k):
        first, second = index_of[S[:-1]], index_of[S[1:]]
        X, Gr, armijo, starts = window([steps[t] for t in S])
        Cs, bs = pep_constraints(X, Gr, armijo, mu, L)
        n = len(X)
        n1 = len(a[first]) + 1
        P1, idx1 = np.eye(n)[:, :n1], list(range(n1))
        s = starts[1]
        idx2 = [0, s] + list(range(s + 1, n))
        P2 = np.column_stack([X[s], Gr[s]] + [Gr[j] for j in range(s + 1, n)])
        G, F = cp.Variable((n, n), PSD=True), cp.Variable(n)
        V = lambda ai, Qi, idx, P: (np.concatenate([[-ai.sum()], ai]) @ F[idx]
                                    + cp.trace((P @ Qi @ P.T) @ G))
        con = [cp.trace(Ck @ G) + bk @ F <= 0 for Ck, bk in zip(Cs, bs)]
        con.append(V(a[first], Q[first], idx1, P1) == 1)
        prob = cp.Problem(cp.Maximize(V(a[second], Q[second], idx2, P2)), con)
        prob.solve(solver="CLARABEL")
        worst = max(worst, prob.value / r ** exponent(trans[S[-1]][2], w))
    return worst


def best_r(rule, mu, L, w, k, tol=1e-7, lo=0.0, hi=1.0):
    ok, pot = admissible(rule, mu, L, w, hi, k)
    if not ok:
        raise RuntimeError(f"no certificate with r = {hi}")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        ok, p = admissible(rule, mu, L, w, mid, k)
        if ok:
            hi, pot = mid, p
        else:
            lo = mid
    return hi, pot


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mu", type=float, default=1.0)
    ap.add_argument("--L", type=float, nargs="+", default=[10.0])
    ap.add_argument("--w", type=float, nargs="+", default=[math.inf])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--rules", nargs="+", default=["memory", "restart"])
    ap.add_argument("--r-min", type=float, default=0.0, help="known lower endpoint for the bisection")
    ap.add_argument("--r-max", type=float, default=1.0, help="known upper endpoint for the bisection")
    a = ap.parse_args()
    print("L,rule,w,k,r,D_certificate,primal_check")
    for L in a.L:
        for rule in a.rules:
            for w in a.w:
                r, pot = best_r(rule, a.mu, L, w, a.k, lo=a.r_min, hi=a.r_max)
                verify = primal_check(rule, a.mu, L, w, r, a.k, pot)
                print(f"{L:g},{rule},{w:g},{a.k},{r:.7f},{LN10 / -math.log(r):.4f},{verify:.6f}",
                      flush=True)


if __name__ == "__main__":
    main()
