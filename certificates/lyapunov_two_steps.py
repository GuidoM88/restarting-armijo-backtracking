"""Two-step Lyapunov certificates for the worst-case cost per decade.

Unlike lyapunov.py, the potential depends not only on the current point but on
the whole last iteration tau (starting point x, trials y_1..y_m, accepted
point x+). In local coordinates, with basis (x - x*, g(x), g(y_1), ...):

    V_tau = sum_i a_tau,i (f(z_i) - f*) + <Q_tau, Gram>,

where z_i ranges over x and the trials, and Q_tau is any symmetric matrix.
For every pair of consecutive transitions (tau1, tau2) compatible with the
rule the program asks for

    V_tau2(iteration k) <= r^(trials of tau2 + w) V_tau1(iteration k - 1)

on the whole class F_{mu,L}. It also asks for V_tau >= c (f(x+) - f*), so that the
potential controls the error. For fixed r, everything reduces to an SDP
feasibility problem (dual of the PEPs on the two iterations). The one-step potential
is a special case, so this certificate cannot be worse.
"""
import argparse
import itertools
import math

import cvxpy as cp
import numpy as np

from lyapunov import C, LN10, solve_problem, transitions

POSITIVITY = 1e-3


def pep_constraints(X, Gr, armijo, mu, L):
    """Constraints <C_k, G> + b_k . F <= 0: interpolation on all pairs and Armijo tests.

    armijo: list of (current point, trial, step, accepted).
    """
    n = len(X)
    sym = lambda u, v: 0.5 * (np.outer(u, v) + np.outer(v, u))
    coef = 1.0 / (2.0 * (1.0 - mu / L))
    Cs, bs = [], []
    for i, j in itertools.permutations(range(n), 2):
        dx, dg = X[i] - X[j], Gr[i] - Gr[j]
        Cs.append(sym(Gr[j], dx) + coef * (np.outer(dg, dg) / L + mu * np.outer(dx, dx)
                                           - 2 * mu / L * sym(dg, dx)))
        b = np.zeros(n)
        b[j] += 1.0
        b[i] -= 1.0
        bs.append(b)
    for ic, ip, t, acc in armijo:
        sgn = 1.0 if acc else -1.0
        b = np.zeros(n)
        b[ip] += 1.0
        b[ic] -= 1.0
        Cs.append(sgn * C * t * np.outer(Gr[ic], Gr[ic]))
        bs.append(sgn * b)
    return np.array(Cs), np.array(bs)


def iteration(steps):
    """Local geometry of an iteration: points x*, x, trials; basis x - x*, g(x), g(trials)."""
    n = len(steps) + 2
    X, Gr = np.zeros((n, n)), np.zeros((n, n))
    X[1, 0] = Gr[1, 1] = 1.0
    for i, t in enumerate(steps):
        X[2 + i] = X[1] - t * Gr[1]
        Gr[2 + i, 2 + i] = 1.0
    armijo = [(1, 2 + i, t, i == len(steps) - 1) for i, t in enumerate(steps)]
    return X, Gr, armijo


def pair(steps1, steps2):
    """Geometry of two consecutive iterations and the embeddings of the two local bases."""
    n1, n2 = len(steps1), len(steps2)
    n = 2 + n1 + n2
    X, Gr = np.zeros((n, n)), np.zeros((n, n))
    X[1, 0] = Gr[1, 1] = 1.0
    for i, t in enumerate(steps1):
        X[2 + i] = X[1] - t * Gr[1]
        Gr[2 + i, 2 + i] = 1.0
    k = 1 + n1                                    # x_k: last trial of the first iteration
    for j, t in enumerate(steps2):
        X[2 + n1 + j] = X[k] - t * Gr[k]
        Gr[2 + n1 + j, 2 + n1 + j] = 1.0
    armijo = ([(1, 2 + i, t, i == n1 - 1) for i, t in enumerate(steps1)]
              + [(k, 2 + n1 + j, t, j == n2 - 1) for j, t in enumerate(steps2)])
    idx1 = [0, 1] + [2 + i for i in range(n1)]
    P1 = np.column_stack([X[1], Gr[1]] + [Gr[2 + i] for i in range(n1)])
    idx2 = [0, k] + [2 + n1 + j for j in range(n2)]
    P2 = np.column_stack([X[k], Gr[k]] + [Gr[2 + n1 + j] for j in range(n2)])
    return X, Gr, armijo, (idx1, P1), (idx2, P2)


def dual_block(Cs, bs, Phi, phiF):
    """max (<Phi, G> + phiF . F) <= 0 on the constraints: multipliers, equality on F, LMI."""
    K, d = Cs.shape[0], Cs.shape[1]
    lam = cp.Variable(K, nonneg=True)
    M = cp.reshape(Cs.reshape(K, d * d).T @ lam, (d, d), order="C")
    E = M - Phi
    # All the vectors b_k and phiF sum to zero: the row of f* (index 0) is
    # redundant and would make the solver's system singular, so it is omitted.
    return [bs[:, 1:].T @ lam == phiF[1:], 0.5 * (E + E.T) >> 0]


def scatter(idx, n):
    S = np.zeros((n, len(idx)))
    for i, j in enumerate(idx):
        S[j, i] = 1.0
    return S


def exponent(rejected, w):
    """Cost units of a transition: trials + w, or 1 if w is infinite.

    With infinite w the cost of the trials is negligible and r becomes the
    contraction per iteration: ln 10 / (-ln r) is then the number of
    iterations (that is, of gradients) per decade in the worst case.
    """
    return 1.0 if math.isinf(w) else len(rejected) + 1 + w


def admissible(rule, mu, L, w, r):
    states, trans = transitions(rule, mu, L)
    steps = [list(rej) + [t_acc] for _, _, rej, t_acc in trans]
    a = [cp.Variable(len(p) + 1) for p in steps]            # coefficients on x and the trials
    Q = [cp.Variable((len(p) + 2, len(p) + 2), symmetric=True) for p in steps]
    fvec = [cp.hstack([-cp.sum(ai), ai]) for ai in a]       # includes f* with the opposite sign
    constraints = []
    # Positivity: c (f(x+) - f*) - V_tau <= 0 on the PEP of one iteration.
    for t, p in enumerate(steps):
        X, Gr, armijo = iteration(p)
        Cs, bs = pep_constraints(X, Gr, armijo, mu, L)
        n = len(X)
        e = np.eye(n)
        constraints += dual_block(Cs, bs, -Q[t], POSITIVITY * (e[n - 1] - e[0]) - fvec[t])
    # Decrease on every compatible pair.
    for t1, (s1, s1n, _, _) in enumerate(trans):
        for t2, (s2, _, rej2, _) in enumerate(trans):
            if s2 != s1n:
                continue
            rho = r ** exponent(rej2, w)
            X, Gr, armijo, (idx1, P1), (idx2, P2) = pair(steps[t1], steps[t2])
            Cs, bs = pep_constraints(X, Gr, armijo, mu, L)
            n = len(X)
            Phi = P2 @ Q[t2] @ P2.T - rho * (P1 @ Q[t1] @ P1.T)
            phiF = scatter(idx2, n) @ fvec[t2] - rho * (scatter(idx1, n) @ fvec[t1])
            constraints += dual_block(Cs, bs, Phi, phiF)
    prob = cp.Problem(cp.Minimize(0), constraints)
    if not solve_problem(prob):
        return False, None
    return True, ([ai.value for ai in a], [Qi.value for Qi in Q])


def primal_check(rule, mu, L, w, r, pot):
    """For each pair: max V_tau2 with V_tau1 = 1, divided by r^(trials + w). It must be <= 1."""
    states, trans = transitions(rule, mu, L)
    steps = [list(rej) + [t_acc] for _, _, rej, t_acc in trans]
    a, Q = pot
    worst = 0.0
    for t1, (s1, s1n, _, _) in enumerate(trans):
        for t2, (s2, _, rej2, _) in enumerate(trans):
            if s2 != s1n:
                continue
            X, Gr, armijo, (idx1, P1), (idx2, P2) = pair(steps[t1], steps[t2])
            Cs, bs = pep_constraints(X, Gr, armijo, mu, L)
            n = len(X)
            G = cp.Variable((n, n), PSD=True)
            F = cp.Variable(n)
            V = lambda ai, Qi, idx, P: (np.concatenate([[-ai.sum()], ai]) @ F[idx]
                                        + cp.trace((P @ Qi @ P.T) @ G))
            con = [cp.trace(Ck @ G) + bk @ F <= 0 for Ck, bk in zip(Cs, bs)]
            con.append(V(a[t1], Q[t1], idx1, P1) == 1)
            prob = cp.Problem(cp.Maximize(V(a[t2], Q[t2], idx2, P2)), con)
            prob.solve(solver="CLARABEL")
            worst = max(worst, prob.value / r ** exponent(rej2, w))
    return worst


def best_r(rule, mu, L, w, tol=1e-7):
    lo, hi = 0.0, 1.0
    ok, pot = admissible(rule, mu, L, w, hi)
    if not ok:
        raise RuntimeError("no certificate even with r = 1")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        ok, p = admissible(rule, mu, L, w, mid)
        if ok:
            hi, pot = mid, p
        else:
            lo = mid
    return hi, pot


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mu", type=float, default=1.0)
    ap.add_argument("--L", type=float, nargs="+", default=[5.0])
    ap.add_argument("--w", type=float, nargs="+", default=[1, 2, 4, 8, 32])
    ap.add_argument("--rules", nargs="+", default=["memory", "restart"])
    a = ap.parse_args()
    print("L,rule,w,r,D_certificate,primal_check")
    for L in a.L:
        for rule in a.rules:
            for w in a.w:
                r, pot = best_r(rule, a.mu, L, w)
                verify = primal_check(rule, a.mu, L, w, r, pot)
                print(f"{L:g},{rule},{w:g},{r:.7f},{LN10 / -math.log(r):.4f},{verify:.6f}",
                      flush=True)


if __name__ == "__main__":
    main()
