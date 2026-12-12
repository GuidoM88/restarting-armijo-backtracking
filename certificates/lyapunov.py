"""Lyapunov certificates for the cost per decade in the asymptotic worst case.

The state s of a rule is the level of the first step tried (restarting has
a single state). For each state the program searches for a potential

    V_s(x) = a_s (f(x) - f*) + p_s ||g||^2 + q_s <g, x - x*> + u_s ||x - x*||^2,

with a_s > 0 and the matrix [[u_s, q_s/2], [q_s/2, p_s]] positive semidefinite, so
that V_s >= a_s (f - f*). It asks that for every transition s -> s' (m rejections,
then one acceptance)

    V_s'(x+) <= r^(m + 1 + w) V_s(x)

for every function of the class F_{mu,L} and every point x. For fixed r, each
condition is equivalent to the existence of multipliers for the one-step PEP
(duality): this is an SDP feasibility problem, linear in the coefficients of the
potentials. The smallest feasible r is found by bisection, then the
certificate found is checked again by solving the primal PEP of every
transition.

On every trajectory V then decreases at least by a factor r per unit of budget,
so the relative error after a budget T is at most a constant times r^T and the cost per
decade is at most ln 10 / (-ln r). It is an upper bound, to be compared with the
lower bound from the cycles computed in analysis/.
"""
import argparse
import itertools
import math

import cvxpy as cp
import numpy as np

C = 0.25
LN10 = math.log(10)


def solve_problem(prob, solver="CLARABEL"):
    """True if the feasibility problem is solved successfully.

    The other solver is tried only if the first one fails. Every outcome
    other than "optimal" counts as infeasible: it is the cautious choice, which
    at most makes the final certificate less tight. The certificate is
    checked again with the primal PEPs anyway.
    """
    try:
        prob.solve(solver=solver)
    except cp.error.SolverError:
        other = "SCS" if solver == "CLARABEL" else "CLARABEL"
        try:
            if other == "SCS":
                prob.solve(solver="SCS", eps=1e-7, max_iters=20000)
            else:
                prob.solve(solver=other)
        except cp.error.SolverError:
            return False
    return prob.status == "optimal"


def transitions(rule, mu, L, t0=1.0):
    """States and transitions (state, next state, rejected steps, accepted step)."""
    jmax = max(0, math.ceil(math.log2(t0 * L / 1.5)))   # first level with guaranteed acceptance
    states = [0] if rule == "restart" else list(range(max(1, jmax)))
    out = []
    for s in states:
        for m in range(jmax - s + 1):
            level = s + m
            t_acc = t0 * 2.0 ** -level
            if t_acc > 1.5 / mu:
                continue                                    # acceptable only at the minimum
            rejected = tuple(t0 * 2.0 ** -(s + i) for i in range(m))
            new = 0 if rule == "restart" else max(0, level - 1)
            out.append((s, new, rejected, t_acc))
    return states, out


def geometry(rejected, t_acc):
    """Positions and gradients in the basis (x - x*, g(x), g(trials)); points x*, x, trials."""
    steps = list(rejected) + [t_acc]
    n = len(steps) + 2
    X, Gr = np.zeros((n, n)), np.zeros((n, n))
    X[1, 0] = Gr[1, 1] = 1.0
    for i, t in enumerate(steps):
        X[2 + i] = X[1] - t * Gr[1]
        Gr[2 + i, 2 + i] = 1.0
    return steps, X, Gr


def linear_constraints(rejected, t_acc, mu, L):
    """Constraints c_k(G, F) = <C_k, G> + b_k . F <= 0 of the one-step PEP."""
    steps, X, Gr = geometry(rejected, t_acc)
    n = len(X)
    sym = lambda a, b: 0.5 * (np.outer(a, b) + np.outer(b, a))
    coef = 1.0 / (2.0 * (1.0 - mu / L))
    Cs, bs = [], []
    for i, j in itertools.permutations(range(n), 2):       # interpolation F_{mu,L}
        dx, dg = X[i] - X[j], Gr[i] - Gr[j]
        Cs.append(sym(Gr[j], dx) + coef * (np.outer(dg, dg) / L + mu * np.outer(dx, dx)
                                           - 2 * mu / L * sym(dg, dx)))
        b = np.zeros(n)
        b[j] += 1.0
        b[i] -= 1.0
        bs.append(b)
    gg = np.outer(Gr[1], Gr[1])
    for i, t in enumerate(steps):                           # residual = f(y) - f(x) + c t ||g||^2
        sgn = 1.0 if i == len(steps) - 1 else -1.0       # acceptance <= 0, rejection >= 0
        b = np.zeros(n)
        b[2 + i] += 1.0
        b[1] -= 1.0
        Cs.append(sgn * C * t * gg)
        bs.append(sgn * b)
    return X, Gr, np.array(Cs), np.array(bs)


def gram_part(B, Xk, Gk):
    """Quadratic part of the potential at point k: [X G] B [X G]^T."""
    W = np.column_stack([Xk, Gk])
    return W @ B @ W.T


def positivity(a, B, mu, L, c=1e-3):
    """Dual constraints that guarantee V(z) >= c (f(z) - f*) on the whole class.

    They are the interpolation conditions between the points x* and z only (basis: z - x*,
    g(z)): weaker than the semidefiniteness of B, but sufficient.
    """
    X = np.array([[0.0, 0.0], [1.0, 0.0]])
    Gr = np.array([[0.0, 0.0], [0.0, 1.0]])
    sym = lambda u, v: 0.5 * (np.outer(u, v) + np.outer(v, u))
    coef = 1.0 / (2.0 * (1.0 - mu / L))
    Cs, bs = [], []
    for i, j in ((0, 1), (1, 0)):
        dx, dg = X[i] - X[j], Gr[i] - Gr[j]
        Cs.append(sym(Gr[j], dx) + coef * (np.outer(dg, dg) / L + mu * np.outer(dx, dx)
                                           - 2 * mu / L * sym(dg, dx)))
        b = np.zeros(2)
        b[j] += 1.0
        b[i] -= 1.0
        bs.append(b)
    Cs, bs = np.array(Cs), np.array(bs)
    lam = cp.Variable(2, nonneg=True)
    # objective to make <= 0: c (F_z - F_*) - V(z)
    Phi = -gram_part(B, X[1], Gr[1])
    phiF = (c - a) * np.array([-1.0, 1.0])
    M = cp.reshape(Cs.reshape(2, 4).T @ lam, (2, 2), order="C")
    E = M - Phi
    return [bs[:, 1:].T @ lam == phiF[1:], 0.5 * (E + E.T) >> 0]


def admissible(rule, mu, L, w, r, solver="CLARABEL", free=False):
    """Are there potentials with V_s'(x+) <= r^(trials + w) V_s(x) for every transition?

    With free=True the quadratic part of the potential need not be
    semidefinite: it suffices that V_s >= 1e-3 (f - f*) on the whole class.
    """
    states, trans = transitions(rule, mu, L)
    a = {s: cp.Variable() for s in states}
    if free:
        B = {s: cp.Variable((2, 2), symmetric=True) for s in states}
        constraints = [a[states[0]] == 1]
        for s in states:
            constraints += positivity(a[s], B[s], mu, L)
    else:
        B = {s: cp.Variable((2, 2), PSD=True) for s in states}
        constraints = [a[states[0]] == 1] + [a[s] >= 1e-3 for s in states]
    for s, s2, rej, t_acc in trans:
        rho = r ** (len(rej) + 1 + w)
        X, Gr, Cs, bs = linear_constraints(rej, t_acc, mu, L)
        n = len(X)
        e = np.eye(n)
        lam = cp.Variable(len(Cs), nonneg=True)
        Phi = gram_part(B[s2], X[n - 1], Gr[n - 1]) - rho * gram_part(B[s], X[1], Gr[1])
        phiF = a[s2] * (e[n - 1] - e[0]) - rho * a[s] * (e[1] - e[0])
        M = cp.reshape(Cs.reshape(len(Cs), n * n).T @ lam, (n, n), order="C")
        E = M - Phi
        # Row of f* omitted: it is redundant (zero sum) and would make the system singular.
        constraints += [bs[:, 1:].T @ lam == phiF[1:], 0.5 * (E + E.T) >> 0]
    prob = cp.Problem(cp.Minimize(0), constraints)
    if not solve_problem(prob, solver):
        return False, None
    return True, {s: (float(a[s].value), np.array(B[s].value)) for s in states}


def primal_check(rule, mu, L, w, r, pot):
    """For each transition: max V_s'(x+) with V_s(x) = 1, to be compared with r^(trials+w)."""
    states, trans = transitions(rule, mu, L)
    worst = 0.0
    for s, s2, rej, t_acc in trans:
        X, Gr, Cs, bs = linear_constraints(rej, t_acc, mu, L)
        n = len(X)
        G = cp.Variable((n, n), PSD=True)
        F = cp.Variable(n)
        con = [cp.trace(Ck @ G) + bk @ F <= 0 for Ck, bk in zip(Cs, bs)]
        V = lambda st, k: (pot[st][0] * (F[k] - F[0])
                           + cp.trace(gram_part(pot[st][1], X[k], Gr[k]) @ G))
        con.append(V(s, 1) == 1)
        prob = cp.Problem(cp.Maximize(V(s2, n - 1)), con)
        prob.solve(solver="CLARABEL")
        ratio = prob.value / r ** (len(rej) + 1 + w)
        worst = max(worst, ratio)
    return worst                       # <= 1 (up to the tolerance) if the certificate holds


def best_r(rule, mu, L, w, tol=1e-7, free=False):
    lo, hi = 0.0, 1.0
    ok, pot = admissible(rule, mu, L, w, hi, free=free)
    if not ok:
        raise RuntimeError("no certificate even with r = 1")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        ok, p = admissible(rule, mu, L, w, mid, free=free)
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
    ap.add_argument("--free", action="store_true",
                    help="quadratic part not necessarily semidefinite")
    a = ap.parse_args()
    print("L,rule,w,r,D_certificate,primal_check,potentials")
    for L in a.L:
        for rule in a.rules:
            for w in a.w:
                r, pot = best_r(rule, a.mu, L, w, free=a.free)
                verify = primal_check(rule, a.mu, L, w, r, pot)
                txt = " ".join(
                    f"s{s}:a={av:.4g},u={Bv[0, 0]:.3g},q={2 * Bv[0, 1]:.3g},p={Bv[1, 1]:.3g}"
                    for s, (av, Bv) in pot.items())
                print(f"{L:g},{rule},{w:g},{r:.7f},{LN10 / -math.log(r):.4f},{verify:.6f},{txt}",
                      flush=True)


if __name__ == "__main__":
    main()
