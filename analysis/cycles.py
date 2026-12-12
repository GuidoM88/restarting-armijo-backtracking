"""Asymptotic efficiency per unit of cost of the two Armijo rules.

Each iteration is described by the number m of rejections before the acceptance. The
rule decides the first step tried ('restart': always t0; 'memory':
min(t0, 2 * last accepted step)), so a sequence of values m
determines the whole history of the tests. A cycle is a repeated sequence of m,
possibly preceded by a prefix that brings the rule into the right state.

For k repetitions of the cycle the PEP computes the worst relative error
v_k = (f(x_out) - f*) / (f(x0) - f*) on the whole class of L-smooth and
mu-strongly convex functions, checking that all the rejections can be strict.
The marginal factor rho = v_k / v_(k-1) estimates the contraction per period, which
does not depend on the cost w of the gradient. The cost per period is
sum(m + 1) + w * (iterations per period), and the efficiency of the cycle is
-ln(rho) / cost: the decrease of ln(error) per unit of budget that
the adversary imposes by repeating that cycle. The worst efficiency of a rule is
the minimum over the feasible cycles: each cycle gives an upper bound.

Conventions: c = 1/4, halving, equality counts as acceptance.
"""
import argparse
import csv
import itertools
import math
import sys
from pathlib import Path

import cvxpy as cp
import numpy as np

C = 0.25
THRESHOLD = 1e-6     # smallest margin for the rejections to be considered strict
NET_MARGIN = 1e-4  # sufficient margin even if the solution is inaccurate
VMIN = 1e-5       # below this error the precision of the solver is not enough
WARNINGS = []       # solutions obtained only as inaccurate
OPTIONS = {
    "CLARABEL": {"tol_gap_abs": 1e-9, "tol_gap_rel": 1e-9, "tol_feas": 1e-9},
    "SCS": {"eps": 1e-7, "max_iters": 20000},   # fallback only: if it is not enough, the value is discarded
}


def history(rule, sequence_m, t0=1.0):
    """History (step, accepted) produced by the rule with the given rejections."""
    out, previous = [], None
    for m in sequence_m:
        if rule == "restart" or previous is None:
            t = t0
        else:
            t = min(t0, 2 * previous)
        for _ in range(m):
            out.append((t, False))
            t /= 2
        out.append((t, True))
        previous = t
    return tuple(out)


def name(st):
    """Notation: j = exponent of the step 2^(-j), A/R = outcome."""
    return " ".join(f"{round(-math.log2(t))}{'A' if a else 'R'}" for t, a in st)


def _external(a, b):
    return np.einsum("pi,pj->pij", a, b)


def pep(st, mu, L, measure, solver="CLARABEL", solution=False):
    """Value of the closed PEP of the history: largest error or largest margin.

    Returns None if the program is infeasible. A failure of the
    solver is never read as infeasibility. With solution=True
    it also returns the optimal solution: (value, G, F, X, Gr), where X and Gr
    give points and gradients in the basis of G.
    """
    n = len(st)
    P = d = n + 2                        # points: x*, x0, trials; basis: x0, g(x0), g(trials)
    X, Gr = np.zeros((P, d)), np.zeros((P, d))
    X[1, 0] = Gr[1, 1] = 1.0
    current, accepted, rejected = 1, [], []
    for k, (t, a) in enumerate(st):
        i = k + 2
        X[i] = X[current] - t * Gr[current]
        Gr[i, i] = 1.0
        (accepted if a else rejected).append((i, current, t))
        if a:
            current = i

    # Taylor-Hendrickx-Glineur interpolation on all the ordered pairs.
    I, J = np.array(list(itertools.permutations(range(P), 2))).T
    dx, dg, gj = X[I] - X[J], Gr[I] - Gr[J], Gr[J]
    coef = 1.0 / (2.0 * (1.0 - mu / L))
    sym = lambda a, b: 0.5 * (_external(a, b) + _external(b, a))
    M = -sym(gj, dx) - coef * (_external(dg, dg) / L + mu * _external(dx, dx)
                               - 2 * mu / L * sym(dg, dx))
    AG = M.reshape(len(I), d * d)        # symmetric matrices: the order of vec is irrelevant
    AF = np.zeros((len(I), P))
    AF[np.arange(len(I)), I] += 1.0
    AF[np.arange(len(I)), J] -= 1.0

    G = cp.Variable((d, d), PSD=True)
    F = cp.Variable(P)
    g = cp.vec(G, order="F")
    constraints = [AG @ g + AF @ F >= 0, F[0] == 0, F[1] == 1]

    def residuals(rows):                  # f(trial) - f(current) + c t ||g(current)||^2
        A, B = np.zeros((len(rows), d * d)), np.zeros((len(rows), P))
        for r, (i, c, t) in enumerate(rows):
            A[r] = (C * t * np.outer(Gr[c], Gr[c])).reshape(-1)
            B[r, i] += 1.0
            B[r, c] -= 1.0
        return A @ g + B @ F

    if accepted:
        constraints.append(residuals(accepted) <= 0)
    if measure == "error":
        if rejected:
            constraints.append(residuals(rejected) >= 0)
        objective = F[current]
    else:
        s = cp.Variable()
        constraints += [residuals(rejected) >= s, s <= 1]
        objective = s

    prob = cp.Problem(cp.Maximize(objective), constraints)
    states, inaccurate = [], None
    for s_ in (solver, "SCS" if solver == "CLARABEL" else "CLARABEL"):
        try:
            prob.solve(solver=s_, **OPTIONS[s_])
        except cp.error.SolverError:
            states.append(f"{s_}: error")
            continue
        states.append(f"{s_}: {prob.status}")
        if prob.status == "infeasible":
            return None
        if prob.status == "optimal":
            if solution:
                return float(prob.value), G.value, F.value, X, Gr
            return float(prob.value)
        if prob.status == "optimal_inaccurate" and inaccurate is None:
            inaccurate = float(prob.value)
    if inaccurate is not None:            # used only if no solver is accurate
        WARNINGS.append(f"{name(st)} ({measure}): {states}")
        print(f"# inaccurate solution: {name(st)} ({measure}): {states}", file=sys.stderr)
        return inaccurate
    raise RuntimeError(f"no reliable solver for {name(st)} ({measure}): {states}")


def feasible(st, mu, L):
    """True or False; None if the solver does not allow a decision.

    The margin program becomes hard for long histories and the
    solvers often declare it inaccurate. The sign is enough to decide:
    an inaccurate solution counts if the margin exceeds NET_MARGIN.
    """
    if all(a for _, a in st):
        return True
    before = len(WARNINGS)
    m = pep(st, mu, L, "margin")
    if m is None:
        return False
    if len(WARNINGS) > before:
        WARNINGS.pop()                     # inaccuracy irrelevant if the sign is clear
        return True if m > NET_MARGIN else None
    return m > THRESHOLD


def default_cycles(mu, L, t0=1.0):
    """Candidate cycles of period 1 and 2, plus the returns of memory.

    Largest acceptable level: the first j with t0 * 2^(-j) <= 1.5/L
    (guaranteed acceptance); above 1.5/mu acceptance is impossible.
    """
    jmax = max(0, math.ceil(math.log2(t0 * L / 1.5)))
    out = []
    # Restart: a single state; every m from 0 to jmax is a cycle of period 1 and
    # every pair of distinct values a cycle of period 2.
    for m in range(jmax + 1):
        out.append(("restart", (), (m,)))
    for a, b in itertools.combinations(range(jmax + 1), 2):
        out.append(("restart", (), (a, b)))
    # Memory: the state is the level f of the first step tried. Cycles of period 1:
    # f = 0 with m = 0 or 1 (identical to restarting) and f >= 1 with m = 1, that is
    # "fR (f+1)A", reached with the prefix m = f + 1 from f = 0.
    for m in (0, 1):
        out.append(("memory", (), (m,)))
    out.append(("memory", (), (0, 1)))
    for f in range(1, jmax):
        out.append(("memory", (f + 1,), (1,)))
    # Returns: from f = 0 the rule accepts at level j, then it accepts immediately at every
    # level until it returns to f = 0 (for j = 2: "0R 1R 2A" then "1A").
    for j in range(2, jmax + 1):
        out.append(("memory", (), (j,) + (0,) * (j - 1)))
    return out


def read_cycle(txt):
    """'rule:prefix/cycle', for example 'restart:/1,2' or 'memory:2/1'."""
    rule, remainder = txt.split(":")
    prefix, cycle = remainder.split("/")
    a_tuple = lambda s: tuple(int(v) for v in s.split(",") if v != "")
    return rule, a_tuple(prefix), a_tuple(cycle)


def analyze(rule, prefix, cycle, mu, L, K, t0=1.0):
    """Values v_k for k = 0..K repetitions of the cycle (after the prefix).

    The computation stops earlier if the error falls below VMIN or if a solver gives only
    an inaccurate solution: those values would distort the ratios, so they are
    not used.
    """
    vals, ok = [], True
    for k in range(K + 1):
        st = history(rule, tuple(prefix) + tuple(cycle) * k, t0)
        if k > 0:
            r = feasible(st, mu, L)
            if r is None:                # undecidable: stop without excluding
                break
            if not r:
                ok = False
                break
        before = len(WARNINGS)
        v = pep(st, mu, L, "error") if st else 1.0
        if v < VMIN or len(WARNINGS) > before:
            break
        vals.append(v)
    return vals, ok


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mu", type=float, default=1.0)
    p.add_argument("--L", type=float, default=5.0)
    p.add_argument("--iterations", type=int, default=8,
                   help="total iterations (about) per cycle; the number of periods adapts")
    p.add_argument("--cycles", nargs="+", default=None,
                   help="explicit cycles 'rule:prefix/cycle' (default: default_cycles)")
    p.add_argument("--csv", type=Path, default=None)
    a = p.parse_args()

    listing = ([read_cycle(s) for s in a.cycles] if a.cycles
               else default_cycles(a.mu, a.L))
    rows = []
    for rule, prefix, cycle in listing:
        K = max(2, a.iterations // len(cycle))
        warnings_before = len(WARNINGS)
        vals, ok = analyze(rule, prefix, cycle, a.mu, a.L, K)
        # Label of the period: the trials of the second repetition, that is in the steady state.
        one_period = history(rule, tuple(prefix) + tuple(cycle) * 2)
        first = len(history(rule, tuple(prefix) + tuple(cycle)))
        tag = name(one_period[first:])
        ratios = [vals[k] / vals[k - 1] for k in range(1, len(vals)) if vals[k - 1] > 0]
        row = {
            "rule": rule, "mu": a.mu, "L": a.L,
            "prefix": " ".join(map(str, prefix)), "cycle": " ".join(map(str, cycle)),
            "period": tag, "period_iterations": len(cycle),
            "period_trials": sum(m + 1 for m in cycle),
            "feasible": ok, "repetitions": len(vals) - 1,
            "rho": ratios[-1] if ratios else float("nan"),
            "rho_previous": ratios[-2] if len(ratios) > 1 else float("nan"),
            "values": " ".join(f"{v:.9g}" for v in vals),
            "inaccurate_solutions": len(WARNINGS) - warnings_before,
        }
        rows.append(row)
        print(f"{rule:10s} [{tag}] feasible={ok} rho={row['rho']:.6f} "
              f"(prev. {row['rho_previous']:.6f}) v={row['values']}", flush=True)
    if a.csv:
        a.csv.parent.mkdir(parents=True, exist_ok=True)
        with a.csv.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=rows[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    sys.exit(main())
