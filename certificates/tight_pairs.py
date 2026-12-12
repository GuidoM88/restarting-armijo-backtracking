"""Which transitions make the two-step certificate tight?

Given the best certificate, for each pair of consecutive transitions
(tau1, tau2) the primal PEP computes the ratio

    max V_tau2 / (r^(trials of tau2 + w) V_tau1),

which is at most 1. Pairs with ratio close to 1 are those where the worst
case works at the limit: the cycles made only of tight pairs are the
candidates for the worst cycle. The script lists the tight pairs and the simple
cycles of the graph they form, written in the notation of analysis/cycles.py.
"""
import argparse

import cvxpy as cp
import numpy as np

import lyapunov_two_steps as dp
from lyapunov import transitions


def name(rej, t_acc):
    levels = [round(-np.log2(t)) for t in rej] + [round(-np.log2(t_acc))]
    return " ".join(f"{j}R" for j in levels[:-1]) + (" " if rej else "") + f"{levels[-1]}A"


def ratios(rule, mu, L, w, r, pot):
    states, trans = transitions(rule, mu, L)
    steps = [list(rej) + [t_acc] for _, _, rej, t_acc in trans]
    a, Q = pot
    out = {}
    for t1, (_, s1n, _, _) in enumerate(trans):
        for t2, (s2, _, rej2, _) in enumerate(trans):
            if s2 != s1n:
                continue
            X, Gr, armijo, (idx1, P1), (idx2, P2) = dp.pair(steps[t1], steps[t2])
            Cs, bs = dp.pep_constraints(X, Gr, armijo, mu, L)
            n = len(X)
            G, F = cp.Variable((n, n), PSD=True), cp.Variable(n)
            V = lambda ai, Qi, idx, P: (np.concatenate([[-ai.sum()], ai]) @ F[idx]
                                        + cp.trace((P @ Qi @ P.T) @ G))
            con = [cp.trace(Ck @ G) + bk @ F <= 0 for Ck, bk in zip(Cs, bs)]
            con.append(V(a[t1], Q[t1], idx1, P1) == 1)
            prob = cp.Problem(cp.Maximize(V(a[t2], Q[t2], idx2, P2)), con)
            prob.solve(solver="CLARABEL")
            out[(t1, t2)] = prob.value / r ** dp.exponent(rej2, w)
    return trans, out


def simple_cycles(arcs, nodes):
    """Simple cycles of a small directed graph (exhaustive search)."""
    found = []
    def visit(start, node, walk):
        for (u, v) in arcs:
            if u != node:
                continue
            if v == start:
                found.append(list(walk))
            elif v > start and v not in walk:
                visit(start, v, walk + [v])
    for s in nodes:
        visit(s, s, [s])
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mu", type=float, default=1.0)
    ap.add_argument("--L", type=float, default=10.0)
    ap.add_argument("--w", type=float, default=2.0)
    ap.add_argument("--rule", default="memory")
    ap.add_argument("--threshold", type=float, default=0.999)
    a = ap.parse_args()
    r, pot = dp.best_r(a.rule, a.mu, a.L, a.w)
    trans, rat = ratios(a.rule, a.mu, a.L, a.w, r, pot)
    print(f"r = {r:.7f}, certified cost per decade {dp.LN10 / -np.log(r):.4f}")
    tight_ones = [(t1, t2) for (t1, t2), v in rat.items() if v >= a.threshold]
    for t1, t2 in sorted(tight_ones, key=lambda k: -rat[k]):
        print(f"  tight {rat[(t1, t2)]:.5f}: [{name(*trans[t1][2:])}] -> [{name(*trans[t2][2:])}]")
    for cycle in simple_cycles(tight_ones, sorted({t for e in tight_ones for t in e})):
        tag = " | ".join(name(*trans[t][2:]) for t in cycle)
        m = [len(trans[t][2]) for t in cycle]
        print(f"  cycle [{tag}]  rejections {m}")


if __name__ == "__main__":
    main()
