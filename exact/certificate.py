"""k-step Lyapunov certificates in exact arithmetic (rational mu and L, by default mu = 1).

The potential depends on the last k - 1 iterations W (a window):

    V_W = sum_i a_W,i (f(z_i) - f*) + <Q_W, Gram(x - x*, g(x), g(trials))>,

with z_i among the starting point and the trials of the window. On every function
of F_{mu,L} the following must hold:
- V_W >= c (f(last accepted point) - f*), with c = 1/1000 (positivity);
- V_(tau_2..tau_k) <= rho(tau_k) V_(tau_1..tau_(k-1)) for every sequence of k
  consecutive transitions (decrease), with rational rho.
Each condition is equivalent to the existence of multipliers lambda >= 0 for the
constraints of the PEP (interpolation and Armijo tests), with a linear equality
on the values of f and a positive semidefinite matrix S.

The numerical certificate is rounded to rational numbers, the multipliers
are recomputed so that the equalities hold exactly, and the
semidefiniteness is verified in exact arithmetic. If a block is tight
(kappa = 7), its known kernel is imposed exactly.

Modes:
- iteration: rho = r for every transition (rational r). For memory, together
  with the telescoping count of the trials, it gives D(w) <= (2 + w) ln10 / ln(1/r)
  for every w;
- cost: rho(tau) = q^(trials of tau + w) with integer w; it gives D(w) <= ln10 / ln(1/q);
- kappa7: the certificates of the exact theorem at kappa = 7 (Theorem 5 of the paper).

Examples:
  python exact/certificate.py --L 5 --rule memory --mode iteration --r 425391/1000000 --json ...
  python exact/certificate.py --L 10 --rule restart --mode cost --w 2 --q 92273/100000 --json ...
  python exact/certificate.py --mu 3/2 --L 21/2 --rule memory --mode iteration --r ... --json ...

With mu other than 1 the first trial stays t0 = 1: (mu, L, t0) is equivalent to (t0 mu, t0 L, 1).
"""
import argparse
import itertools
import json
import sys
from fractions import Fraction as Fr
from pathlib import Path

import cvxpy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "certificates"))
from lyapunov import transitions  # noqa: E402

MU, C = Fr(1), Fr(1, 4)
POSITIVITY = Fr(1, 1000)
DENOMINATOR = 10 ** 9


# ----------------------------------------------------------------- geometry

def steps_of(tr):
    _, _, rej, t_acc = tr
    return [Fr(t).limit_denominator(1 << 20) for t in rej] + [Fr(t_acc).limit_denominator(1 << 20)]


def name(tr):
    s, _, rej, _ = tr
    return " ".join([f"{s + i}R" for i in range(len(rej))] + [f"{s + len(rej)}A"])


def geometry(lists):
    """Points x*, x_0, trials of every iteration; basis x_0 - x*, g(x_0), g(trials).

    Returns X, Gr (rows = points in the basis), the Armijo tests and the indices
    of the starting points of every iteration."""
    n = 2 + sum(len(p) for p in lists)
    X = [[Fr(0)] * n for _ in range(n)]
    Gr = [[Fr(0)] * n for _ in range(n)]
    X[1][0] = Fr(1)
    Gr[1][1] = Fr(1)
    armijo, starts, current, k = [], [], 1, 2
    for steps in lists:
        starts.append(current)
        for i, t in enumerate(steps):
            X[k] = [X[current][j] - t * Gr[current][j] for j in range(n)]
            Gr[k][k] = Fr(1)
            armijo.append((current, k, t, i == len(steps) - 1))
            k += 1
        current = k - 1
    return X, Gr, armijo, starts


def constraints(X, Gr, armijo, L):
    """Constraints <C_k, G> + b_k . F <= 0 of the PEP: (C_k, b_k, label)."""
    n = len(X)
    coef = 1 / (2 * (1 - MU / L))
    out = []
    for i, j in itertools.permutations(range(n), 2):
        dx = [X[i][a] - X[j][a] for a in range(n)]
        dg = [Gr[i][a] - Gr[j][a] for a in range(n)]
        Cm = [[(Gr[j][a] * dx[b] + Gr[j][b] * dx[a]) / 2
               + coef * (dg[a] * dg[b] / L + MU * dx[a] * dx[b]
                         - MU / L * (dg[a] * dx[b] + dg[b] * dx[a]))
               for b in range(n)] for a in range(n)]
        bv = [Fr(0)] * n
        bv[j] += 1
        bv[i] -= 1
        out.append((Cm, bv, ("int", i, j)))
    for ic, ip, t, acc in armijo:
        s = 1 if acc else -1
        Cm = [[s * C * t * Gr[ic][a] * Gr[ic][b] for b in range(n)] for a in range(n)]
        bv = [Fr(0)] * n
        bv[ip] += s
        bv[ic] -= s
        out.append((Cm, bv, ("acc" if acc else "rej", ic, ip)))
    return out


def sequences(trans, seq_length):
    """Sequences of compatible consecutive transitions."""
    out = [(t,) for t in range(len(trans))]
    for _ in range(seq_length - 1):
        out = [s + (t,) for s in out for t in range(len(trans)) if trans[t][0] == trans[s[-1]][1]]
    return out


# ---------------------------------------------------------- exact algebra

def mat(n, m=None):
    return [[Fr(0)] * (m if m is not None else n) for _ in range(n)]


def congruence(P, Qm):
    """P Q P^T with P given as a list of columns (vectors of length n)."""
    n, d = len(P[0]), len(P)
    out = mat(n)
    for a in range(n):
        for b in range(n):
            s = Fr(0)
            for i in range(d):
                if P[i][a] == 0:
                    continue
                for j in range(d):
                    if P[j][b] != 0 and Qm[i][j] != 0:
                        s += P[i][a] * Qm[i][j] * P[j][b]
            out[a][b] = s
    return out


def rank_value(rows):
    A = [r[:] for r in rows]
    rk, col, n = 0, 0, len(A[0]) if A else 0
    while rk < len(A) and col < n:
        piv = next((i for i in range(rk, len(A)) if A[i][col] != 0), None)
        if piv is None:
            col += 1
            continue
        A[rk], A[piv] = A[piv], A[rk]
        for i in range(len(A)):
            if i != rk and A[i][col] != 0:
                f = A[i][col] / A[rk][col]
                A[i] = [x - f * y for x, y in zip(A[i], A[rk])]
        rk += 1
        col += 1
    return rk


def gauss(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for k in range(n):
        piv = next(i for i in range(k, n) if M[i][k] != 0)
        M[k], M[piv] = M[piv], M[k]
        for i in range(n):
            if i != k and M[i][k] != 0:
                f = M[i][k] / M[k][k]
                M[i] = [x - f * y for x, y in zip(M[i], M[k])]
    return [M[i][n] / M[i][i] for i in range(n)]


def solve_min_norm(E, h):
    """Exact minimum-norm solution of E x = h (dependent rows allowed)."""
    rows, rhs = [], []
    for r, v in zip(E, h):
        if any(r) and rank_value(rows + [r]) > len(rows):
            rows.append(r)
            rhs.append(v)
    if not rows:
        x = [Fr(0)] * len(E[0])
    else:
        m = len(rows)
        G = [[sum(a * b for a, b in zip(rows[i], rows[j])) for j in range(m)] for i in range(m)]
        y = gauss(G, rhs)
        x = [sum(rows[i][k] * y[i] for i in range(m)) for k in range(len(E[0]))]
    if any(sum(a * b for a, b in zip(r, x)) != v for r, v in zip(E, h)):
        raise ValueError("inconsistent system")
    return x


def semidefinite(S, kernel=()):
    """Rational symmetric S: True if S >= 0, with S zero on the given kernel
    and positive definite on a complement (exact Gaussian elimination)."""
    n = len(S)
    for u in kernel:
        if any(sum(S[a][b] * u[b] for b in range(n)) != 0 for a in range(n)):
            return False
    if kernel:
        base = [list(u) for u in kernel]
        comp = []
        for i in range(n):
            e = [Fr(1) if j == i else Fr(0) for j in range(n)]
            if rank_value(base + comp + [e]) > len(base) + len(comp):
                comp.append(e)
        S = [[sum(comp[i][a] * S[a][b] * comp[j][b] for a in range(n) for b in range(n))
              for j in range(len(comp))] for i in range(len(comp))]
        n = len(S)
    A = [row[:] for row in S]
    for k in range(n):
        if A[k][k] <= 0:
            return False
        for i in range(k + 1, n):
            f = A[i][k] / A[k][k]
            if f:
                for j in range(k, n):
                    A[i][j] -= f * A[k][j]
    return True


def rational(x):
    return Fr(round(float(x) * DENOMINATOR), DENOMINATOR)


# ------------------------------------------------------------- the problem

class Block:
    """Constraints of the PEP of a window and terms of the potential."""

    def __init__(self, kind, window, lv, n, terms, kernel=(), points_only=None):
        self.kind, self.window, self.lv, self.n = kind, window, lv, n
        self.terms = terms      # [("pos", W)] or [(coef, P, idx, W), ...]
        self.kernel = kernel
        self.allowed_values = [k for k, (_, _, e) in enumerate(lv)
                               if points_only is None or (e[0] == "int" and e[1] in points_only
                                                          and e[2] in points_only)]


def build(rule, L, rates, k, tight=None):
    """Windows (indices of the potentials) and blocks of the k-step certificate."""
    _, trans = transitions(rule, float(MU), float(L))
    P = [steps_of(tr) for tr in trans]
    windows = sequences(trans, k - 1)
    blocks = []
    for W in windows:
        X, Gr, arm, _ = geometry([P[t] for t in W])
        blocks.append(Block("pos", W, constraints(X, Gr, arm, L), len(X), [("pos", W)]))
    for S in sequences(trans, k):
        X, Gr, arm, starts = geometry([P[t] for t in S])
        lv = constraints(X, Gr, arm, L)
        n = len(X)
        n1 = 2 + sum(len(P[t]) for t in S[:-1])          # the first window: first n1 points
        P1 = [[Fr(1) if a == i else Fr(0) for a in range(n)] for i in range(n1)]
        idx1 = list(range(n1))
        s = starts[1]
        P2 = [X[s], Gr[s]] + [Gr[j] for j in range(s + 1, n)]
        idx2 = [0, s] + list(range(s + 1, n))
        # factor of the transition S[-1]; for searches such as T it can also depend on S[-2]
        rho = rates[(S[-2], S[-1])] if (S[-2], S[-1]) in rates else rates[S[-1]]
        terms = [(Fr(1), P2, idx2, S[1:]), (-rho, P1, idx1, S[:-1])]
        if tight and S == tight[0]:
            blocks.append(Block("decr", S, lv, n, terms, kernel=tight[2],
                                points_only=tight[1]))
        else:
            blocks.append(Block("decr", S, lv, n, terms))
    return trans, P, windows, blocks


def fvec_exact(av):
    return [-sum(av)] + list(av)


def phi_exact(b, a, Q, n_pot):
    """Phi (part on G) and phiF (part on F) of the block, with exact potentials."""
    n = b.n
    Phi, phiF = mat(n), [Fr(0)] * n
    for term in b.terms:
        if term[0] == "pos":
            W = term[1]
            for i in range(n):
                for j in range(n):
                    Phi[i][j] -= Q[W][i][j]
            fv = fvec_exact(a[W])
            for i in range(n):
                phiF[i] -= fv[i]
            phiF[n - 1] += POSITIVITY
            phiF[0] -= POSITIVITY
        else:
            coef, Pm, idx, W = term
            M = congruence(Pm, Q[W])
            fv = fvec_exact(a[W])
            for i in range(n):
                for j in range(n):
                    Phi[i][j] += coef * M[i][j]
            for i, j in enumerate(idx):
                phiF[j] += coef * fv[i]
    return Phi, phiF


def numerical(rule, L, rates, k, tight, zero_list):
    """SDP of the certificate with the structural constraints, maximizing the smallest margin."""
    trans, P, windows, blocks = build(rule, L, rates, k, tight)
    dim = {W: 2 + sum(len(P[t]) for t in W) for W in windows}
    a = {W: cp.Variable(dim[W] - 1) for W in windows}
    Q = {W: cp.Variable((dim[W], dim[W]), symmetric=True) for W in windows}
    marg = cp.Variable()
    con = []
    for W, (ia, iq) in zero_list.items():
        con += [a[W][i] == 0 for i in ia]
        con += [Q[W][i, :] == 0 for i in iq]
    lams = []
    for b in blocks:
        n, K = b.n, len(b.allowed_values)
        Cs = np.array([[[float(v) for v in row] for row in b.lv[kk][0]] for kk in b.allowed_values])
        bs = np.array([[float(v) for v in b.lv[kk][1]] for kk in b.allowed_values])
        lam = cp.Variable(K, nonneg=True)
        lams.append(lam)
        Phi, phiF = 0, 0
        for term in b.terms:
            if term[0] == "pos":
                W = term[1]
                e = np.eye(n)
                Phi = Phi - Q[W]
                phiF = phiF + float(POSITIVITY) * (e[n - 1] - e[0]) - cp.hstack([-cp.sum(a[W]), a[W]])
            else:
                coef, Pm, idx, W = term
                Pn = np.array([[float(v) for v in col] for col in Pm]).T
                Sc = np.zeros((n, len(idx)))
                for i, j in enumerate(idx):
                    Sc[j, i] = 1
                Phi = Phi + float(coef) * (Pn @ Q[W] @ Pn.T)
                phiF = phiF + float(coef) * (Sc @ cp.hstack([-cp.sum(a[W]), a[W]]))
        S = cp.reshape(Cs.reshape(K, n * n).T @ lam, (n, n), order="C") - Phi
        S = 0.5 * (S + S.T)
        con.append(bs[:, 1:].T @ lam == phiF[1:])
        if b.kernel:
            U = np.array([[float(v) for v in u] for u in b.kernel]).T
            con.append(S @ U == 0)
            Qo, _ = np.linalg.qr(np.hstack([U, np.eye(n)]))
            B = Qo[:, U.shape[1]:n]
            con.append(B.T @ S @ B >> marg * np.eye(n - U.shape[1]))
        else:
            con.append(S >> marg * np.eye(n))
    prob = cp.Problem(cp.Maximize(marg), con + [marg <= 1])
    prob.solve(solver="CLARABEL")
    # "optimal_inaccurate" is enough: the certificate is verified in exact arithmetic anyway
    if prob.status not in ("optimal", "optimal_inaccurate") or marg.value is None or marg.value <= 0:
        raise RuntimeError(f"numerical SDP: {prob.status}, margin {marg.value}")
    return (trans, P, windows, blocks, {W: a[W].value for W in windows},
            {W: Q[W].value for W in windows}, [l.value for l in lams], float(marg.value))


def exact(rule, L, rates, k, tight=None, zero_list=None):
    zero_list = zero_list or {}
    trans, P, windows, blocks, a_num, Q_num, lam_num, marg = numerical(rule, L, rates, k,
                                                                       tight, zero_list)
    print(f"# numerical SDP solved, margin {marg:.3g}", file=sys.stderr)
    a = {W: [rational(v) for v in a_num[W]] for W in windows}
    Q = {}
    for W in windows:
        Qi = Q_num[W]
        m = len(Qi)
        Q[W] = [[rational(0.5 * (Qi[i][j] + Qi[j][i])) for j in range(m)] for i in range(m)]
    for W, (ia, iq) in zero_list.items():
        for i in ia:
            a[W][i] = Fr(0)
        for i in iq:
            for j in range(len(Q[W])):
                Q[W][i][j] = Q[W][j][i] = Fr(0)
    lam_exact = []
    for b, ln in zip(blocks, lam_num):
        Phi, phiF = phi_exact(b, a, Q, None)
        n = b.n
        l0 = [max(Fr(0), rational(v)) for v in ln]
        E, h = [], []
        for i in range(1, n):
            E.append([b.lv[kk][1][i] for kk in b.allowed_values])
            h.append(phiF[i])
        for u in b.kernel:
            for r in range(n):
                E.append([sum(b.lv[kk][0][r][c] * u[c] for c in range(n)) for kk in b.allowed_values])
                h.append(sum(Phi[r][c] * u[c] for c in range(n)))
        res = [hv - sum(e * l for e, l in zip(row, l0)) for row, hv in zip(E, h)]
        # the multipliers above a threshold are corrected; if the restricted system has
        # no solution (a point touched only by small multipliers), the threshold is lowered
        for threshold in (Fr(1, 10 ** 4), Fr(1, 10 ** 6), Fr(1, 10 ** 8)):
            free_vars = [i for i, v in enumerate(l0) if v > threshold]
            try:
                delta = solve_min_norm([[row[i] for i in free_vars] for row in E], res)
            except ValueError:
                continue
            lam = l0[:]
            for i, d in zip(free_vars, delta):
                lam[i] += d
            if all(v >= 0 for v in lam):
                break
        else:
            raise RuntimeError(f"correction impossible in block {b.window}")
        lam_exact.append(lam)
    return trans, P, windows, blocks, a, Q, lam_exact


def verify(blocks, a, Q, lam_exact):
    """Check in exact arithmetic. Returns the failed blocks."""
    failed = []
    for b, lam in zip(blocks, lam_exact):
        Phi, phiF = phi_exact(b, a, Q, None)
        n = b.n
        if any(v < 0 for v in lam):
            failed.append((b.window, "lambda < 0"))
            continue
        F = [sum(lam[i] * b.lv[kk][1][r] for i, kk in enumerate(b.allowed_values)) for r in range(n)]
        if F != phiF:
            failed.append((b.window, "equality on F"))
            continue
        S = [[sum(lam[i] * b.lv[kk][0][r][c] for i, kk in enumerate(b.allowed_values)) - Phi[r][c]
              for c in range(n)] for r in range(n)]
        S = [[(S[r][c] + S[c][r]) / 2 for c in range(n)] for r in range(n)]
        if not semidefinite(S, b.kernel):
            failed.append((b.window, "not semidefinite"))
    return failed


def save(route, half, trans, P, windows, blocks, a, Q, lam_exact, rates):
    names = [name(tr) for tr in trans]
    W2names = lambda W: [names[t] for t in W]
    data = dict(half)
    data.update({
        "mu": str(MU), "c": str(C), "positivity": str(POSITIVITY),
        "transitions": names,
        "rates": {names[t]: str(v) for t, v in rates.items()},
        "potentials": [{"window": W2names(W), "a": [str(v) for v in a[W]],
                        "Q": [[str(v) for v in row] for row in Q[W]]} for W in windows],
        "blocks": [{"kind": b.kind, "window": W2names(b.window),
                    "kernel": [[str(v) for v in u] for u in b.kernel],
                    "multipliers": {"|".join(map(str, b.lv[kk][2])): str(v)
                                    for kk, v in zip(b.allowed_values, lam) if v != 0}}
                   for b, lam in zip(blocks, lam_exact)],
    })
    Path(route).write_text(json.dumps(data, indent=1))


# ------------------------------------------------------------ specifications

def kappa7(rule):
    """Rates, tight block and structural zeros of the exact theorem at kappa = 7."""
    _, trans = transitions(rule, float(MU), 7.0)
    names = [name(tr) for tr in trans]
    rates = {t: Fr(9, 16) for t in range(len(trans))}
    if rule == "memory":
        t = names.index("1R 2A")
        points = {0, 1, 3, 5}
        kernel = [[Fr(1) if j == i else Fr(0) for j in range(6)] for i in (2, 4)]
        kernel += [[Fr(1), Fr(1), Fr(0), Fr(3, 4), Fr(0), Fr(9, 16)],
                   [Fr(1), Fr(7), Fr(0), Fr(-21, 4), Fr(0), Fr(63, 16)]]
        zero_list = {(t,): ([1], [2])}
    else:
        rates[names.index("0R 1R 2R 3A")] = Fr(13, 28)    # (13/28)^3 < (9/16)^4
        t = names.index("0R 1R 2A")
        points = {0, 1, 4, 7}
        kernel = [[Fr(1) if j == i else Fr(0) for j in range(8)] for i in (2, 3, 5, 6)]
        kernel += [[Fr(1), Fr(1), Fr(0), Fr(0), Fr(3, 4), Fr(0), Fr(0), Fr(9, 16)],
                   [Fr(1), Fr(7), Fr(0), Fr(0), Fr(-21, 4), Fr(0), Fr(0), Fr(63, 16)]]
        zero_list = {(t,): ([1, 2], [2, 3])}
    return rates, ((t, t), points, kernel), zero_list


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mu", type=Fr, default=Fr(1), help="strong convexity constant (t0 = 1)")
    ap.add_argument("--L", type=Fr, required=True)
    ap.add_argument("--rule", choices=["memory", "restart"], required=True)
    ap.add_argument("--mode", choices=["iteration", "cost", "kappa7"], required=True)
    ap.add_argument("--k", type=int, default=2, help="length of the window")
    ap.add_argument("--r", type=Fr, help="factor per iteration (mode iteration)")
    ap.add_argument("--q", type=Fr, help="factor per unit of cost (mode cost)")
    ap.add_argument("--w", type=int, help="price of the gradient, integer (mode cost)")
    ap.add_argument("--json", type=Path, required=True)
    a = ap.parse_args()
    global MU
    MU = a.mu
    assert 0 < MU < a.L, "need 0 < mu < L"
    _, trans = transitions(a.rule, float(MU), float(a.L))
    tight, zero_list = None, {}
    half = {"rule": a.rule, "L": str(a.L), "k": a.k, "mode": a.mode}
    if a.mode == "kappa7":
        assert MU == 1 and a.L == 7 and a.k == 2
        rates, tight, zero_list = kappa7(a.rule)
    elif a.mode == "iteration":
        rates = {t: a.r for t in range(len(trans))}
        half["r"] = str(a.r)
    else:
        rates = {t: a.q ** (len(trans[t][2]) + 1 + a.w) for t in range(len(trans))}
        half.update({"q": str(a.q), "w": a.w})
    trans, P, windows, blocks, av, Qv, lam = exact(a.rule, a.L, rates, a.k, tight, zero_list)
    failed = verify(blocks, av, Qv, lam)
    if failed:
        print("VERIFICATION FAILED:", failed[:5])
        sys.exit(1)
    save(a.json, half, trans, P, windows, blocks, av, Qv, lam, rates)
    print(f"{a.rule}, mu = {MU}, L = {a.L}, k = {a.k}, mode {a.mode}: exact certificate verified "
          f"on {len(blocks)} blocks, saved to {a.json}")


if __name__ == "__main__":
    main()
