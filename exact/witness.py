"""Self-similar worst trajectories, explicit and exact (given mu and L, by default mu = 1).

A cycle of p iterations (for example "0R 1A", or "0R 1A | 0R 1R 2A") repeats
forever at a reduced scale: after a period every point, gradient and
value is transformed by

    x -> A x,  g -> A g,  f - f* -> s^2 (f - f*),   A = s Q,  Q orthogonal.

Q decomposes into planes on which it rotates by an angle alpha; on each plane the
vectors are complex numbers and <A^m u, v> = s^m Re(e^(i m alpha) u conj(v)).

Unknowns (for each angle): the Hermitian matrix H = Gram(z_1, ..., z_n) >= 0
of the free vectors: the points x_0, ..., x_(p-1) of the iteration and the gradients at the
rejected trials. Everything else follows: the gradient at x_j is
(x_j - x_(j+1)) / t_j, with x_p = A x_0, and the rejected trial with step t is
x_j - t g_j. The values of f at the points and at the trials are unknowns too.

Conditions: interpolation of Taylor, Hendrickx and Glineur between every point of
period 0 and every point of period m >= 0 (by self-similarity these suffice) and
with x* = 0; Armijo tests of period 0. For fixed s and angles they are linear
in H and in the values of f: an SDP.

Exactness: with rational s, cos alpha, sin alpha all the conditions are
rational. They are verified in fractions for m <= M. For m > M the condition is
c0 + s^(2m) c2 + s^m Re(sum_alpha e^(+-i m alpha) z_alpha), with c0 the condition
with x* and rational coefficients computed exactly: it suffices that
c0 > s^(2(M+1)) |c2| + s^(M+1) sum |z_alpha|.
"""
import argparse
import itertools
import json
import math
import sys
from fractions import Fraction as Fr
from pathlib import Path

import cvxpy as cp
import numpy as np
import scipy.sparse as sp

C = Fr(1, 4)


# ------------------------------------------------------ exact complex numbers

class Cq:
    """Complex number with rational parts."""
    __slots__ = ("re", "im")

    def __init__(self, re, im=0):
        self.re, self.im = Fr(re), Fr(im)

    def __add__(self, o):
        o = o if isinstance(o, Cq) else Cq(o)
        return Cq(self.re + o.re, self.im + o.im)
    __radd__ = __add__

    def __sub__(self, o):
        o = o if isinstance(o, Cq) else Cq(o)
        return Cq(self.re - o.re, self.im - o.im)

    def __rsub__(self, o):
        return Cq(o) - self

    def __mul__(self, o):
        o = o if isinstance(o, Cq) else Cq(o)
        return Cq(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    __rmul__ = __mul__

    def __truediv__(self, o):
        o = Fr(o)
        return Cq(self.re / o, self.im / o)

    def __neg__(self):
        return Cq(-self.re, -self.im)

    def conj(self):
        return Cq(self.re, -self.im)

    def abs1(self):
        """Rational upper bound on the modulus: |re| + |im|."""
        return abs(self.re) + abs(self.im)


# -------------------------------------------------------------------- geometry

def schema(cycle):
    """cycle: list of iterations, each a list of the levels tried (the last one accepted).

    Returns the names of the free variables and the points of period 0 as
    (name, kind, iteration, step)."""
    free_vars = [f"x{j}" for j in range(len(cycle))]
    points = []
    for j, levels in enumerate(cycle):
        points.append((f"x{j}", "iterate", j, None))
        for r, lv in enumerate(levels[:-1]):
            free_vars.append(f"h{j}_{r}")
            points.append((f"y{j}_{r}", "trial", j, Fr(1, 2 ** lv)))
    return free_vars, points


def coefficients(cycle, s, e, one, zero):
    """Coefficients (on the free vectors) of position and gradient of every point of period 0.

    e is e^(i alpha), one/zero the neutral elements of the field used (complex or Cq)."""
    free_vars, points = schema(cycle)
    n = len(free_vars)
    idx = {nm: i for i, nm in enumerate(free_vars)}
    base = lambda nm: [one if i == idx[nm] else zero for i in range(n)]
    p = len(cycle)
    pos = {f"x{j}": base(f"x{j}") for j in range(p)}
    pos_p = [s * e * v for v in base("x0")]                # x_p = A x_0
    grad = {}
    for j, levels in enumerate(cycle):
        t = Fr(1, 2 ** levels[-1])
        succ = pos[f"x{j + 1}"] if j + 1 < p else pos_p
        grad[f"x{j}"] = [(a - b) / t for a, b in zip(pos[f"x{j}"], succ)]
    out = {}
    for nm, kind, j, t in points:
        if kind == "iterate":
            out[nm] = (pos[nm], grad[nm])
        else:
            r = nm.split("_")[1]
            out[nm] = ([a - t * g for a, g in zip(pos[f"x{j}"], grad[f"x{j}"])], base(f"h{j}_{r}"))
    return free_vars, points, out


# ------------------------------------------------------------------ conditions

def condition_terms(i, j, kappa, mu, L):
    """Condition f_i - f_j - <g_j, x_i - x_j> - kappa(|g_i - g_j|^2/L + mu |x_i - x_j|^2
    - 2 mu/L <g_i - g_j, x_i - x_j>) >= 0, as a list of terms.

    i, j: (name, period) or "*" for x*. Returns (terms_f, terms_product):
    terms_f = [(coef, name, period)], terms_product = [(coef, (name, period, 'x'|'g'),
    (name, period, 'x'|'g'))]."""
    tf, tp = [], []
    if i != "*":
        tf.append((1, i[0], i[1]))
    if j != "*":
        tf.append((-1, j[0], j[1]))
    dx = ([(1, (i[0], i[1], "x"))] if i != "*" else []) + ([(-1, (j[0], j[1], "x"))] if j != "*" else [])
    dg = ([(1, (i[0], i[1], "g"))] if i != "*" else []) + ([(-1, (j[0], j[1], "g"))] if j != "*" else [])
    if j != "*":
        for c, u in dx:
            tp.append((-c, (j[0], j[1], "g"), u))
    for (c1, u), (c2, v) in itertools.product(dg, dg):
        tp.append((-kappa * c1 * c2 / L, u, v))
    for (c1, u), (c2, v) in itertools.product(dx, dx):
        tp.append((-kappa * mu * c1 * c2, u, v))
    for (c1, u), (c2, v) in itertools.product(dg, dx):
        tp.append((2 * kappa * mu / L * c1 * c2, u, v))
    return tf, tp


def pairs(points, M):
    """Ordered pairs (i, j) to check: period 0 against periods 0..M, and with x*."""
    names = [nm for nm, _, _, _ in points]
    out = []
    for a in names:
        out += [((a, 0), "*"), ("*", (a, 0))]
        for m in range(0, M + 1):
            for b in names:
                if m == 0 and a == b:
                    continue
                out += [((a, 0), (b, m)), ((b, m), (a, 0))]
    return out


# ------------------------------------------------------------------- numerical

def problem(cycle, s, alphas, mu, L, M, margin=None):
    """SDP: variables H (one per angle) and values of f. Maximizes the margin."""
    kappa = 1 / (2 * (1 - mu / L))
    free_vars, points = schema(cycle)
    n = len(free_vars)
    H = [cp.Variable((n, n), hermitian=True) for _ in alphas]
    names_f = [nm for nm, _, _, _ in points]
    f = {nm: cp.Variable() for nm in names_f}
    t = cp.Variable()
    con = [Hi >> 0 for Hi in H] + [f["x0"] == 1, t <= 1]
    data = []
    for a in alphas:
        e = complex(math.cos(a), math.sin(a))
        _, _, co = coefficients(cycle, s, e, 1 + 0j, 0j)
        data.append((e, co))

    def f_value(name, period):
        return s ** (2 * period) * f[name]

    def product_value(u, v):
        expr = 0
        for Hi, (e, co) in zip(H, data):
            cu = np.array(co[u[0]][0 if u[2] == "x" else 1], dtype=complex) * (s * e) ** u[1]
            cv = np.array(co[v[0]][0 if v[2] == "x" else 1], dtype=complex) * (s * e) ** v[1]
            W = np.outer(cu, np.conj(cv))      # u conj(v)^T: sum_ab cu_a conj(cv_b) H_ab
            expr = expr + cp.real(cp.sum(cp.multiply(W, Hi)))
        return expr

    for i, j in pairs(points, M):
        tf, tp = condition_terms(i, j, kappa, mu, L)
        expr = sum(c * f_value(nm, p) for c, nm, p in tf)
        for c, u, v in tp:
            expr = expr + c * product_value(u, v)
        con.append(expr >= t)
    # Armijo in period 0
    for nm, kind, jj, tt in points:
        if kind == "trial":
            gg = product_value((f"x{jj}", 0, "g"), (f"x{jj}", 0, "g"))
            con.append(f[nm] - f[f"x{jj}"] + float(C * tt) * gg >= t)
    for jj, levels in enumerate(cycle):
        tacc = float(Fr(1, 2 ** levels[-1]))
        succ = f[f"x{jj + 1}"] if jj + 1 < len(cycle) else s ** 2 * f["x0"]
        gg = product_value((f"x{jj}", 0, "g"), (f"x{jj}", 0, "g"))
        con.append(f[f"x{jj}"] - succ - float(C) * tacc * gg >= t)
    prob = cp.Problem(cp.Maximize(t), con)
    return prob, H, f, t


def numerical(cycle, s, alphas, mu, L, M):
    prob, H, f, t = problem(cycle, s, alphas, mu, L, M)
    prob.solve(solver="CLARABEL")
    if prob.status != "optimal" or t.value is None or t.value <= 0:
        return None
    return [Hi.value for Hi in H], {k: v.value for k, v in f.items()}, float(t.value)


def max_s(cycle, alphas, mu, L, M, lo, hi, tol=1e-7):
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if numerical(cycle, mid, alphas, mu, L, M) is not None:
            lo = mid
        else:
            hi = mid
    return lo


# ------------------------------------------------------- vectorized numerical

def matrices(cycle, s, alphas, mu, L, M, c_interval=(C, C)):
    """All the conditions as sparse linear forms.

    For each angle two sparse matrices WR, WI (conditions x n^2, columns in the order
    of cp.vec, by columns) with condition = sum_angles (WR vec(Re H) - WI vec(Im H)) + F f.
    Each condition touches few free vectors, so the matrices are very sparse.
    The rows are: the pairs of pairs(points, M), then the rejections, then the acceptances."""
    c_min, c_max = c_interval
    kappa = 1 / (2 * (1 - mu / L))
    free_vars, points = schema(cycle)
    n = len(free_vars)
    names_f = [nm for nm, _, _, _ in points]
    jf = {nm: k for k, nm in enumerate(names_f)}
    rows = []                       # (terms_f [(coef, name, power of s)], terms_product)
    for i, j in pairs(points, M):
        tf, tp = condition_terms(i, j, kappa, mu, L)
        rows.append(([(c, nm, 2 * p) for c, nm, p in tf], tp))
    for nm, kind, jj, tt in points:
        if kind == "trial":
            g = (f"x{jj}", 0, "g")
            rows.append(([(1, nm, 0), (-1, f"x{jj}", 0)], [(float(c_min * tt), g, g)]))
    for jj, levels in enumerate(cycle):
        tacc = float(c_max * Fr(1, 2 ** levels[-1]))
        g = (f"x{jj}", 0, "g")
        succ = [(-1, f"x{jj + 1}", 0)] if jj + 1 < len(cycle) else [(-1, "x0", 2)]
        rows.append(([(1, f"x{jj}", 0)] + succ, [(-tacc, g, g)]))
    K = len(rows)
    F = np.zeros((K, len(names_f)))
    for k, (tf, _) in enumerate(rows):
        for c, nm, q in tf:
            F[k, jf[nm]] += c * s ** q
    WR, WI = [], []
    for a in alphas:
        e = complex(math.cos(a), math.sin(a))
        _, _, co = coefficients(cycle, s, e, 1 + 0j, 0j)
        vect = {}
        for nm in names_f:
            for kd in "xg":
                v = np.array(co[nm][0 if kd == "x" else 1], dtype=complex)
                nz = np.nonzero(v)[0]
                vect[(nm, kd)] = (nz, v[nz])
        ri, col, val = [], [], []
        for k, (_, tp) in enumerate(rows):
            acc = {}
            for c, u, v in tp:
                factor = c * s ** (u[1] + v[1]) * e ** (u[1] - v[1])
                iu, cu = vect[(u[0], u[2])]
                iv, cv = vect[(v[0], v[2])]
                block = factor * np.outer(cu, np.conj(cv))
                for x, ia in enumerate(iu):
                    for y, ib in enumerate(iv):
                        idx = int(ia) + int(ib) * n           # order of cp.vec (by columns)
                        acc[idx] = acc.get(idx, 0) + block[x, y]
            for idx, z in acc.items():
                ri.append(k)
                col.append(idx)
                val.append(z)
        val = np.array(val, dtype=complex)
        WR.append(sp.csr_matrix((val.real, (ri, col)), shape=(K, n * n)))
        WI.append(sp.csr_matrix((val.imag, (ri, col)), shape=(K, n * n)))
    return WR, WI, F, names_f, n


def tail_forms(cycle, s, alphas, mu, L):
    """Linear forms for the tail m > M, for each pair (a, b) and order.

    For m > M the condition between a (period 0) and b (period m) is
    c0 + s^(2m) c2 + s^m Re(sum_alpha e^(i m alpha) k_alpha), where c0 is the
    condition with x*, c2 collects the terms all at period m and k_alpha the mixed
    terms, all written as <A^m u_b, v_a>. Returns the forms of c0 and c2
    (part on f and, for each angle, real and imaginary parts on vec(H)) and of k_alpha."""
    kappa = 1 / (2 * (1 - mu / L))
    free_vars, points = schema(cycle)
    n = len(free_vars)
    names_f = [nm for nm, _, _, _ in points]
    jf = {nm: k for k, nm in enumerate(names_f)}
    data = []
    for a in alphas:
        e = complex(math.cos(a), math.sin(a))
        _, _, co = coefficients(cycle, s, e, 1 + 0j, 0j)
        vect = {}
        for nm in names_f:
            for kd in "xg":
                v = np.array(co[nm][0 if kd == "x" else 1], dtype=complex)
                nz = np.nonzero(v)[0]
                vect[(nm, kd)] = (nz, v[nz])
        data.append(vect)

    def add(acc, coef, vect, u, v):
        iu, cu = vect[u]
        iv, cv = vect[v]
        block = coef * np.outer(cu, np.conj(cv))
        for x, ia in enumerate(iu):
            for y, ib in enumerate(iv):
                idx = int(ia) + int(ib) * n
                acc[idx] = acc.get(idx, 0) + block[x, y]

    rows = []
    for a in names_f:
        for b in names_f:
            for ordering in (0, 1):
                i, j = ((a, 0), (b, "m")) if ordering == 0 else ((b, "m"), (a, 0))
                t0f, t0p = condition_terms((a, 0), "*", kappa, mu, L) if ordering == 0 \
                    else condition_terms("*", (a, 0), kappa, mu, L)
                tf, tp = condition_terms(i, j, kappa, mu, L)
                f0, f2 = np.zeros(len(names_f)), np.zeros(len(names_f))
                for c, nm, q in t0f:
                    f0[jf[nm]] += c
                for c, nm, q in tf:
                    if q == "m":
                        f2[jf[nm]] += c
                per_angle = []
                for vect in data:
                    a0, a2, ak = {}, {}, {}
                    for c, u, v in t0p:
                        add(a0, c, vect, (u[0], u[2]), (v[0], v[2]))
                    for c, u, v in tp:
                        if u[1] == "m" and v[1] == "m":
                            add(a2, c, vect, (u[0], u[2]), (v[0], v[2]))
                        elif u[1] == "m":
                            add(ak, c, vect, (u[0], u[2]), (v[0], v[2]))
                        elif v[1] == "m":
                            add(ak, c, vect, (v[0], v[2]), (u[0], u[2]))
                    per_angle.append((a0, a2, ak))
                rows.append((f0, f2, per_angle))
    R = len(rows)

    def sparse(choice, part):
        out = []
        for k_ang in range(len(alphas)):
            ri, col, val = [], [], []
            for r, (_, _, pa) in enumerate(rows):
                for idx, z in pa[k_ang][choice].items():
                    ri.append(r)
                    col.append(idx)
                    val.append(z.real if part == "re" else z.imag)
            out.append(sp.csr_matrix((val, (ri, col)), shape=(R, n * n)))
        return out

    F0 = np.array([r[0] for r in rows])
    F2 = np.array([r[1] for r in rows])
    return (F0, sparse(0, "re"), sparse(0, "im"), F2, sparse(1, "re"), sparse(1, "im"),
            sparse(2, "re"), sparse(2, "im"))


def _fast_problem(cycle, s, alphas, mu, L, M, tail=True, c_interval=(C, C)):
    """SDP with the conditions up to period M and, if tail, the constraint that guarantees
    all those beyond M: c0 - s^(2(M+1)) |c2| - s^(M+1) sum_alpha |k_alpha|_1 >= t.
    With the tail constraint a few explicit periods suffice even when s is close to 1."""
    WR, WI, F, names_f, n = matrices(cycle, s, alphas, mu, L, M, c_interval)
    fv = cp.Variable(len(names_f))
    t = cp.Variable()
    con = [fv[names_f.index("x0")] == 1, t <= 1]
    expression = F @ fv
    Xs, Ys, vx, vy = [], [], [], []
    for A_re, A_im in zip(WR, WI):
        X = cp.Variable((n, n), symmetric=True)
        Y = cp.Variable((n, n))
        con += [Y == -Y.T, cp.bmat([[X, -Y], [Y, X]]) >> 0]
        x, y = cp.vec(X, order="F"), cp.vec(Y, order="F")
        expression = expression + A_re @ x - A_im @ y
        Xs.append(X)
        Ys.append(Y)
        vx.append(x)
        vy.append(y)
    con.append(expression >= t)
    if tail:
        F0, C0r, C0i, F2, C2r, C2i, Kr, Ki = tail_forms(cycle, s, alphas, mu, L)
        c0 = F0 @ fv + sum(C0r[q] @ vx[q] - C0i[q] @ vy[q] for q in range(len(alphas)))
        c2 = F2 @ fv + sum(C2r[q] @ vx[q] - C2i[q] @ vy[q] for q in range(len(alphas)))
        R = F0.shape[0]
        u2 = cp.Variable(R)
        con += [u2 >= c2, u2 >= -c2]
        sum_k = 0
        for q in range(len(alphas)):
            re_k = Kr[q] @ vx[q] - Ki[q] @ vy[q]
            im_k = Ki[q] @ vx[q] + Kr[q] @ vy[q]
            ur, ui = cp.Variable(R), cp.Variable(R)
            con += [ur >= re_k, ur >= -re_k, ui >= im_k, ui >= -im_k]
            sum_k = sum_k + ur + ui
        con.append(c0 - s ** (2 * (M + 1)) * u2 - s ** (M + 1) * sum_k >= t)
    return cp.Problem(cp.Maximize(t), con), (WR, WI, F, names_f, n), fv, t, Xs, Ys


def numerical_fast(cycle, s, alphas, mu, L, M, solver="CLARABEL", c_interval=(C, C)):
    """Like numerical, but with the constraints in sparse matrix form: much faster."""
    prob, (WR, WI, F, names_f, n), fv, t, Xs, Ys = _fast_problem(cycle, s, alphas, mu, L, M, c_interval=c_interval)
    best = None
    # CLARABEL is more accurate but sometimes fails on long cycles: then SCS, at high precision
    for name, opt in ([(solver, {})] if solver != "CLARABEL"
                      else [("CLARABEL", {}), ("SCS", {"eps": 1e-9, "max_iters": 200000})]):
        try:
            prob.solve(solver=name, **opt)
        except cp.error.SolverError:
            continue
        if prob.status not in ("optimal", "optimal_inaccurate") or t.value is None:
            continue
        # a posteriori check: H projected onto the semidefinite cone, conditions recomputed
        H = []
        for X, Y in zip(Xs, Ys):
            Hm = X.value + 1j * Y.value
            Hm = (Hm + Hm.conj().T) / 2
            ev, V = np.linalg.eigh(Hm)
            H.append((V * np.maximum(ev, 0)) @ V.conj().T)
        val = F @ fv.value
        for A_re, A_im, Hm in zip(WR, WI, H):
            val = val + A_re @ Hm.real.flatten(order="F") - A_im @ Hm.imag.flatten(order="F")
        margin = float(val.min())
        if margin > 0:
            best = (H, dict(zip(names_f, fv.value)), margin)
            break
    return best


def margin(cycle, s, alphas, mu, L, M):
    """Optimal margin t(s) of the SDP (negative if there is no trajectory), or None if the solvers fail.

    For the search over s only the sign of t matters: it is more stable than the margin
    recomputed after the projection, which is needed only for the exact construction."""
    prob, _, _, t, _, _ = _fast_problem(cycle, s, alphas, mu, L, M)
    for name in ("CLARABEL", "SCS"):
        try:
            prob.solve(solver=name)
        except cp.error.SolverError:
            continue
        if prob.status in ("optimal", "optimal_inaccurate") and t.value is not None:
            return float(t.value)
    return None


def max_s_fast(cycle, alphas, mu, L, M, lo, hi, tol=1e-7):
    """Largest s for which the trajectory exists (bisection on the sign of the margin)."""
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        t = margin(cycle, mid, alphas, mu, L, M)
        if t is not None and t > 0:
            lo = mid
        else:
            hi = mid
    return lo


def max_s_secant(cycle, alphas, mu, L, M, s_guess, tol=1e-6, max_iter=40):
    """Largest s with t(s) > 0, by regula falsi (Illinois variant) on the margin t(s).

    t(s) is decreasing and smooth near the root: usually 5-8 solves suffice,
    against the 20 of bisection. Returns (s, number of solves), with t(s) > 0
    verified by the solver, or (None, number of solves) if no s tried
    has a positive margin: no witness found (which does not prove that the cycle is impossible)."""
    evaluate = lambda s: margin(cycle, s, alphas, mu, L, M)
    tally1 = 0
    a, b = s_guess * 0.995, s_guess * 1.005
    ta, tb = evaluate(a), evaluate(b)
    tally1 += 2
    while ta is None or ta <= 0:                       # widen downwards
        b, tb = a, ta if ta is not None else -1.0
        a *= 0.97
        ta = evaluate(a)
        tally1 += 1
        if tally1 > max_iter:
            return None, tally1
    while tb is not None and tb > 0:                   # widen upwards
        a, ta = b, tb
        b = min(0.9999, b * 1.03)
        tb = evaluate(b)
        tally1 += 1
        if tally1 > max_iter or b >= 0.9999:
            return a, tally1
    tb = tb if tb is not None else -1.0
    side = 0
    while b - a > tol * b and tally1 < max_iter:
        c = (a * tb - b * ta) / (tb - ta)
        c = min(max(c, a + 0.05 * (b - a)), b - 0.05 * (b - a))
        tc = evaluate(c)
        tally1 += 1
        if tc is not None and tc > 0:
            a, ta = c, tc
            if side == -1:
                tb /= 2
            side = -1
        else:
            b, tb = c, (tc if tc is not None else tb / 2)
            if side == 1:
                ta /= 2
            side = 1
    return a, tally1


# ----------------------------------------------------------------------- exact

def rational(x, den=10 ** 9):
    return Fr(round(float(x) * den), den)


def round_off(H_num, f_num, angles_q):
    """Rational Hermitian semidefinite H (the off-diagonal part is shrunk if needed)."""
    Hq = []
    for Hn in H_num:
        n = Hn.shape[0]
        M = [[Cq(rational(Hn[a, b].real), rational(Hn[a, b].imag)) for b in range(n)]
             for a in range(n)]
        for a in range(n):
            M[a][a] = Cq(M[a][a].re)
            for b in range(a + 1, n):
                M[b][a] = M[a][b].conj()
        factor = Fr(1)
        while not semidefinite_h(M):
            factor *= Fr(999999, 1000000)
            M = [[M[a][b] if a == b else M[a][b] * Fr(999999, 1000000) for b in range(n)]
                 for a in range(n)]
        Hq.append(M)
    fq = {k: rational(v) for k, v in f_num.items()}
    fq["x0"] = Fr(1)
    return Hq, fq


def semidefinite_h(M):
    """Rational Hermitian matrix: positive semidefinite? (real 2n x 2n form, exact Gauss)."""
    n = len(M)
    R = [[Fr(0)] * (2 * n) for _ in range(2 * n)]
    for a in range(n):
        for b in range(n):
            R[a][b] = M[a][b].re
            R[a + n][b + n] = M[a][b].re
            R[a][b + n] = -M[a][b].im
            R[a + n][b] = M[a][b].im
    return real_semidefinite(R)


def real_semidefinite(S):
    """Exact semidefiniteness of a rational symmetric matrix (zero pivots allowed)."""
    A = [r[:] for r in S]
    n = len(A)
    for k in range(n):
        if A[k][k] < 0:
            return False
        if A[k][k] == 0:
            if any(A[k][j] != 0 for j in range(k, n)):
                return False
            continue
        for i in range(k + 1, n):
            f = A[i][k] / A[k][k]
            if f:
                for j in range(k, n):
                    A[i][j] -= f * A[k][j]
    return True


def exact_check(cycle, s, angles, Hq, fq, mu, L, M, c_interval=(C, C)):
    """Checks in fractions all the conditions for m <= M and the tail for m > M.

    angles: list of rational (cos, sin) with cos^2 + sin^2 = 1.
    Returns (ok, smallest margin, details)."""
    c_min, c_max = c_interval
    kappa = 1 / (2 * (1 - mu / L))
    free_vars, points = schema(cycle)
    n = len(free_vars)
    one, zero = Cq(1), Cq(0)
    data = []
    for (cs, sn), Hm in zip(angles, Hq):
        assert cs * cs + sn * sn == 1
        e = Cq(cs, sn)
        _, _, co = coefficients(cycle, s, e, one, zero)
        data.append((e, co, Hm))
    if not all(semidefinite_h(Hm) for Hm in Hq):
        return False, None, "H not semidefinite"

    powers = {}

    def ep(e, k):
        dict_key = (e.re, e.im, k)
        if dict_key not in powers:
            r = Cq(1)
            b = e if k >= 0 else e.conj()
            for _ in range(abs(k)):
                r = r * b
            powers[dict_key] = r
        return powers[dict_key]

    def form(cu, cv, Hm):
        tot = Cq(0)
        for a in range(n):
            if cu[a].re == 0 and cu[a].im == 0:
                continue
            for b in range(n):
                if cv[b].re == 0 and cv[b].im == 0:
                    continue
                tot = tot + cu[a] * cv[b].conj() * Hm[a][b]
        return tot

    def product_value(u, v):
        """Exact <A^pu u, A^pv v>, summed over the planes."""
        tot = Fr(0)
        for e, co, Hm in data:
            cu = co[u[0]][0 if u[2] == "x" else 1]
            cv = co[v[0]][0 if v[2] == "x" else 1]
            tot += s ** (u[1] + v[1]) * (ep(e, u[1] - v[1]) * form(cu, cv, Hm)).re
        return tot

    def condition(i, j):
        tf, tp = condition_terms(i, j, kappa, mu, L)
        val = sum(c * s ** (2 * p) * fq[nm] for c, nm, p in tf)
        for c, u, v in tp:
            val += c * product_value(u, v)
        return val

    margin = None
    for i, j in pairs(points, M):
        v = condition(i, j)
        if v < 0:
            return False, v, f"condition violated: {i} {j}"
        margin = v if margin is None else min(margin, v)
    # Armijo
    for nm, kind, jj, tt in points:
        if kind == "trial":
            gg = product_value((f"x{jj}", 0, "g"), (f"x{jj}", 0, "g"))
            if not fq[nm] - fq[f"x{jj}"] + c_min * tt * gg > 0:
                return False, None, f"rejection not strict in {nm}"
    for jj, levels in enumerate(cycle):
        tacc = Fr(1, 2 ** levels[-1])
        succ = fq[f"x{jj + 1}"] if jj + 1 < len(cycle) else s ** 2 * fq["x0"]
        gg = product_value((f"x{jj}", 0, "g"), (f"x{jj}", 0, "g"))
        if not fq[f"x{jj}"] - succ - c_max * tacc * gg >= 0:
            return False, None, f"acceptance violated in iteration {jj}"
    # tail: for m > M the condition differs from the one with x* by cross
    # terms (one vector at period m) and squared terms (both at period m)
    names = [nm for nm, _, _, _ in points]
    tail = []
    for a, b in itertools.product(names, names):
        for ordering in (0, 1):
            i, j = ((a, 0), (b, "m")) if ordering == 0 else ((b, "m"), (a, 0))
            tf, tp = condition_terms(i, j, kappa, mu, L)
            limit = condition((a, 0), "*") if ordering == 0 else condition("*", (a, 0))
            # for m > M: condition = limit + s^(2m) c2 + s^m Re(sum_alpha e^(+-i m alpha) z),
            # with c2 from the terms all at period m and z from the mixed terms
            c2 = Fr(0)
            k = [Cq(0) for _ in data]
            for c, nm, p in tf:
                if p == "m":
                    c2 += c * fq[nm]
            for c, u, v in tp:
                if u[1] == "m" and v[1] == "m":
                    c2 += c * product_value((u[0], 0, u[2]), (v[0], 0, v[2]))
                elif u[1] == "m" or v[1] == "m":
                    um, v0 = (u, v) if u[1] == "m" else (v, u)      # <A^m u_b, v_a>
                    for q, (e, co, Hm) in enumerate(data):
                        k[q] = k[q] + form(co[um[0]][0 if um[2] == "x" else 1],
                                           co[v0[0]][0 if v0[2] == "x" else 1], Hm) * c
            kmixed = sum((z.abs1() for z in k), Fr(0))
            tail.append((a, b, ordering, limit, c2, kmixed))
            if not limit > s ** (2 * (M + 1)) * abs(c2) + s ** (M + 1) * kmixed:
                return False, None, f"tail not guaranteed: {a} {b} {ordering}"
    return True, margin, tail


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mu", type=Fr, default=Fr(1))
    ap.add_argument("--L", type=Fr, default=Fr(5))
    ap.add_argument("--c-interval", type=Fr, nargs=2, metavar=("MIN", "MAX"), default=(C, C),
                    help="same trajectory for all the Armijo parameters in [MIN, MAX]")
    ap.add_argument("--cycle", default="0,1", help="iterations separated by '|', levels by ','")
    ap.add_argument("--s", type=Fr, required=True, help="rational scale factor")
    ap.add_argument("--angles", default="1:0,0:1,-1:0",
                    help="comma-separated rational pairs cos:sin (cos^2 + sin^2 = 1)")
    ap.add_argument("--M", type=int, default=60)
    ap.add_argument("--json", type=Path, required=True)
    a = ap.parse_args()
    c_min, c_max = a.c_interval
    if not 0 < c_min <= c_max < 1:
        ap.error("need 0 < MIN <= MAX < 1")
    cycle = [[int(v) for v in it.split(",")] for it in a.cycle.split("|")]
    angles = [tuple(Fr(v) for v in c.split(":")) for c in a.angles.split(",")]
    alphas = [math.atan2(float(sn), float(cs)) for cs, sn in angles]
    rs = numerical_fast(cycle, float(a.s), alphas, float(a.mu), float(a.L), a.M, c_interval=a.c_interval)
    if rs is None:
        sys.exit(f"no numerical trajectory with s = {a.s}")
    H_num, f_num, marg = rs
    print(f"# numerical SDP: margin {marg:.3g}", file=sys.stderr)
    Hq, fq = round_off(H_num, f_num, angles)
    ok, margin, info = exact_check(cycle, a.s, angles, Hq, fq, a.mu, a.L, a.M, a.c_interval)
    if not ok:
        sys.exit(f"exact verification failed: {info}")
    rho = a.s ** 2
    data = {"mu": str(a.mu), "L": str(a.L), "cycle": a.cycle, "s": str(a.s), "rho": str(rho), "M": a.M,
            "angles": [[str(cs), str(sn)] for cs, sn in angles],
            "H": [[[[str(x.re), str(x.im)] for x in row] for row in Hm] for Hm in Hq],
            "f": {k: str(v) for k, v in fq.items()}}
    if (c_min, c_max) != (C, C):
        data["c_interval"] = [str(c_min), str(c_max)]
    a.json.write_text(json.dumps(data, indent=1))
    print(f"cycle {a.cycle}, mu = {a.mu}, L = {a.L}: exact witness with s = {a.s}, "
          f"contraction per period s^2 = {float(rho):.7f}, smallest margin {float(margin):.3g}; "
          f"saved to {a.json}")


if __name__ == "__main__":
    main()
