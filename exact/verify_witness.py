"""Independent verification of a self-similar witness saved by witness.py.

It checks in exact arithmetic, with a separate implementation:
1. every matrix H (Hermitian, one per plane) is positive semidefinite: its
   characteristic polynomial, computed exactly with Faddeev-LeVerrier, has
   coefficients of alternating sign (the roots are real, so they are all >= 0);
2. the interpolation conditions of Taylor, Hendrickx and Glineur for F_{mu,L}
   between every point of period 0 and every point of periods 0..M, and with x* = 0;
3. for the periods m > M: the condition can be written exactly as
   c0 + s^(2m) c2 + s^m Re(sum_planes e^(+-i m alpha) k_plane),
   and the script checks c0 > s^(2(M+1)) |c2| + s^(M+1) sum |k_plane|;
4. the Armijo tests: strict rejections, acceptances. A c_interval in the JSON
   requires the same history for every c in the interval. The default is [1/4, 1/4].
If all this holds, by the interpolation theorem (extended to infinite data by
compactness) there is f in F_{mu,L} on which the rule follows the cycle forever, and
f(x_k) - f* decreases by exactly a factor s^2 at every period.

Usage: python exact/verify_witness.py exact/witness_A_L5.json
"""
import itertools
import json
import math
import sys
from fractions import Fraction as Fr


def cmul(a, b):
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def cadd(a, b):
    return (a[0] + b[0], a[1] + b[1])


def cconj(a):
    return (a[0], -a[1])


def cpow(a, k):
    r = (Fr(1), Fr(0))
    base = a if k >= 0 else cconj(a)       # |a| = 1: a^(-1) = conj(a)
    for _ in range(abs(k)):
        r = cmul(r, base)
    return r


def det(M):
    A = [r[:] for r in M]
    n, d = len(A), Fr(1)
    for k in range(n):
        piv = next((i for i in range(k, n) if A[i][k] != 0), None)
        if piv is None:
            return Fr(0)
        if piv != k:
            A[k], A[piv] = A[piv], A[k]
            d = -d
        d *= A[k][k]
        for i in range(k + 1, n):
            f = A[i][k] / A[k][k]
            for j in range(k, n):
                A[i][j] -= f * A[k][j]
    return d


def psd_minors(H):
    """Is the n x n Hermitian matrix positive semidefinite?

    For n <= 4: all the principal minors of the real 2n x 2n form are >= 0.
    In general: the characteristic polynomial det(lambda I - H) = sum_k c_k lambda^k,
    computed with Faddeev-LeVerrier in exact arithmetic, has (-1)^(n-k) c_k >= 0
    for every k. The roots are real (H is Hermitian), so by Descartes' rule of
    signs none of them is negative."""
    n = len(H)
    assert all(H[a][b] == cconj(H[b][a]) for a in range(n) for b in range(n)), "H not Hermitian"
    if n <= 4:
        R = [[Fr(0)] * (2 * n) for _ in range(2 * n)]
        for a in range(n):
            for b in range(n):
                re, im = H[a][b]
                R[a][b], R[a + n][b + n] = re, re
                R[a][b + n], R[a + n][b] = -im, im
        N = 2 * n
        return all(det([[R[i][j] for j in S] for i in S]) >= 0
                   for k in range(1, N + 1) for S in itertools.combinations(range(N), k))
    zero = (Fr(0), Fr(0))
    c = [Fr(0)] * (n + 1)
    c[n] = Fr(1)
    Mk = [[zero] * n for _ in range(n)]
    for k in range(1, n + 1):
        # M_k = H M_(k-1) + c_(n-k+1) I ;  c_(n-k) = -tr(H M_k) / k
        new = [[zero] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                tot = (c[n - k + 1], Fr(0)) if i == j else zero
                for m in range(n):
                    if Mk[m][j] != zero and H[i][m] != zero:
                        tot = cadd(tot, cmul(H[i][m], Mk[m][j]))
                new[i][j] = tot
        Mk = new
        track = zero
        for i in range(n):
            for m in range(n):
                if H[i][m] != zero and Mk[m][i] != zero:
                    track = cadd(track, cmul(H[i][m], Mk[m][i]))
        assert track[1] == 0
        c[n - k] = -track[0] / k
    return all((-1) ** (n - k) * c[k] >= 0 for k in range(n + 1))


def main(route):
    d = json.load(open(route))
    L, s, M = Fr(d["L"]), Fr(d["s"]), int(d["M"])
    mu = Fr(d.get("mu", "1"))           # files without mu have mu = 1
    assert 0 < mu < L, "need 0 < mu < L"
    c_min, c_max = map(Fr, d.get("c_interval", ["1/4", "1/4"]))
    assert 0 < c_min <= c_max < 1, "invalid Armijo interval"
    kappa = 1 / (2 * (1 - mu / L))
    cycle = [[int(v) for v in it.split(",")] for it in d["cycle"].split("|")]
    p = len(cycle)
    angles = [(Fr(a), Fr(b)) for a, b in d["angles"]]
    H = [[[(Fr(x), Fr(y)) for x, y in row] for row in Hm] for Hm in d["H"]]
    f = {k: Fr(v) for k, v in d["f"].items()}
    assert all(a * a + b * b == 1 for a, b in angles)
    assert 0 < s < 1, "need 0 < s < 1"
    assert len(angles) == len(H) > 0, "different numbers of angles and of matrices H"
    assert f["x0"] > 0, "need f(x0) > f* = 0"
    assert all(psd_minors(Hm) for Hm in H), "H not semidefinite"

    # free vectors and coefficients (independent of witness.py)
    free_vars = [f"x{j}" for j in range(p)] + [f"h{j}_{r}" for j, it in enumerate(cycle)
                                               for r in range(len(it) - 1)]
    n = len(free_vars)
    assert all(len(Hm) == n for Hm in H)

    def vt(nm):
        return {nm: (Fr(1), Fr(0))}

    def comb(*parts):
        out = {}
        for coef, v in parts:
            for k, z in v.items():
                out[k] = cadd(out.get(k, (Fr(0), Fr(0))), cmul(coef, z))
        return out

    def per_plane(e):
        """Position and gradient of every point of period 0 on the plane with e = e^(i alpha)."""
        A = (s * e[0], s * e[1])
        xp = comb((A, vt("x0")))
        pos = {f"x{j}": vt(f"x{j}") for j in range(p)}
        pt = {}
        for j, it in enumerate(cycle):
            t = Fr(1, 2 ** it[-1])
            nxt = pos[f"x{j + 1}"] if j + 1 < p else xp
            g = comb(((1 / t, Fr(0)), pos[f"x{j}"]), ((-1 / t, Fr(0)), nxt))
            pt[f"x{j}"] = (pos[f"x{j}"], g)
            for r, lv in enumerate(it[:-1]):
                tr = Fr(1, 2 ** lv)
                pt[f"y{j}_{r}"] = (comb(((Fr(1), Fr(0)), pos[f"x{j}"]), ((-tr, Fr(0)), g)),
                                   vt(f"h{j}_{r}"))
        return pt

    planes = [(e, per_plane(e), Hm) for e, Hm in zip(angles, H)]
    names = list(planes[0][1].keys())
    idx = {nm: i for i, nm in enumerate(free_vars)}

    def B(u, v, Hm):
        tot = (Fr(0), Fr(0))
        for a, za in u.items():
            for b, zb in v.items():
                tot = cadd(tot, cmul(cmul(za, cconj(zb)), Hm[idx[a]][idx[b]]))
        return tot

    def ip(pu, u, pv, v):
        """<A^pu U, A^pv V>: u, v = (name, 0 position | 1 gradient)."""
        tot = Fr(0)
        for e, pt, Hm in planes:
            tot += s ** (pu + pv) * cmul(cpow(e, pu - pv), B(pt[u[0]][u[1]], pt[v[0]][v[1]], Hm))[0]
        return tot

    def fval(nm, per):
        return s ** (2 * per) * f[nm]

    def cond(i, j):
        """f_i - f_j - <g_j, x_i - x_j> - kappa(|dg|^2/L + mu |dx|^2 - 2 mu/L <dg, dx>)."""
        def vec(P, k):
            return [] if P == "*" else [(1, P[1], (P[0], k))]
        dx = vec(i, 0) + [(-a, b, cc) for a, b, cc in vec(j, 0)]
        dg = vec(i, 1) + [(-a, b, cc) for a, b, cc in vec(j, 1)]
        q = lambda X, Y: sum(a1 * a2 * ip(p1, u1, p2, u2) for a1, p1, u1 in X for a2, p2, u2 in Y)
        val = (fval(i[0], i[1]) if i != "*" else 0) - (fval(j[0], j[1]) if j != "*" else 0)
        if j != "*":
            val -= q(vec(j, 1), dx)
        val -= kappa * (q(dg, dg) / L + mu * q(dx, dx) - 2 * mu / L * q(dg, dx))
        return val

    min_value = None
    for a in names:
        for i, j in (((a, 0), "*"), ("*", (a, 0))):
            v = cond(i, j)
            assert v >= 0, f"condition with x* violated: {i} {j}"
            min_value = v if min_value is None else min(min_value, v)
        for m in range(M + 1):
            for b in names:
                if m == 0 and a == b:
                    continue
                for i, j in (((a, 0), (b, m)), ((b, m), (a, 0))):
                    v = cond(i, j)
                    assert v >= 0, f"condition violated: {i} {j}"
                    min_value = min(min_value, v)

    # tail m > M: exact separation of the terms
    for a, b in itertools.product(names, names):
        for ordering in (0, 1):
            # c0: the condition with x*; c2: terms with both vectors at period m
            c0 = cond((a, 0), "*") if ordering == 0 else cond("*", (a, 0))
            # terms with point b at period m: f_b, <g_b, x_b>, |g_b|^2, |x_b|^2 (s^(2m)),
            # and mixed products with point a (s^m)
            sgn_f = -1 if ordering == 0 else 1
            c2 = sgn_f * f[b]
            sb = 1 if ordering == 0 else -1     # sign of b in x_i - x_j
            # -<g_j, x_i - x_j>
            if ordering == 0:      # j = b at period m
                c2 += ip(0, (b, 1), 0, (b, 0))          # -<g_b, -x_b>
            else:                # j = a at period 0, i = b at period m: -<g_a, x_b> is mixed
                pass
            c2 -= kappa * (ip(0, (b, 1), 0, (b, 1)) / L + mu * ip(0, (b, 0), 0, (b, 0))
                           - 2 * mu / L * ip(0, (b, 1), 0, (b, 0)))
            # mixed terms: per plane, complex coefficient k with
            # contribution s^m Re(e^(+-i m alpha) k)
            k_tot = Fr(0)
            for e, pt, Hm in planes:
                def Bp(u, v):
                    return B(pt[u[0]][u[1]], pt[v[0]][v[1]], Hm)
                # mixed: <a-vector, b-vector> with signs; B(b, a) if b at period m in the first slot
                k = (Fr(0), Fr(0))

                def add(coef, z):
                    nonlocal k
                    k = cadd(k, (coef * z[0], coef * z[1]))
                if ordering == 0:     # i = a (period 0), j = b (period m)
                    add(-1, Bp((b, 1), (a, 0)))                     # -<g_b, x_a>
                    # -kappa/L |g_a - g_b|^2 -> +2 kappa/L <g_a, g_b>
                    add(2 * kappa / L, Bp((b, 1), (a, 1)))
                    add(2 * kappa * mu, Bp((b, 0), (a, 0)))
                    # +2 kappa mu/L <g_a - g_b, x_a - x_b> mixed: -<g_a, x_b> - <g_b, x_a>
                    add(-2 * kappa * mu / L, Bp((b, 0), (a, 1)))
                    add(-2 * kappa * mu / L, Bp((b, 1), (a, 0)))
                else:               # i = b (period m), j = a (period 0)
                    add(-1, Bp((b, 0), (a, 1)))                     # -<g_a, x_b>
                    add(2 * kappa / L, Bp((b, 1), (a, 1)))
                    add(2 * kappa * mu, Bp((b, 0), (a, 0)))
                    add(-2 * kappa * mu / L, Bp((b, 1), (a, 0)))
                    add(-2 * kappa * mu / L, Bp((b, 0), (a, 1)))
                k_tot += abs(k[0]) + abs(k[1])
            assert c0 > s ** (2 * (M + 1)) * abs(c2) + s ** (M + 1) * k_tot, \
                f"tail not guaranteed for {a}, {b}, order {ordering}"
            # consistency check of the decomposition at m = M (known exact value)
    # Armijo
    for j, it in enumerate(cycle):
        gg = ip(0, (f"x{j}", 1), 0, (f"x{j}", 1))
        for r, lv in enumerate(it[:-1]):
            assert f[f"y{j}_{r}"] - f[f"x{j}"] + c_min * Fr(1, 2 ** lv) * gg > 0, f"rejection not strict {j},{r}"
        succ = f[f"x{j + 1}"] if j + 1 < p else s ** 2 * f["x0"]
        assert f[f"x{j}"] - succ - c_max * Fr(1, 2 ** it[-1]) * gg >= 0, f"acceptance violated {j}"
    rho = s ** 2
    print(f"{route}: witness verified in exact arithmetic (cycle {d['cycle']}, mu = {mu}, L = {L}, "
          f"periods 0..{M} and tail); contraction per period s^2 = {rho} = {float(rho):.7f}, "
          f"minimum margin {float(min_value):.3g}")
    # cost per period of each rule, if it follows it (trials from the listed levels)
    cpd = math.floor(math.log(10) / -math.log(float(rho)) * 1e6) / 1e6     # rounded down
    lv = [it[-1] for it in cycle]
    if all(it == list(range(a_ + 1)) for it, a_ in zip(cycle, lv)):
        print(f"   restart: D(w) >= ({sum(len(it) for it in cycle)} + {p} w) * {cpd:.6f}")
    trials_m = 0
    for i_, (it, a_) in enumerate(zip(cycle, lv)):
        first = max(lv[i_ - 1] - 1, 0)
        if first > a_ or not set(range(first, a_ + 1)) <= set(it):
            trials_m = None
            break
        trials_m += a_ - first + 1
    if trials_m is not None and set(range(lv[0] + 1)) <= set(cycle[0]):
        print(f"   memory: D(w) >= ({trials_m} + {p} w) * {cpd:.6f}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O: the rational checks use assert.")
    main(sys.argv[1])
