"""Second, independent check of the polynomial certificates on quadratics (exact/searches/quadratics_T.json).

Rebuilds with SymPy, in exact arithmetic, the 16 residuals of each certificate,
    rho_m v_p - b_p v_j + sum_a alpha_a a + b_p sum_a' eta_a' a',
with v_p = b_p + u_p (u_p quadratic with Bernstein coefficients >= 0 on [1, L]), b_p = (1 - 2^-p lambda)^2,
a among the Armijo tests at level p (acceptance of p, rejection of p - 1) and a' among those at level j, and
m = m(p, j) = 1 + |j - p| + [0 < j <= p] trials of T. For a nonzero residual it checks the sign just to the
right of the left endpoint and the absence of interior roots of odd multiplicity on the square-free factors with
Sturm sequences (Poly.count_roots), without the Bernstein coefficients used by verify_quadratics.py.
It also checks the factors: (104/125)^(m+1) at L = 7 and w = 1, (169/200)^(m+1) at L = 8 and w = 1,
rho_m^7 <= (9/16)^(2m + 3) at L = 7 and w = 3/2.
Usage, from the repository root:  python exact/searches/verify_quadratics_sturm.py [file]
"""
import json
import sys
from itertools import product
from pathlib import Path

import sympy as sp

lam = sp.symbols("lam")
Q = sp.Rational


def b(p):
    return (1 - lam / 2 ** p) ** 2


def test(j):
    t = Q(1, 2 ** j)
    out = [lam * (t * lam - Q(3, 2))]
    if j > 0:
        out.append(lam * (Q(3, 2) - 2 * t * lam))
    return out


def trials_T(p, j):
    return 1 + abs(j - p) + int(0 < j <= p)


def nonnegative(P, a, c):
    """P >= 0 on [a, c] in exact arithmetic."""
    P = sp.Poly(P, lam)
    if P.is_zero:
        return True
    if P.eval(a) < 0 or P.eval(c) < 0:
        return False
    if a == c:
        return True
    # The first nonzero derivative at a gives the sign of P just to the right of a.
    # The values at the endpoints alone do not determine the sign when both are zero.
    derivative = P
    while derivative.eval(a) == 0:
        derivative = derivative.diff()
    if derivative.eval(a) < 0:
        return False
    for factor, multiplicity in P.sqf_list()[1]:
        if multiplicity % 2 and factor.degree() > 0:
            inner_list = factor.count_roots(a, c) - int(factor.eval(a) == 0) - int(factor.eval(c) == 0)
            if inner_list > 0:
                return False
    return True


def main(route):
    p = (lam - 1) * (lam - 7)
    for polynomial in (p, p * (lam - 4) ** 2):
        assert not nonnegative(polynomial, 1, 7)
        assert nonnegative(-polynomial, 1, 7)
    assert not nonnegative((lam - 2) * (lam - 5), 1, 7)
    assert nonnegative((lam - 4) ** 2, 1, 7)
    assert nonnegative(0, 1, 7)
    data = json.load(open(route))
    expected_values = {(Q(7), Q(1)), (Q(7), Q(3, 2)), (Q(8), Q(1))}
    assert {(Q(d["L"]), Q(d["w"])) for d in data} == expected_values and len(data) == 3
    for d in data:
        L, w = Q(d["L"]), Q(d["w"])
        rho = [Q(v) for v in d["factors_per_trial_count"]]
        assert len(rho) == 4 and all(0 < r < 1 for r in rho)
        for m, r in enumerate(rho, 1):
            if w == 1:
                assert r == (Q(104, 125) if L == 7 else Q(169, 200)) ** (m + 1)
            else:
                assert r ** 7 <= Q(9, 16) ** (2 * m + 3)
        pot = [[Q(v) for v in row] for row in d["potentials"]]
        assert len(pot) == 4 and all(len(row) == 3 and min(row) >= 0 for row in pot)
        z = (lam - 1) / (L - 1)
        v = [b(p) + x * (1 - z) ** 2 + 2 * y * z * (1 - z) + t * z ** 2 for p, (x, y, t) in enumerate(pot)]
        for p, j in product(range(4), repeat=2):
            alpha = [Q(x) for x in d["multipliers"][f"{p}{j}"]]
            constraints = test(p) + [b(p) * t for t in test(j)]
            assert len(alpha) == len(constraints) and min(alpha) >= 0
            residual = rho[trials_T(p, j) - 1] * v[p] - b(p) * v[j] + sum(x * y for x, y in zip(alpha, constraints))
            assert nonnegative(residual, Q(1), L), (L, w, p, j)
        print(f"L = {L}, w = {w}: 16 residuals >= 0 on [1, {L}] (Sturm sequences)")
    print("quadratics: three certificates verified in exact arithmetic (Sturm)")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O: the rational checks use assert.")
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("quadratics_T.json"))
