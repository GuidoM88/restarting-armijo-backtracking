"""Alternations of the steps t0/2 and t0/8 of the search T on quadratics, for every condition number
(a result of the repository only, not included in the paper).

Units mu = t0 = 1, beta = 1/2, 1/5 <= c <= 1/4, q = 4(1 - c), p(x) = (1 - x/2)(1 - x/8) = ((x - 5)^2 - 9)/16;
S = S(q), u_q and v_q as in Corollary 18, and b_q = 10 - u_q = 5 + sqrt(9 + 16 S). For the runs on quadratics with
spectrum in [1, kappa] that eventually alternate the two steps, the maximum s_max of |p| on the active eigenvalues
and the smallest number of active eigenvalues that attains it are:

    kappa <= v_q          no infinite alternation (Corollary 18(i))
    v_q < kappa < b_q     s_max = S, four eigenvalues (two of them get arbitrarily close)
    b_q <= kappa < 9      s_max = p(kappa), two eigenvalues
    kappa >= 9            s_max = 7/16, two eigenvalues: the pair {1, 9} for every c of the band

The largest cost per decade is (7 + 2w) ln 10 / ln(1/s_max^2), that is 12.53405284 at w = 1 for kappa >= 9.

Proof in brief. The limit measure of the weights before the step 1/2 has mean at most q, hence an atom in [1, q]. On
[1, 16/5], which contains [1, q], p decreases from 7/16 to -9/25: s <= 7/16 and no active eigenvalue lies above 9. For
s > S the proof of Proposition 17 excludes the measures on [1, 7], and |p| <= 5/16 < 9/25 on [7, 8]: the atom
5 + sqrt(9 + 16 s) > b_q is needed, so s <= S for kappa < b_q and s <= p(kappa) for b_q <= kappa <= 9. At s = S and
kappa < b_q the limit measure lies in [1, 7] and the proof of Corollary 18(ii) applies. Witness with two eigenvalues:
u = 10 - y and y, with 8 < y <= 9 and weights 1 and (3 - u)/(y - 3); the quotients are 3 and between 7 and 9, and
p(u) = p(y).

Checks: identities of p and numerical facts of the proof; 12 runs of T in fractions (c = 1/5, 6/25, 1/4 and
y = 17/2, 89/10, 899/100, 9) for 24 iterations from level 0, with the weight vector checked at every period;
b_q at c = 1/5 and 1/4 in interval arithmetic; at kappa = 89/10 the regime changes between c = 1/5 (two eigenvalues)
and c = 1/4 (four); the cost 12.53405284 at w = 1.
It needs SymPy and mpmath. Usage, from the repository root:  python exact/searches/verify_classification.py
"""
from fractions import Fraction as F

import sympy as sp
from mpmath import iv

from verify_alternation import bisection, curve, interval, step_T


def p(x):
    return (1 - x / 2) * (1 - x / 8)


def check_identity():
    x = sp.symbols("x", real=True)
    assert sp.expand(p(x) - ((x - 5) ** 2 - 9) / 16) == 0
    assert sp.expand(p(10 - x) - p(x)) == 0                      # p(u) = p(10 - u)
    assert sp.expand(sp.diff(p(x), x) - (x - 5) / 8) == 0         # p decreases on [1, 5], increases from 5
    assert p(F(1)) == p(F(9)) == F(7, 16)
    assert abs(p(F(16, 5))) == F(9, 25) < F(7, 16)               # on [1, q] the maximum of |p| is 7/16
    assert abs(p(F(7))) == F(5, 16) < F(9, 25)                   # |p| <= 5/16 on [7, 8]
    root = 3 * sp.sqrt(7) / 2                                   # at c_alt, b_q = 5 + 3 sqrt 7 / 2
    assert sp.expand(p(5 - root)) == sp.expand(p(5 + root)) == sp.Rational(27, 64)
    assert (F(1) + 6 * 8) / 7 == 7 > 2 * F(16, 5)                 # the second quotient exceeds 2q
    assert 9 < 4 * F(3)                                           # and does not exceed 4q


def check_pair(y, c):
    u = 10 - y
    high_weight = (3 - u) / (y - 3)
    assert 1 <= u < 2 and F(8) < y <= 9
    assert F(1, 6) <= high_weight and p(u) == p(y) > 0
    q = 4 * (1 - c)
    first = (u + y * high_weight) / (1 + high_weight)
    ratio = high_weight * ((y - 2) / (2 - u)) ** 2
    second = (u + y * ratio) / (1 + ratio)
    assert first == 3 and q / 2 < first <= q and 2 * q < second <= 4 * q
    if y == 9:
        assert high_weight == F(1, 3) and second == F(111, 13)
    # The run starts from level 0, as in Algorithm 1; after each period the weights are the initial ones times p(y)^2.
    initial = [F(1), high_weight]
    weights, level, levels, trials = list(initial), 0, [], []
    for i in range(24):
        level, n, weights = step_T([u, y], weights, c, level)
        levels.append(level)
        trials.append(n)
        if i % 2:
            assert weights == [p(y) ** (i + 1) * w for w in initial]
    assert levels == [1, 3] * 12 and trials == [2] + [3, 4] * 11 + [3]


def check_thresholds():
    iv.dps = 60
    for c, (min_value, max_value) in [(F(1, 5), ("8.88185250", "8.88185251")), (F(1, 4), ("8.99363685", "8.99363686"))]:
        *_, s = curve(c)
        b = 5 + iv.sqrt(9 + 16 * s)
        assert iv.mpf(min_value).b < b.a and b.b < iv.mpf(max_value).a, c
    # At kappa = 89/10: S(1/5) < p(89/10) < S(1/4), so two eigenvalues suffice at c = 1/5, four are needed at 1/4.
    factor = p(F(89, 10))
    assert factor == F(621, 1600)
    assert bisection(F(1, 5))[1] < factor < bisection(F(1, 4))[0]
    cost = 9 * iv.log(10) / (-2 * iv.log(interval(F(7, 16))))
    assert iv.mpf("12.53405284").b < cost.a and cost.b < iv.mpf("12.53405285").a


def main():
    if not __debug__:
        raise RuntimeError("Run without -O: the checks use assert.")
    check_identity()
    for c in (F(1, 5), F(6, 25), F(1, 4)):
        for y in (F(17, 2), F(89, 10), F(899, 100), F(9)):
            check_pair(y, c)
    check_thresholds()
    print("Classification of the alternations for every kappa: identities, thresholds b_q at c = 1/5 and 1/4, "
          "change of regime at kappa = 8.9 and 12 runs of T in fractions for 24 iterations; "
          "at kappa >= 9 the pair {1, 9} costs 12.53405 per decade at w = 1.")


if __name__ == "__main__":
    main()
