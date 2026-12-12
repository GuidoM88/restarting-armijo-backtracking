"""Corollary 18 of the paper: alternation of the steps t0/2 and t0/8 of the search T on quadratics, with beta = 1/2,
t0 = 1/mu and 1/5 <= c <= 1/4 (units mu = t0 = 1, q = 4(1 - c), k_q, a_q, S(q) as in Proposition 17).

- Threshold on the condition number: an infinite alternation exists if and only if kappa > v_q = 2 + k_q a_q; at
  c = c_alt, k_q = 2 + sqrt 7, S = 27/64 and v_q = 13/2 exactly (symbolic identities). Rational example at c = 6/25
  with kappa = 13/2 (k = 37/8): the search T, simulated in fractions on the weights of the spectral measure starting
  from level 0 as in Algorithm 1, alternates levels 1 and 3 for 40 iterations, with 3 and 4 trials and the gap
  multiplied exactly by s^2 at every period; the ratio between the weights of v and of u is k^2 times the initial one
  after every step 1/2 and returns to the initial value after every step 1/8.
- Four eigenvalues: the facts used in the proof (|p| decreases on (5, 8), |p| <= 5/16 < 9/25 on [7, 8],
  2q < 13/2 < 7, derivatives of u(k) and v(k)).
- Crossing price w_alt = (7h - 2c0)/(c0 - 2h), h = ln 10 / ln(1/S^2): derivative 3 c0 / (c0 - 2h)^2 in h,
  s(11/2)^4 > (9/16)^7, w_alt = 1 at c_alt; in interval arithmetic v_q, the cost at w = 1 and w_alt at
  c = 1/5, 9/40, 2377/10000, 6/25 and 1/4; S(q) is also enclosed between two fractions less than 10^-40 apart, by
  rational bisection on the actual second quotient, without the polynomial P.
- Sentence after Proposition 17: at c = 2377/10000 the maximum of the alternation is 12.00638 < 12.01217 and the
  quadratic of Proposition 16(ii) (k = 65/14) accepts t0/4, because the second quotient 265709348/43683901 is below 2q.
It needs SymPy and mpmath. Usage, from the repository root:  python exact/searches/verify_alternation.py
"""
from fractions import Fraction as F

import sympy as sp
from mpmath import iv


def params(k):
    """u(k) = 2 - a(k), v(k) = 2 + k a(k), s(k) = a(k)(6 + a(k))/16, with a(k) = 6(k - 1)/(1 + k^2)."""
    a = 6 * (k - 1) / (1 + k * k)
    return 2 - a, 2 + k * a, a * (6 + a) / 16


def p(x):
    return (1 - x / 2) * (1 - x / 8)


def P(q, z):
    return q * q - 6 * q + 8 + (9 * q - 30) * z + 36 * z * z


def check_identity():
    k = sp.symbols("k", positive=True)
    t, h, c0 = sp.symbols("t h c0", real=True)
    u, v, s = params(k)
    assert sp.cancel(p(u) - s) == sp.cancel(p(v) + s) == 0
    assert sp.cancel(v.diff(k) - 6 * (k * k + 2 * k - 1) / (1 + k * k) ** 2) == 0
    assert sp.cancel(u.diff(k) - 6 * (k * k - 2 * k - 1) / (1 + k * k) ** 2) == 0
    assert sp.expand(sp.diff(-p(t), t) - (5 - t) / 8) == 0          # |p| = -p decreases on (5, 8)
    assert -p(F(7)) == F(5, 16) < F(9, 25) and p(F(8)) == 0          # |p| <= 5/16 on [7, 8]
    assert 2 * F(16, 5) < F(13, 2) < 7                                # 2q <= 32/5 < 13/2
    assert sp.cancel(sp.diff((7 * h - 2 * c0) / (c0 - 2 * h), h) - 3 * c0 / (c0 - 2 * h) ** 2) == 0
    assert params(F(11, 2))[2] ** 4 > F(9, 16) ** 7               # numerator of w_alt positive
    # At c = c_alt, k_q = k_* = 2 + sqrt 7: exact identities in Q(sqrt 7), after rationalizing the denominators.
    k_threshold = 2 + sp.sqrt(7)
    a = sp.radsimp(6 * (k_threshold - 1) / (1 + k_threshold ** 2))
    assert sp.expand(a - (3 * sp.sqrt(7) / 2 - 3)) == 0
    u, v, s = 2 - a, 2 + k_threshold * a, a * (6 + a) / 16
    assert sp.expand(u - (5 - 3 * sp.sqrt(7) / 2)) == 0
    assert sp.expand(v - sp.Rational(13, 2)) == 0 and sp.expand(s - sp.Rational(27, 64)) == 0
    assert sp.Rational(13, 2) == 5 + sp.sqrt(9 - 16 * sp.Rational(27, 64))  # v_q = 5 + sqrt(9 - 16 S(q))
    assert sp.expand(sp.radsimp(k_threshold / (1 + k_threshold ** 2)) - (sp.sqrt(7) - 1) / 8) == 0


def passes(lam, w, t, c):
    """Armijo test of step t on a quadratic, from the weights w_i = g_i^2: sum w_i (t lam_i / 2 - (1 - c)) <= 0."""
    return sum(wi * (t * li / 2 - (1 - c)) for li, wi in zip(lam, w)) <= 0


def step_T(lam, w, c, level):
    """One iteration of T from the previous level: it goes up while the test passes (up to level 0), otherwise it goes
    down to the first acceptance. Returns the accepted level, the trials and the weights of the new gradient."""
    trials, j = 1, level
    if passes(lam, w, F(1, 2 ** j), c):
        while j > 0:
            trials += 1
            if not passes(lam, w, F(1, 2 ** (j - 1)), c):
                break
            j -= 1
    else:
        while True:
            j, trials = j + 1, trials + 1
            if passes(lam, w, F(1, 2 ** j), c):
                break
    t = F(1, 2 ** j)
    return j, trials, [(1 - t * li) ** 2 * wi for li, wi in zip(lam, w)]


def check_examples():
    # Rational pair that alternates at kappa = 13/2 and c = 6/25; spectrum {1, u, v, 13/2}, zero weight at the endpoints.
    c, k = F(6, 25), F(37, 8)
    q = 4 * (1 - c)
    u, v, s = params(k)
    weight = (q - u) / (v - q)
    assert 1 < u < q < 2 * q < v < F(13, 2) and p(u) == -p(v) == s and P(q, k / (1 + k * k)) < 0
    assert (u + v * weight) / (1 + weight) == q and 2 * q < (u + k * k * v * weight) / (1 + k * k * weight) < 4 * q
    lam, weights = [F(1), u, v, F(13, 2)], [F(0), F(1), weight, F(0)]
    gap = lambda w: sum(wi / li for li, wi in zip(lam, w)) / 2
    gap0, level, levels, trials = gap(weights), 0, [], []
    for i in range(40):
        level, n, weights = step_T(lam, weights, c, level)
        levels.append(level)
        trials.append(n)
        ratio = weight * k**2 if i % 2 == 0 else weight
        assert weights[2] == ratio * weights[1]
        if i % 2 == 1:
            assert gap(weights) == gap0 * s ** (i + 1)
    assert levels == [1, 3] * 20 and trials == [2] + [3, 4] * 19 + [3]

    # The quadratic of Proposition 16(ii) (k = 65/14) at c = 2377/10000: step 1/4 passes.
    q = 4 * (1 - F(2377, 10000))
    u, v, _ = params(F(65, 14))
    weight = (3 - u) / (v - 3)
    r2 = (u + F(65, 14) ** 2 * v * weight) / (1 + F(65, 14) ** 2 * weight)
    assert r2 == F(265709348, 43683901) and 8 * (1 - F(6, 25)) < r2 < 2 * q
    return s


def interval(x):
    return iv.mpf(x.numerator) / x.denominator


def inner(x, min_value, max_value):
    assert iv.mpf(min_value).b < x.a and x.b < iv.mpf(max_value).a, (x, min_value, max_value)


def curve(c):
    """v_q, cost at w = 1 (9h) and crossing price at kappa = 7, from the closed form of S(q)."""
    q = 4 * (1 - interval(c))
    z = (30 - 9 * q + iv.sqrt((9 * q - 30) ** 2 - 144 * (q * q - 6 * q + 8))) / 72
    k = (1 + iv.sqrt(1 - 4 * z * z)) / (2 * z)
    _, v, s = params(k)
    h = iv.log(10) / (-2 * iv.log(s))
    c0 = iv.log(10) / iv.log(iv.mpf(16) / 9)
    return v, 9 * h, (7 * h - 2 * c0) / (c0 - 2 * h), s


def bisection(c):
    """Encloses S(q) between two fractions using the second quotient, strictly above 2q for k > k_q."""
    q = 4 * (1 - c)

    def second(k):
        u, v, _ = params(k)
        weight = (q - u) / (v - q)
        pu, pv = (1 - u / 2) ** 2, (1 - v / 2) ** 2
        return (u * pu + v * pv * weight) / (pu + pv * weight)

    low, high = F(40, 9), F(11, 2)
    assert second(low) < 2 * q < second(high)
    for _ in range(160):
        midpoint = (low + high) / 2
        low, high = (low, midpoint) if second(midpoint) > 2 * q else (midpoint, high)
    # s(k) is decreasing on the range. The order of the endpoints is reversed.
    return params(high)[2], params(low)[2]


def check_values():
    iv.dps = 60
    for c, v, cost, price in [
        (F(1, 5), ("6.71208094", "6.71208095"), ("10.68836208", "10.68836209"), ("0.19009925", "0.19009926")),
        (F(9, 40), ("6.57067174", "6.57067175"), ("11.56788635", "11.56788636"), ("0.69399028", "0.69399029")),
        (F(2377, 10000), ("6.49991899", "6.49991900"), ("12.00638499", "12.00638500"), ("1.00037546", "1.00037547")),
        (F(6, 25), ("6.48718287", "6.48718288"), ("12.08508608", "12.08508609"), ("1.06016614", "1.06016615")),
        (F(1, 4), ("6.43208403", "6.43208404"), ("12.42444505", "12.42444506"), ("1.33728428", "1.33728429")),
    ]:
        *vals, s = curve(c)
        for amount, endpoints in zip(vals, (v, cost, price)):
            inner(amount, *endpoints)
        s_min, s_max = bisection(c)
        assert 0 < s_max - s_min < F(1, 10**40)
        assert interval(s_min).b <= s.a and s.b <= interval(s_max).a, c
    c0 = iv.log(10) / iv.log(iv.mpf(16) / 9)
    inner(3 * c0, "12.00588416", "12.00588418")
    v_fifth, _, _, _ = curve(F(1, 5))
    _, trial_cost, _, _ = curve(F(2377, 10000))
    _, _, quarter_price, _ = curve(F(1, 4))
    assert v_fifth.b < iv.mpf("6.7121").a and trial_cost.b < iv.mpf("12.01217").a \
        and quarter_price.a > iv.mpf("1.33728").b


def main():
    if not __debug__:
        raise RuntimeError("Run without -O: the checks use assert.")
    check_identity()
    s = check_examples()
    check_values()
    print(f"Corollary 18: v_q = 13/2 at c_alt; at c = 6/25 and kappa = 13/2 T alternates 1/2 and 1/8 (k = 37/8, s = {s}); "
          "v_q, costs and crossing prices at 5 points (w_alt(1/4) > 1.33728), checked again by bisection.")


if __name__ == "__main__":
    main()
