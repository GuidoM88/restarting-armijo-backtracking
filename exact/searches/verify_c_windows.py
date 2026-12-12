"""Propositions 16 and 17 of the paper beyond c = 9/40 (kappa = 7, beta = 1/2, t0 = 1/mu): certificates with windows of
three levels, short periods and the formula of the alternation. Check with Bernstein coefficients; the second
check, with Sturm sequences, is verify_c_windows_sturm.py.

- Proposition 16(i) on [9/40, 2971/12500]: seven certificates at w = 1, on the pieces with endpoints 9/40, 47/200,
  237/1000, 19/80, 297/1250, 4753/20000, 23767/100000 and 2971/12500. For every triple s of consecutive levels the
  potential is V_s = B_s + u_s, with B_s the product of the factors b_j = (1 - 2^-j x)^2 along s and u_s of degree at
  most 6 with nonnegative Bernstein coefficients on [1, 7]; for every quadruple (i, j, k, l) the residual
  rho_m V_(i,j,k) - b_i V_(j,k,l) + sum of the multiplied tests, with m = m(k, l) and rho_m^3 <= (9/16)^(m + 1), is
  nonnegative on [1, 7]. For (2, 2, 2, 2) the residual is (x - 1)(7 - x) V_(2,2,2) / 16. The tests: acceptances at
  the left endpoint, rejections at the right endpoint. A certificate on the number of gradients (factors <= 9/16,
  with spectral_certificate of verify_c.py, Sturm and Bernstein) covers [9/40, 119/500].
- Open problems: for 9/40 <= c <= 119/500 and for each of the 88 primitive words of length 1 to 4 on the
  levels 0..3, up to rotation, other than (2) and (1, 3), a rotation repeated once or twice has a
  certificate eta - B_S + sum of the multiplied tests >= 0 with eta^3 <= (9/16)^(cost): no run that becomes
  periodic with that period costs more than 3 c0 per decade.
- Proposition 17(i): the interval (40/9, 11/2) for k_q, the monotonicity facts used in the proof, the identities and
  the example of a cheaper alternation at c = 1/4 (k = 5).
It needs the standard library and SymPy.
Usage, from the repository root:  python exact/searches/verify_c_windows.py [file]   (default quadratics_T_c_windows.json)
"""
import json
import sys
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import comb, lcm
from pathlib import Path

import sympy as sp
from sympy import Poly, QQ, Rational, symbols

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER))
from verify_c import spectral_certificate  # noqa: E402

LEVELS = range(4)
R = F(9, 16)
C_MIN, C_MAX = F(9, 40), F(119, 500)
END = F(2971, 12500)
ENDPOINTS = tuple(map(F, ("9/40", "47/200", "237/1000", "19/80", "297/1250", "4753/20000", "23767/100000",
                          "2971/12500")))
X = Poly(symbols("x"), symbols("x"), domain=QQ)
ONE = X ** 0
ZERO = ONE - ONE
B = [(ONE - X * Rational(1, 2 ** j)) ** 2 for j in LEVELS]


def trials(p, j):
    return 1 + abs(j - p) + int(0 < j <= p)


def period_cost(word):
    """Cost at w = 1 of a period in the steady state: for each step one gradient and the trials from the previous level."""
    return sum(1 + trials(word[i - 1], j) for i, j in enumerate(word))


def rotations(word):
    return [word[i:] + word[:i] for i in range(len(word))]


def primitive(n):
    for p in product(LEVELS, repeat=n):
        if p != min(rotations(p)):
            continue
        if all(n % t or p != p[:t] * (n // t) for t in range(1, n)):
            yield p


def code(word):
    return "".join(str(j) for j in word)


@lru_cache(None)
def product_value(word):
    if not word:
        return ONE
    return product_value(word[:-1]) * B[word[-1]]


@lru_cache(None)
def constraints(word, a, b):
    """Polynomials with integral <= 0 for all the histories of the closed piece [a, b]: acceptance at every step,
    rejection of the previous level for the positive levels."""
    prefix = ONE
    results = []
    for j in word:
        t = Rational(1, 2 ** j)
        results.append(prefix * X * (t * X - 2 * Rational(1 - a) * ONE))
        if j:
            results.append(prefix * X * (2 * Rational(1 - b) * ONE - 2 * t * X))
        prefix *= B[j]
    return results


@lru_cache(None)
def bernstein_rows(deg, cells):
    """From monomials to Bernstein coefficients on equal cells of [1, 7], each row for a positive denominator."""
    step = F(6, cells)
    rows = []
    for i in range(cells):
        a = 1 + i * step
        for k in range(deg + 1):
            row = [sum(comb(j, h) * a ** (j - h) * step ** h * F(comb(k, h), comb(deg, h))
                       for h in range(min(j, k) + 1)) for j in range(deg + 1)]
            den = lcm(*(v.denominator for v in row))
            rows.append(tuple(int(v * den) for v in row))
    return rows


def is_positive(p, deg, cells):
    assert p.degree() <= deg
    _, integer = p.clear_denoms(convert=True)
    coef = [int(integer.nth(i)) for i in range(deg + 1)]
    for row in bernstein_rows(deg, cells):
        assert sum(u * v for u, v in zip(row, coef)) >= 0, "Negative residual in the Bernstein basis"
    return (deg + 1) * cells


def combination(multipliers, test):
    weights = list(map(F, multipliers))
    assert len(weights) == len(test) and min(weights) >= 0
    return sum((p * Rational(m) for p, m in zip(test, weights) if m), ZERO)


def verify_periods(data):
    expected_primitives = [p for n in range(1, 5) for p in primitive(n)]
    assert [len(list(primitive(n))) for n in range(1, 5)] == [4, 6, 20, 60]
    assert set(data) == {code(p) for p in expected_primitives if p not in [(2,), (1, 3)]}
    assert R * ONE - B[2] == (X - ONE) * (7 * ONE - X) * Rational(1, 16)
    tally = 0
    for word in expected_primitives:
        if word in [(2,), (1, 3)]:
            continue
        d = data[code(word)]
        ordering, h = tuple(d["rotation"]), d["repetitions"]
        assert ordering in rotations(word) and isinstance(h, int) and 1 <= h <= 2
        eta = F(d["eta"])
        assert 0 < eta < 1 and eta ** 3 <= R ** (h * period_cost(word))
        block = ordering * h
        residual = eta * ONE - product_value(block) + combination(d["weights"], constraints(block, C_MIN, C_MAX))
        tally += is_positive(residual, 2 * len(block), 12)
    return len(data), tally


@lru_cache(None)
def potential_basis(deg):
    z = (X - ONE) * Rational(1, 6)
    return [comb(deg, i) * z ** i * (ONE - z) ** (deg - i) for i in range(deg + 1)]


def verify_window(d):
    a, b = map(F, (d["lo"], d["hi"]))
    h, deg, cells = d["win"], d["degree"], d["cells"]
    assert d["w"] == "1" and h == 3 and 1 <= deg <= 10 and 1 <= cells <= 64
    states = list(product(LEVELS, repeat=h))
    assert set(d["u"]) == {code(p) for p in states}
    assert set(d["factor"]) == {str(trials(p, j)) for p, j in product(LEVELS, repeat=2)}
    factors = {int(m): F(v) for m, v in d["factor"].items()}
    assert all(0 < v < 1 and v ** 3 <= R ** (m + 1) for m, v in factors.items())
    assert factors[2] == R
    base = potential_basis(deg)
    potentials = {}
    for p in states:
        u = list(map(F, d["u"][code(p)]))
        assert len(u) == deg + 1 and min(u) >= 0
        potentials[p] = product_value(p) + sum((pol * Rational(v) for pol, v in zip(base, u) if v), ZERO)
    histories = list(product(LEVELS, repeat=h + 1))
    special = (2,) * (h + 1)
    assert set(d["mult"]) == {code(p) for p in histories if p != special}
    tally = 0
    for p in histories:
        m = trials(p[-2], p[-1])
        pol = potentials[p[:-1]] * Rational(factors[m]) - B[p[0]] * potentials[p[1:]]
        if p == special:
            assert pol == (X - ONE) * (7 * ONE - X) * potentials[p[:-1]] * Rational(1, 16)
            continue
        pol += combination(d["mult"][code(p)], constraints(p, a, b))
        tally += is_positive(pol, max(2 * (h + 1), deg + 2), cells)
    return len(histories), tally


def polynomial(q, z):
    return q * q - 6 * q + 8 + (9 * q - 30) * z + 36 * z * z


def params(k):
    a = 6 * (k - 1) / (1 + k * k)
    return 2 - a, 2 + k * a, a * (6 + a) / 16


def verify_formula():
    """Rational facts and identities of the proof of Proposition 17(i)."""
    k0, k1 = F(40, 9), F(11, 2)
    z0, z1 = k0 / (1 + k0 * k0), k1 / (1 + k1 * k1)
    # P increases in q and z for q >= 3 and z >= 1/6; k_q lies in (40/9, 11/2) for every q in [3, 16/5].
    assert 2 * 3 - 6 + 9 * F(1, 6) > 0 and 9 * 3 - 30 + 72 * F(1, 6) > 0
    assert z1 > F(1, 6) and z0 > z1
    assert polynomial(3, z0) > 0 and polynomial(F(16, 5), z1) < 0
    # On [40/9, 11/2]: a(k) < 1 (u > 1), v < 7, s(11/2) > 9/25, roots of p = -s above 16/5, 3k^2 - 4k - 1 > 0.
    assert (k0 - 1) ** 2 > 2                                           # k0 > 1 + sqrt(2): a and s decrease
    assert params(k0)[0] > 1 and params(k1)[1] < 7
    assert params(k1)[2] > F(9, 25) and 9 - 16 * F(9, 25) == (5 - F(16, 5)) ** 2   # s > 9/25: roots > 16/5
    assert 3 * k0 ** 2 - 4 * k0 - 1 > 0 and 6 * k0 - 4 > 0
    # k_* = 2 + sqrt(7) lies in (40/9, 11/2).
    assert F(26457, 10000) ** 2 < 7 < F(26458, 10000) ** 2 and k0 < 2 + F(26457, 10000) and 2 + F(26458, 10000) < k1
    # Identities: p(u) = s, p(v) = -s, sign of r' - 2q, root z_q, factorization of s(k) - 27/64.
    k, q, z = sp.symbols("k q z")
    u, v, s = params(k)
    p = lambda x: (1 - x / 2) * (1 - x / 8)  # noqa: E731
    assert sp.cancel(p(u) - s) == 0 and sp.cancel(p(v) + s) == 0
    expression = (v - 2 * q) * k * k * (q - u) + (u - 2 * q) * (v - q)
    assert sp.cancel(expression + 2 * (k * k - 1) * polynomial(q, k / (1 + k * k))) == 0
    assert sp.expand((72 * z + 9 * q - 30) ** 2 - ((9 * q - 30) ** 2 - 144 * (q * q - 6 * q + 8))
                     - 144 * polynomial(q, z)) == 0
    assert sp.cancel(s - sp.Rational(27, 64) + 9 * (k ** 2 - 4 * k - 3) * (3 * k ** 2 - 4 * k - 1)
                     / (64 * (1 + k ** 2) ** 2)) == 0
    assert sp.expand(polynomial(q, 0) - (q - 2) * (q - 4)) == 0
    # Cheaper alternation at c = 1/4 (q = 3) although c > c_alt: k = 5.
    u, v, s = params(F(5))
    weight = (3 - u) / (v - 3)
    assert (u, v, weight) == (F(14, 13), F(86, 13), F(25, 47))
    assert (u + v * weight) / (1 + weight) == 3
    assert (u + 25 * v * weight) / (1 + 25 * weight) == F(2267, 364) and 6 < F(2267, 364) <= 12
    assert s == F(135, 338) < F(27, 64)
    assert p(u) == -p(v) == s


def verify(data):
    verify_formula()
    words, coef_periods = verify_periods(data["periods"])
    n_histories = n_coef = 0
    left = C_MIN
    assert [F(d["lo"]) for d in data["windows"]] + [END] == list(ENDPOINTS)
    for d in data["windows"]:
        assert F(d["lo"]) == left and left < F(d["hi"]) <= C_MAX
        s, k = verify_window(d)
        n_histories += s
        n_coef += k
        left = F(d["hi"])
    assert left == F(data["endpoint"]) == END
    residuals, coef_gradients = spectral_certificate(data["gradients"], C_MIN, C_MAX, None, 2, None)
    assert (n_histories, n_coef, words, coef_periods, residuals, coef_gradients) == (1792, 146880, 88, 8808, 16, 960)
    return n_histories, n_coef, words, coef_periods, residuals, coef_gradients


def main(route=FOLDER / "quadratics_T_c_windows.json"):
    if not __debug__:
        raise RuntimeError("Run without -O: the rational checks use assert.")
    n_histories, n_coef, words, coef_periods, residuals, coef_gradients = verify(json.loads(Path(route).read_text()))
    print(f"Windows up to {END}: {n_histories} histories, {n_coef} Bernstein coefficients; gradients on "
          f"[{C_MIN}, {C_MAX}]: {residuals} residuals with Sturm and {coef_gradients} coefficients.")
    print(f"Periods 1 to 4: {words} certified words, {coef_periods} Bernstein coefficients.")
    print(f"At kappa=7, D_Q=(2+w)c0 for 9/40 <= c <= {END} and w >= 1; formula of the alternation: rational facts verified.")


if __name__ == "__main__":
    main(*sys.argv[1:])
