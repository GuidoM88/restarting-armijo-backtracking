"""Propositions 16 and 17 of the paper: exact quadratic cost of T up to c = 9/40 and threshold of the alternation of
steps 1/2 and 1/8 (kappa = 7, beta = 1/2, t0 = 1/mu).

- Proposition 16(i) on [1/5, 9/40]: five spectral certificates at w = 1, with rho_m^3 <= (9/16)^(m+1), on the pieces
  with endpoints 1/5, 21/100, 11/50, 223/1000, 224/1000, 9/40, and a certificate on the number of gradients,
  rho_m <= 9/16, on the whole of [1/5, 9/40]. With the two of quadratics_T_c.json on [1/6, 1/5] they give
  D_Q(w) = (2 + w) c0 for 1/6 <= c <= 9/40 and every w >= 1. The residuals are checked with Sturm sequences and
  with Bernstein coefficients (spectral_certificate of verify_c.py).
- Proposition 17: the polynomial identities of the proof, the growth of P(q, z) in the region used, the
  rational bounds on the threshold c_alt = 0.2376853851668... and the example at c = 119/500 with k = 65/14.
It needs the standard library and SymPy.
Usage, from the repository root:  python exact/searches/verify_c_extended.py [file]   (default quadratics_T_c_extended.json)
"""
import json
import sys
from fractions import Fraction as F
from pathlib import Path

import sympy as sp

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER))
from verify_c import spectral_certificate  # noqa: E402

ENDPOINTS = tuple(map(F, ("1/5", "21/100", "11/50", "223/1000", "224/1000", "9/40")))
BASE = F(9, 16)


def certificates(data):
    """The six spectral certificates; returns the number of residuals and of Bernstein coefficients."""
    unit = data["unit_cost"]
    assert set(data) == {"unit_cost", "gradient_count"} and len(unit) == len(ENDPOINTS) - 1
    results = [spectral_certificate(cert, left, right, F(1), 2, None)
               for left, right, cert in zip(ENDPOINTS, ENDPOINTS[1:], unit)]
    results.append(spectral_certificate(data["gradient_count"], ENDPOINTS[0], ENDPOINTS[-1], None, 2, None))
    residuals, coefficients = map(sum, zip(*results))
    assert (residuals, coefficients) == (96, 5760)
    return residuals, coefficients


def polynomial(q, z):
    return q ** 2 - 6 * q + 8 + (9 * q - 30) * z + 36 * z ** 2


def threshold():
    """Rational identities and inequalities of Proposition 17."""
    k, q, c, x = sp.symbols("k q c x")
    a = 6 * (k - 1) / (1 + k ** 2)
    u, v = 2 - a, 2 + k * a
    period = (1 - x / 2) * (1 - x / 8)
    s = period.subs(x, u)
    assert sp.cancel(s + period.subs(x, v)) == 0                       # p(v) = -p(u)
    assert sp.cancel(period - ((x - 5) ** 2 - 9) / 16) == 0
    assert sp.cancel(s - sp.Rational(27, 64) + 9 * (k ** 2 - 4 * k - 3) * (3 * k ** 2 - 4 * k - 1)
                     / (64 * (1 + k ** 2) ** 2)) == 0
    sgn = (v - 2 * q) * k ** 2 * (q - u) + (u - 2 * q) * (v - q)
    assert sp.cancel(sgn + 2 * (k ** 2 - 1) * polynomial(q, k / (1 + k ** 2))) == 0
    k_limit = 2 + sp.sqrt(7)
    assert sp.simplify(k_limit / (1 + k_limit ** 2) - (sp.sqrt(7) - 1) / 8) == 0
    # The quadratic on the axis 4(1 - c): (1 - 2c)^2 > 9/16 exactly for c < 1/8 in the range 0 < c <= 1/4.
    assert sp.expand((1 - 2 * c) ** 2 - sp.Rational(9, 16) - (1 - 8 * c) * (7 - 8 * c) / 16) == 0

    # P increases in q and in z for q >= 3 and z >= 1/5: derivatives 2q - 6 + 9z >= 9/5 and 9q - 30 + 72z >= 57/5.
    assert 2 * 3 - 6 + 9 * F(1, 5) > 0 and 9 * 3 - 30 + 72 * F(1, 5) > 0
    # Rational bounds on sqrt(7), hence on z* = (sqrt(7) - 1)/8, and on the threshold c_alt.
    low = F(2645751311064590, 10 ** 15)
    high = low + F(1, 10 ** 15)
    assert low ** 2 < 7 < high ** 2
    z_min, z_max = (low - 1) / 8, (high - 1) / 8
    assert z_min > F(1, 5)
    c_min = F(23768538516, 10 ** 11)
    c_max = c_min + F(1, 10 ** 11)
    assert 3 <= 4 * (1 - c_max) < 4 * (1 - c_min) <= F(16, 5)
    assert polynomial(4 * (1 - c_min), z_min) > 0    # q > q*: c_min < c_alt
    assert polynomial(4 * (1 - c_max), z_max) < 0    # q < q*: c_max > c_alt
    assert F(9, 40) < c_min and c_max < F(6, 25)

    # Example above the threshold: c = 119/500, k = 65/14, first quotient equal to q = 4(1 - c).
    k = F(65, 14)
    a = 6 * (k - 1) / (1 + k * k)
    u, v = 2 - a, 2 + k * a
    q = 4 * (1 - F(119, 500))
    z = (q - u) / (v - q)                          # ratio between the weights of the gradient on v and on u
    assert 1 <= u < q < v <= 7
    assert (u + v * z) / (1 + z) == q
    assert 2 * q < (u + v * k * k * z) / (1 + k * k * z) <= 4 * q
    s = (1 - u / 2) * (1 - u / 8)
    assert s == -(1 - v / 2) * (1 - v / 8) and s > F(27, 64)
    assert (1 - F(1, 4)) ** 2 == (1 - F(7, 4)) ** 2 == BASE
    return c_min, c_max


def main(route=FOLDER / "quadratics_T_c_extended.json"):
    if not __debug__:
        raise RuntimeError("Run without -O: the rational checks use assert.")
    residuals, coefficients = certificates(json.loads(Path(route).read_text()))
    c_min, c_max = threshold()
    print(f"{residuals} residuals verified with Sturm and {coefficients} Bernstein coefficients.")
    print("At kappa=7, D_Q=(2+w)c0 for 1/5 <= c <= 9/40 and w >= 1 (with quadratics_T_c.json, for 1/6 <= c <= 9/40).")
    print(f"Threshold of the alternation 1/2, 1/8: {float(c_min):.11f} < c_alt < {float(c_max):.11f}.")


if __name__ == "__main__":
    main(*sys.argv[1:])
