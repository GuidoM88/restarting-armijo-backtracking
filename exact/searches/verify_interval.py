"""Corollary 14 of the paper: T on quadratics against T on the general class for 27/4 <= kappa <= 7,
1/9 <= c <= 1/8 and 0 < w <= 6/5 (beta = 1/2, t0 = 1/mu).

- Polynomial certificate quadratics_T_interval.json: three potentials (step 1/4 is always admissible, so
  only levels 0, 1, 2) and the weakest tests of the interval (acceptances at c = 1/9, rejections at c = 1/8); the
  nine residuals are checked with Sturm sequences (verify_quadratics_sturm.nonnegative) and with the
  Bernstein coefficients on twelve subintervals.
- Witness witness_T_levels02_L27_4.json: steps 1 and 1/4 alternating, strict rejections at c = 1/9 and
  acceptances at c = 1/8, verified by exact/verify_witness.py; T makes 3 + 3 trials per period on it.
- Rational comparisons: rho > q^8 and rho^11 > q^84.
It needs Python and SymPy.
Usage, from the repository root:  python exact/searches/verify_interval.py
"""
import json
import sys
from itertools import product
from math import comb
from pathlib import Path

import sympy as sp

FOLDER = Path(__file__).resolve().parent
EXACT = FOLDER.parent
sys.path.insert(0, str(EXACT))
sys.path.insert(0, str(EXACT / "searches"))
from verify_witness import main as verify_witness
from verify_quadratics_sturm import lam, nonnegative

Q = sp.Rational
LEVELS = range(3)


def trials(p, j):
    return 1 + abs(j - p) + int(0 < j <= p)


def test_level(j, c_min, c_max):
    # For the outer envelope, the weakest tests among those for the admissible values of c are used.
    t = Q(1, 2 ** j)
    constraints = [lam * (t * lam - 2 * (1 - c_min))]
    if j > 0:
        constraints.append(lam * (2 * (1 - c_max) - 2 * t * lam))
    return constraints


def bernstein_coefficients(pol, a, b):
    # After lambda=a+(b-a)z the coefficient i in degree 4 is obtained
    # from the monomials z^k, which contribute binom(i,k)/binom(4,k).
    z = sp.Symbol("z")
    local = sp.Poly(pol.as_expr().subs(lam, a + (b - a) * z), z)
    return [sum(Q(comb(i, k), comb(4, k)) * local.nth(k) for k in range(i + 1))
            for i in range(5)]


def main(route=None):
    if not __debug__:
        raise RuntimeError("Run without -O: the rational checks use assert.")
    d = json.loads(Path(route or FOLDER / "quadratics_T_interval.json").read_text())
    L, c_min, c_max, q = map(Q, (d["L"], d["c_min"], d["c_max"], d["q"]))
    assert (L, c_min, c_max, q) == (7, Q(1, 9), Q(1, 8), Q(423, 500))
    assert Q(1, 4) <= 2 * (1 - c_max) / L
    cells = d["cells"]
    assert isinstance(cells, int) and cells > 0
    z = (lam - 1) / (L - 1)
    b = [(1 - lam / 2 ** j) ** 2 for j in LEVELS]
    table = [list(map(Q, row)) for row in d["potentials"]]
    assert len(table) == 3 and all(len(r) == 3 and min(r) >= 0 for r in table)
    potentials = [b[p] + x * (1 - z) ** 2 + 2 * y * z * (1 - z) + t * z ** 2
                  for p, (x, y, t) in enumerate(table)]
    min_value = None
    for p, j in product(LEVELS, repeat=2):
        constraints = test_level(p, c_min, c_max) + [b[p] * t for t in test_level(j, c_min, c_max)]
        weights = list(map(Q, d["multipliers"][f"{p}{j}"]))
        assert len(weights) == len(constraints) and min(weights) >= 0
        m = trials(p, j)
        assert 1 <= m <= 3
        pol = sp.Poly(q ** (1 + m) * potentials[p] - b[p] * potentials[j]
                      + sum(x * y for x, y in zip(weights, constraints)), lam)
        assert pol.degree() <= 4 and nonnegative(pol, 1, L), (p, j)
        for i in range(cells):
            a = 1 + (L - 1) * Q(i, cells)
            v = min(bernstein_coefficients(pol, a, a + (L - 1) / cells))
            assert v >= 0, (p, j, i)
            min_value = v if min_value is None else min(min_value, v)
    print(f"9 residuals (Sturm) and {9 * 5 * cells} Bernstein coefficients verified. Minimum {min_value}.")

    witness_file = FOLDER / "witness_T_levels02_L27_4.json"
    tr = json.loads(witness_file.read_text())
    assert (Q(tr["mu"]), Q(tr["L"]), tr["cycle"], Q(tr["s"])) == (1, Q(27, 4), "0|0,1,2", Q(53, 100))
    assert list(map(Q, tr["c_interval"])) == [c_min, c_max]
    rho = Q(tr["s"]) ** 2
    assert rho == Q(tr["rho"])
    verify_witness(witness_file)
    assert (trials(0, 2), trials(2, 0)) == (3, 3)
    assert rho > q ** 8 and rho ** 11 > q ** 84
    assert (1 - 2 * Q(1, 10)) ** 8 > Q(tr["s"]) ** 3
    print("Separation verified for 27/4 <= kappa <= 7, 1/9 <= c <= 1/8 and 0 < w <= 6/5.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
