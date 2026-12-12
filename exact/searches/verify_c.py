"""Propositions 15 and 16 of the paper: the search T as the Armijo parameter c varies (beta = 1/2, t0 = 1/mu).

- Proposition 15: for 6999/1000 <= kappa <= 7, 1/10 <= c <= 1/4 and 0 < w <= 6/5, D_T > (1 + 1/5000) D_Q. Six pieces
  in c. On five pieces the proof uses a self-similar restart witness valid on the whole piece (strict rejections at the
  smallest c, acceptances at the largest c; levels 0 and 2 below c = 17/90, 1 and 3 above), verified with
  exact/verify_witness.py, and two spectral certificates on quadratics, at w = 0 and w = 6/5, with the
  acceptance tests at the smallest c and the rejection tests at the largest c. On [1/9, 1/8] it uses the certificate
  at w = 1 of Corollary 14 and the count of trials.
- Proposition 16: at kappa = 7, for 1/6 <= c <= 1/5 and every w >= 1, D_Q(w) = (2 + w) c0 (two spectral
  certificates and the quadratic diag(1, 7) with gradient (1, 1)); for 6/25 <= c <= 1/4, D_Q(1) > 3 c0 (alternating
  quadratic with k = 65/14).
The residuals of the certificates are checked with Sturm sequences and with Bernstein coefficients.
It needs the standard library and SymPy.
Usage, from the repository root:  python exact/searches/verify_c.py [file]   (default quadratics_T_c.json)
"""
import json
import sys
import tempfile
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import sympy as sp

FOLDER = Path(__file__).resolve().parent
EXACT = FOLDER.parent
sys.path.insert(0, str(EXACT))
sys.path.insert(0, str(EXACT / "searches"))
from verify_interval import main as verify_corollary_14
from verify_quadratics import bernstein
from verify_quadratics_sturm import lam, nonnegative
from verify_witness import main as verify_witness

W = F(6, 5)
R = F(9, 16)


def trials(p, j):
    return 1 + abs(j - p) + int(0 < j <= p)


def spectral_certificate(d, c_min, c_max, price, period, scale):
    """scale=None stands for the line (2+w)c0. price=None bounds the number of gradients."""
    L = F(d["L"])
    assert L == 7 and (F(d["c_min"]), F(d["c_max"])) == (c_min, c_max)
    declared_price = None if d["w"] == "inf" else F(d["w"])
    assert declared_price == price
    cells = d["cells"]
    assert isinstance(cells, int) and cells > 0
    jmax = 0
    while F(1, 2 ** jmax) > 2 * (1 - c_max) / L:
        jmax += 1
    levels = range(jmax + 1)
    pairs = list(product(levels, repeat=2))
    factors = {int(m): F(v) for m, v in d["factors"].items()}
    assert set(factors) == {trials(p, j) for p, j in pairs}
    for m, v in factors.items():
        assert 0 < v < 1
        if price is None:
            assert scale is None and v <= R
        else:
            a, b = price.numerator, price.denominator
            if scale is None:
                assert v ** (2 * b + a) <= R ** (m * b + a)
            else:
                assert v ** (period * b + 2 * a) <= (scale ** 2) ** (m * b + a)

    coeff = [list(map(F, row)) for row in d["potentials"]]
    assert len(coeff) == len(levels) and all(len(r) == 3 and min(r) >= 0 for r in coeff)
    assert set(d["multipliers"]) == {f"{p}{j}" for p, j in pairs}

    def b_p(p, x):
        return (1 - F(1, 2 ** p) * x) ** 2

    def v_p(p, x):
        z = (x - 1) / (L - 1)
        u, v, t = coeff[p]
        return b_p(p, x) + u * (1 - z) ** 2 + 2 * v * z * (1 - z) + t * z ** 2

    def test(j, x):
        t = F(1, 2 ** j)
        constraints = [x * (t * x - 2 * (1 - c_min))]
        if j:
            constraints.append(x * (2 * (1 - c_max) - 2 * t * x))
        return constraints

    for p, j in pairs:
        m = trials(p, j)
        weights = list(map(F, d["multipliers"][f"{p}{j}"]))
        assert len(weights) == 2 + int(p > 0) + int(j > 0) and min(weights) >= 0

        def residual(x):
            bp = b_p(p, x)
            constraints = test(p, x) + [bp * t for t in test(j, x)]
            return factors[m] * v_p(p, x) - bp * v_p(j, x) + sum(a * b for a, b in zip(weights, constraints))

        pol = sp.Poly(residual(lam), lam)
        assert pol.degree() <= 4 and nonnegative(pol, 1, 7), (p, j, "Sturm")
        for i in range(cells):
            vals = [residual(1 + (L - 1) * F(4 * i + k, 4 * cells)) for k in range(5)]
            assert min(bernstein(vals)) >= 0, (p, j, i, "Bernstein")
    return len(pairs), 5 * cells * len(pairs)


def main(route=FOLDER / "quadratics_T_c.json"):
    if not __debug__:
        raise RuntimeError("Run without -O: the rational checks use assert.")
    data = json.loads(Path(route).read_text())
    L_min = F(data["L_min"])
    assert F(27, 4) <= L_min <= F(6999, 1000), "The certificate must cover kappa = 6999/1000."
    endpoints = list(map(F, ["1/10", "5/48", "1/9", "1/8", "17/90", "7/32", "1/4"]))
    pieces = data["pieces"]
    assert len(pieces) == len(endpoints) - 1
    residuals = coefficients = 0
    with tempfile.TemporaryDirectory() as folder:
        for i, t in enumerate(pieces):
            c_min, c_max = map(F, t["c_interval"])
            assert (c_min, c_max) == (endpoints[i], endpoints[i + 1])
            if "corollary" in t:
                assert t["corollary"] == 14 and (c_min, c_max) == (F(1, 9), F(1, 8))
                verify_corollary_14()
                # The separation of that corollary exceeds 0.5% at the endpoints w=1,6/5.
                rho, q = F(53, 100) ** 2, F(423, 500)
                assert rho ** 201 > q ** 1600 and rho ** (11 * 201) > q ** (84 * 200)
                continue
            tr = t["witness"]
            assert list(map(F, tr["c_interval"])) == [c_min, c_max]
            assert F(tr["mu"]) == 1 and F(tr["L"]) <= L_min
            cycle = [[int(v) for v in it.split(",")] for it in tr["cycle"].split("|")]
            assert len(cycle) == 2 and all(it == list(range(it[-1] + 1)) for it in cycle)
            p, j = (it[-1] for it in cycle)
            period = trials(p, j) + trials(j, p)
            s = F(tr["s"])
            scale = F(t["upper_bound_scale"])
            assert 0 < scale < s < 1 and s ** 2 == F(tr["rho"])
            assert scale ** 5000 < s ** 5001  # Ratio between the costs greater than 1 + 1/5000.
            wit_file = Path(folder) / f"piece_{i + 1}.json"
            wit_file.write_text(json.dumps(tr))
            verify_witness(wit_file)
            assert len(t["certificates"]) == 2
            for w, cert in zip([F(0), W], t["certificates"]):
                n, k = spectral_certificate(cert, c_min, c_max, w, period, scale)
                residuals += n
                coefficients += k
    exact_ones = data["exact_quadratic_cost"]
    assert len(exact_ones) == 2
    for w, cert in zip([F(1), None], exact_ones):
        n, k = spectral_certificate(cert, F(1, 6), F(1, 5), w, 2, None)
        residuals += n
        coefficients += k
    # diag(1,7) with initial gradient (1,1) keeps the quotient 4.
    assert 4 * (1 - F(1, 6)) < 4 <= 8 * (1 - F(1, 5))
    assert (1 - F(1, 4)) ** 2 == (1 - F(7, 4)) ** 2 == R
    # Another quadratic exceeds this line at w=1 for 6/25 <= c <= 1/4.
    k = F(65, 14)
    a = 6 * (k - 1) / (1 + k ** 2)
    u, v = 2 - a, 2 + k * a
    z = (3 - u) / (v - 3)
    assert 1 < u < v < 7 and z > 0
    assert (u + v * z) / (1 + z) == 3
    assert 2 * (1 - F(6, 25)) < 3 <= 4 * (1 - F(1, 4))
    assert ((1 - v / 2) / (1 - u / 2)) ** 2 == k ** 2
    average = (u + v * k ** 2 * z) / (1 + k ** 2 * z)
    assert 8 * (1 - F(6, 25)) < average <= 16 * (1 - F(1, 4))
    s = (1 - u / 2) * (1 - u / 8)
    assert s == -(1 - v / 2) * (1 - v / 8) and s > F(27, 64)
    assert trials(1, 3) + trials(3, 1) + 2 == 9
    print(f"{residuals} new residuals verified with Sturm and {coefficients} Bernstein coefficients.")
    print(f"D_T > (1 + 1/5000) D_Q for {L_min} <= kappa <= 7, 1/10 <= c <= 1/4 and 0 < w <= 6/5.")
    print("At kappa=7, D_Q=(2+w)c0 for 1/6 <= c <= 1/5 and w >= 1.")
    print("At kappa=7 and w=1, D_Q > 3c0 for 6/25 <= c <= 1/4.")


if __name__ == "__main__":
    main(*sys.argv[1:])
