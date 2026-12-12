"""Polynomial certificates for the search T on quadratics (Proposition 13 of the paper).

On a quadratic with spectrum in [1, L] the gap is the mass of the spectral measure of the error; a step at level p
multiplies it by b_p = (1 - 2^-p lambda)^2 and the Armijo tests are integrals of polynomials. Each certificate gives
four potentials v_p = b_p + u_p and, for each of the 16 pairs of levels (p, j), nonnegative multipliers such that
the residual rho_m v_p - b_p v_j + (combination of the tests) is >= 0 on [1, L]: its Bernstein coefficients on every
subinterval are rebuilt in rational arithmetic and must be >= 0. The script also checks the two quadratics that
give the lower bounds, the comparisons with the general class and, with exact/verify_witness.py, the witness AC
with L = 6999/1000.
The Python standard library suffices.
Usage, from the repository root:  python exact/searches/verify_quadratics.py [file]   (default quadratics_T.json)
"""
import json
import subprocess
import sys
import tempfile
from fractions import Fraction as F
from itertools import product
from math import comb
from pathlib import Path

LEVELS = range(4)
R = F(9, 16)
Q = F(104, 125)
Q_EIGHT = F(169, 200)
GENERAL_SCALE = F(947, 2000)


def trials_t(p, j):
    return 1 + abs(j - p) + int(0 < j <= p)


def b(p, lam):
    return (1 - lam/2**p)**2


def potential(p, lam, table, L):
    z = (lam - 1)/(L-1)
    a, d, e = table[p]
    return b(p, lam) + a*(1-z)**2 + 2*d*z*(1-z) + e*z**2


def test_armijo(j, lam):
    t = F(1, 2**j)
    test = [lam*(t*lam - F(3, 2))]
    if j > 0:
        test.append(lam*(F(3, 2) - 2*t*lam))
    return test


def residual(lam, p, j, rho, table, multipliers, L):
    bp = b(p, lam)
    constraints = test_armijo(p, lam) + [bp*v for v in test_armijo(j, lam)]
    return (rho*potential(p, lam, table, L) - bp*potential(j, lam, table, L)
            + sum(a*v for a, v in zip(multipliers, constraints)))


def bernstein(vals):
    """Rebuilds a polynomial of degree at most four from its values at 0,1/4,...,1."""
    # 36 times the inverse of the evaluation matrix in the Bernstein basis.
    matrix = ((36, 0, 0, 0, 0), (-39, 144, -108, 48, -9),
              (26, -128, 240, -128, 26), (-9, 48, -108, 144, -39),
              (0, 0, 0, 0, 36))
    coeff = [sum(k*v for k, v in zip(row, vals))/36 for row in matrix]
    # Verifies the polynomial identity at five distinct points with exact values.
    for i, amount in enumerate(vals):
        x = F(i, 4)
        assert sum(c*comb(4,j)*x**j*(1-x)**(4-j) for j,c in enumerate(coeff)) == amount
    return coeff


def verify_certificate(d):
    L, w, cells = F(d["L"]), F(d["w"]), d["cells"]
    assert (L, w) in ((7, 1), (7, F(3, 2)), (8, 1)) and isinstance(cells, int) and cells > 0
    assert F(1, 8) <= F(3, 2)/L  # Level 3 is always admissible.
    factors = list(map(F, d["factors_per_trial_count"]))
    assert len(factors) == 4 and all(0 < v < 1 for v in factors)
    for m, rho in enumerate(factors, 1):
        if w == 1:
            q = Q if L == 7 else Q_EIGHT
            assert rho == q**(m+1)
        else:
            assert rho**7 <= R**(2*m+3)
    pot = [list(map(F, row)) for row in d["potentials"]]
    assert len(pot) == 4 and all(len(row) == 3 and min(row) >= 0 for row in pot)
    assert set(d["multipliers"]) == {f"{p}{j}" for p,j in product(LEVELS, repeat=2)}
    for p,j in product(LEVELS, repeat=2):
        alpha = list(map(F, d["multipliers"][f"{p}{j}"]))
        assert len(alpha) == 2 + int(p > 0) + int(j > 0) and min(alpha) >= 0
        rho = factors[trials_t(p, j) - 1]
        for i in range(cells):
            xs = [1 + (L-1)*F(4*i+k, 4*cells) for k in range(5)]
            ys = [residual(x, p, j, rho, pot, alpha, L) for x in xs]
            assert min(bernstein(ys)) >= 0, (w, p, j, i)
    print(f"L={L}, w={w}: 4 potentials, 16 transitions, {80*cells} Bernstein coefficients verified.")


def verify_witnesses():
    # Orbit at level 2, two trials of T in the steady state, gap factor 9/16.
    average = (1 + 7*(F(7, 5))**2)/(1 + F(7, 5)**2)
    assert 3 < average <= 6 and b(2, F(1)) == b(2, F(7)) == R

    # Quadratic orbit at levels 1 and 3 on the diagonal (1,u,v,7) (Proposition 13, D_Q(1) >= 12.4244).
    k = F(1298, 291)
    a = 6*(k-1)/(1+k*k)
    u, v = 2-a, 2+k*a
    z = (3-u)/(v-3)
    assert 1 < u < v < 7 and z > 0
    assert (u+v*z)/(1+z) == 3
    assert ((1-v/2)/(1-u/2))**2 == k**2
    second = (u+v*k*k*z)/(1+k*k*z)
    assert second == F(42847699499732, 7141275176605) and 6 < second <= 7
    s = (1-u/2)*(1-u/8)
    assert s == -(1-v/2)*(1-v/8) and s == F(2719778666913, 6262154330450)
    rho = s*s
    assert (trials_t(1, 3), trials_t(3, 1)) == (3, 4)
    assert rho**10 > R**29               # Separation at price 4/3.
    general = GENERAL_SCALE**2
    assert general > Q**9               # Direct comparison at unit price.
    assert general > Q_EIGHT**9          # Uniform comparison on [6.999,8].
    assert general**4 > R**11 and general**7 > R**20  # Endpoints of the line on [0, 3/2].
    print("Quadratic orbits and comparisons between the two classes verified.")


def verify_interpolation():
    exact = Path(__file__).resolve().parents[1]
    d = json.loads((exact / "searches/witness_T_AC_L7.json").read_text())
    assert (F(d["mu"]), F(d["L"]), F(d["s"]), d["cycle"]) == (1, 7, GENERAL_SCALE, "0,1|0,1,2,3")
    d["L"] = "6999/1000"
    with tempfile.TemporaryDirectory() as folder:
        new = Path(folder) / "witness_AC.json"
        new.write_text(json.dumps(d))
        subprocess.run([sys.executable, str(exact / "verify_witness.py"), str(new)], check=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O: the rational checks use assert.")
    route = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("quadratics_T.json")
    data = json.loads(route.read_text())
    assert len(data) == 3 and {(F(d["L"]), F(d["w"])) for d in data} == {(7, 1), (7, F(3, 2)), (8, 1)}
    for certificate in data:
        verify_certificate(certificate)
    verify_witnesses()
    verify_interpolation()
    print("quadratics: three certificates, two quadratics and witness AC with L = 6999/1000 verified (Bernstein)")
