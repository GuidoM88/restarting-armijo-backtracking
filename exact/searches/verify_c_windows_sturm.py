"""Second, independent check of the certificates of quadratics_T_c_windows.json (Proposition 16 up to
c = 2971/12500 and short periods of the open problems): rebuilds the residuals with its own code, as SymPy
expressions in the variable lam, and checks that they are nonnegative on [1, 7] with nonnegative from
verify_quadratics_sturm.py (square-free part and Sturm sequences), without Bernstein bases.
The certificate on the number of gradients is already checked by spectral_certificate (Sturm and Bernstein) in
verify_c_windows.py. It needs the standard library and SymPy.
Usage, from the repository root:  python exact/searches/verify_c_windows_sturm.py [file]   (default quadratics_T_c_windows.json)
"""
import json
import sys
from fractions import Fraction as F
from itertools import product
from math import comb
from pathlib import Path

import sympy as sp

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER))
from verify_quadratics_sturm import nonnegative  # noqa: E402

x = sp.symbols("lam")
NINE16 = F(9, 16)
PIECES = ("9/40", "47/200", "237/1000", "19/80", "297/1250", "4753/20000", "23767/100000", "2971/12500")


def poles(e):
    return sp.Poly(e, x, domain=sp.QQ)


def rational(v):
    v = F(v)
    return sp.Rational(v.numerator, v.denominator)


def b(j):
    return poles((1 - x / 2 ** j) ** 2)


def trials_T(p, j):
    """Trials of T from level p to level j: p, then upwards up to the first rejection or downwards up to
    the first acceptance."""
    if j <= p:
        return 1 + (p - j) + (1 if j > 0 else 0)
    return 1 + (j - p)


def B(sequence):
    r = poles(1)
    for j in sequence:
        r = r * b(j)
    return r


def test(sequence, a, c):
    """For each step: acceptance with c = a and, if the level is positive, rejection of the previous one with c = c."""
    out = []
    for i, j in enumerate(sequence):
        before = B(sequence[:i])
        t = sp.Rational(1, 2 ** j)
        out.append(before * poles(x * (t * x - 2 * (1 - rational(a)))))
        if j > 0:
            out.append(before * poles(x * (2 * (1 - rational(c)) - 2 * t * x)))
    return out


def combine(weights, polynomials):
    assert len(weights) == len(polynomials)
    r = poles(0)
    for weight, p in zip(weights, polynomials):
        weight = F(weight)
        assert weight >= 0
        if weight:
            r = r + p * rational(weight)
    return r


def necklaces(n):
    seen_list = set()
    for word in product(range(4), repeat=n):
        canonical = min(word[i:] + word[:i] for i in range(n))
        if canonical in seen_list or any(n % d == 0 and word == word[:d] * (n // d) for d in range(1, n)):
            continue
        seen_list.add(canonical)
    return sorted(seen_list)


def cyclic_cost(word):
    return sum(1 + trials_T(word[i - 1], word[i]) for i in range(len(word)))


def windows(data):
    residuals = 0
    endpoints = [F(d["lo"]) for d in data["windows"]] + [F(data["windows"][-1]["hi"])]
    assert endpoints == [F(e) for e in PIECES] and F(data["endpoint"]) == endpoints[-1]
    for d, (a, c) in zip(data["windows"], zip(endpoints, endpoints[1:])):
        assert (F(d["lo"]), F(d["hi"])) == (a, c) and d["win"] == 3 and d["w"] == "1"
        g = d["degree"]
        rho = {int(k): F(v) for k, v in d["factor"].items()}
        assert set(rho) == {1, 2, 3, 4} and rho[2] == NINE16
        assert all(0 < r < 1 and r ** 3 <= NINE16 ** (m + 1) for m, r in rho.items())
        z = (x - 1) / 6
        base = [poles(comb(g, i) * z ** i * (1 - z) ** (g - i)) for i in range(g + 1)]
        V = {}
        for s in product(range(4), repeat=3):
            u = [F(v) for v in d["u"]["".join(map(str, s))]]
            assert len(u) == g + 1 and min(u) >= 0
            V[s] = B(s) + combine(u, base)
        for t in product(range(4), repeat=4):
            residual = V[t[:3]] * rational(rho[trials_T(t[2], t[3])]) - b(t[0]) * V[t[1:]]
            if t == (2, 2, 2, 2):
                assert residual == poles((x - 1) * (7 - x) / 16) * V[t[:3]] and nonnegative(V[t[:3]].as_expr(), 1, 7)
            else:
                residual = residual + combine(d["mult"]["".join(map(str, t))], test(t, a, c))
                assert nonnegative(residual.as_expr(), 1, 7), (d["lo"], t)
            residuals += 1
    return residuals


def periods(data):
    words = [p for n in range(1, 5) for p in necklaces(n)]
    assert [sum(len(p) == n for p in words) for n in range(1, 5)] == [4, 6, 20, 60]
    assert set(data["periods"]) == {"".join(map(str, p)) for p in words if p not in [(2,), (1, 3)]}
    blocks = 0
    for p in words:
        if p in [(2,), (1, 3)]:
            continue
        d = data["periods"]["".join(map(str, p))]
        rotation, repetitions = tuple(d["rotation"]), d["repetitions"]
        assert rotation in [p[i:] + p[:i] for i in range(len(p))] and repetitions in (1, 2)
        eta = F(d["eta"])
        assert 0 < eta < 1 and eta ** 3 <= NINE16 ** (repetitions * cyclic_cost(p))
        S = rotation * repetitions
        residual = poles(rational(eta)) - B(S) + combine(d["weights"], test(S, F(9, 40), F(119, 500)))
        assert nonnegative(residual.as_expr(), 1, 7), p
        blocks += 1
    return blocks


def main(route=FOLDER / "quadratics_T_c_windows.json"):
    if not __debug__:
        raise RuntimeError("Run without -O: the rational checks use assert.")
    data = json.loads(Path(route).read_text())
    residuals, blocks = windows(data), periods(data)
    assert (residuals, blocks) == (1792, 88)
    print(f"Sturm: {residuals} residuals of the windows up to {PIECES[-1]} and {blocks} periodic blocks nonnegative on [1, 7].")


if __name__ == "__main__":
    main(*sys.argv[1:])
