"""Searches with a linear program (SciPy) for the coefficients of the polynomial certificate of Corollary 14 and
verifies it with exact/searches/verify_interval.py.

Quadratics with spectrum in [1, 7], 1/9 <= c <= 1/8, levels 0, 1, 2 (step 1/4 is always admissible). Unknowns:
three Bernstein coefficients for each of the three potentials v_p = b_p + u_p, and the multipliers of the weaker tests
(acceptance at c = 1/9, rejection of the previous level at c = 1/8), for the nine pairs of levels. The program asks
that the Bernstein coefficients of every residual q^(1+m) v_p - b_p v_j + ..., on twelve subintervals, be at least
1e-4, minimizing the sum of the unknowns; the result is then rounded to denominators 10^10 (near lambda = 7 the
tests multiplied by b_0 have coefficients of order 10^3, and a coarser rounding uses up the margin). Different
solutions prove the same factor q = 423/500. The stored certificate has denominators at most 1000.

Usage, from the repository root:  python exact/searches/generate_interval.py output.json
"""
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
from fractions import Fraction as F
from itertools import product
from math import comb
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

L, C_MIN, C_MAX, Q, CELLS = 7, F(1, 9), F(1, 8), F(423, 500), 12
LEVELS = range(3)


def trials(p, j):
    return 1 + abs(j - p) + int(0 < j <= p)


def b(p, lam):
    return (1 - lam / 2 ** p) ** 2


def test(j, lam):
    t = 1 / 2 ** j
    constraints = [lam * (t * lam - 2 * (1 - float(C_MIN)))]
    if j > 0:
        constraints.append(lam * (2 * (1 - float(C_MAX)) - 2 * t * lam))
    return constraints


def rational(x, den=10 ** 10):
    return str(F(round(x * den), den))


def generate():
    pairs = list(product(LEVELS, repeat=2))
    upcoming, columns = 9, {}
    for p, j in pairs:
        end = upcoming + 2 + int(p > 0) + int(j > 0)
        columns[p, j] = slice(upcoming, end)
        upcoming = end
    nodes = np.linspace(0, 1, 5)
    change_of_basis = np.array([[comb(4, i) * x ** i * (1 - x) ** (4 - i) for i in range(5)] for x in nodes])
    matrix, terms = [], []
    for p, j in pairs:
        rho = float(Q ** (1 + trials(p, j)))
        for cell in range(CELLS):
            vals = np.zeros((5, 1 + upcoming))
            for ind, t in enumerate(nodes):
                z = (cell + t) / CELLS
                lam = 1 + (L - 1) * z
                base = np.array([(1 - z) ** 2, 2 * z * (1 - z), z ** 2])
                bp = b(p, lam)
                vals[ind, 0] = bp * (rho - b(j, lam))
                v = vals[ind, 1:]
                v[3 * p:3 * p + 3] += rho * base
                v[3 * j:3 * j + 3] -= bp * base
                v[columns[p, j]] = test(p, lam) + [bp * y for y in test(j, lam)]
            coeff = np.linalg.solve(change_of_basis, vals)
            matrix.extend(-coeff[:, 1:])
            terms.extend(coeff[:, 0] - 1e-4)
    outcome = linprog(np.ones(upcoming), A_ub=matrix, b_ub=terms, bounds=(0, None), method="highs")
    if not outcome.success:
        raise RuntimeError(outcome.message)
    x = outcome.x
    return {"L": str(L), "c_min": str(C_MIN), "c_max": str(C_MAX), "q": str(Q), "cells": CELLS,
            "potentials": [[rational(v) for v in x[3 * p:3 * p + 3]] for p in LEVELS],
            "multipliers": {f"{p}{j}": [rational(v) for v in x[columns[p, j]]] for p, j in pairs}}


if __name__ == "__main__":
    output = Path(sys.argv[1])
    txt = json.dumps(generate(), indent=1) + "\n"
    # The file is verified in a temporary folder and replaces the destination only after success.
    with TemporaryDirectory(dir=output.resolve().parent) as folder:
        candidate = Path(folder) / output.name
        candidate.write_text(txt)
        subprocess.run([sys.executable, str(Path(__file__).with_name("verify_interval.py")), str(candidate)],
                       check=True)
        candidate.replace(output)
