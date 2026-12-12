"""Searches for the coefficients of the three polynomial certificates on quadratics with SciPy (a linear program on
Bernstein coefficients) and verifies them in fractions. Different solutions of the linear program prove the same
factors.

Usage, from the repository root:  python exact/searches/generate_quadratics.py output.json
"""
import argparse
import json
from fractions import Fraction as F
from itertools import product
from math import comb
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from verify_quadratics import LEVELS, Q, Q_EIGHT, b, trials_t, test_armijo, verify_certificate


def rational(x):
    return str(F(round(x * 10**10), 10**10))


def generate(L, w, cells):
    pairs = list(product(LEVELS, repeat=2))
    q = Q if L == 7 else Q_EIGHT
    factors = ([q**(1+m) for m in range(1, 5)] if w == 1 else
               [F(663, 1000), F(9, 16), F(47723, 100000), F(5061, 12500)])
    # Unknowns 0..11: three coefficients for each of the four potentials.
    upcoming = 12
    columns = {}
    for p,j in pairs:
        end = upcoming + 2 + int(p > 0) + int(j > 0)
        columns[p,j] = slice(upcoming, end)
        upcoming = end
    nodes = np.linspace(0, 1, 5)
    change_of_basis = np.array([[comb(4,i)*x**i*(1-x)**(4-i) for i in range(5)] for x in nodes])
    matrix, rhs_terms = [], []
    for p,j in pairs:
        if w == F(3, 2) and p == j == 2:
            # The residual with zero multipliers is ((lambda-1)(7-lambda)/16) v_2.
            continue
        rho = float(factors[trials_t(p, j)-1])
        for cell in range(cells):
            vals = np.zeros((5, 1+upcoming))
            for ind,t in enumerate(nodes):
                z = (cell+t)/cells
                lam = 1 + (L-1)*z
                base = np.array([(1-z)**2, 2*z*(1-z), z**2])
                bp = b(p, lam)
                vals[ind, 0] = bp*(rho-b(j, lam))
                v = vals[ind, 1:]
                v[3*p:3*p+3] += rho*base
                v[3*j:3*j+3] -= bp*base
                v[columns[p,j]] = test_armijo(p, lam) + [bp*y for y in test_armijo(j, lam)]
            coeff = np.linalg.solve(change_of_basis, vals)
            matrix.extend(-coeff[:, 1:])
            rhs_terms.extend(coeff[:, 0]-1e-4)
    outcome = linprog(np.ones(upcoming), A_ub=matrix, b_ub=rhs_terms,
                      bounds=(0, None), method="highs",
                      options={"primal_feasibility_tolerance": 1e-8, "dual_feasibility_tolerance": 1e-8})
    if not outcome.success:
        raise RuntimeError(outcome.message)
    x = outcome.x
    d = {"L": str(L), "w": str(w), "cells": cells, "factors_per_trial_count": [str(v) for v in factors],
         "potentials": [[rational(v) for v in x[3*p:3*p+3]] for p in LEVELS],
         "multipliers": {f"{p}{j}": [rational(v) for v in x[columns[p,j]]] for p,j in pairs}}
    verify_certificate(d)
    return d


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to verify the results.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    certificates = [generate(7, F(1), 10), generate(7, F(3, 2), 8), generate(8, F(1), 16)]
    output.write_text(json.dumps(certificates, indent=2) + "\n")
