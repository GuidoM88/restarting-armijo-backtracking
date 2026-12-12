"""Regenerates with SciPy (a linear program) the twelve spectral certificates of Propositions 15 and 16 and verifies
them with exact/searches/verify_c.py. Different solutions prove the same factors.

Usage, from the repository root:  python exact/searches/generate_c.py output.json
The geometric parameters, the price endpoints and the witnesses come from
quadratics_T_c.json. The unknowns of the linear program are computed from scratch.
"""
import argparse
import json
from fractions import Fraction as F
from itertools import product
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import linprog
from sympy import integer_nthroot

from verify_c import FOLDER, R, W, main as verify, trials


def factor(m, w, period, scale):
    if w is None:
        return R
    base = R if scale is None else scale ** 2
    exponent = (m + w) / (period + (w if scale is None else 2 * w))
    if exponent.denominator == 1:
        return base ** exponent.numerator
    power = base ** exponent.numerator
    den = 10 ** 8
    n = exponent.denominator
    integer_part = (power.numerator * den ** n) // power.denominator
    root, _ = integer_nthroot(integer_part, n)
    return F(int(root), den)


def generate(c_min, c_max, w, period, scale):
    L, cells, jmax = 7, 12, 0
    while F(1, 2 ** jmax) > 2 * (1 - c_max) / L:
        jmax += 1
    levels = range(jmax + 1)
    pairs = list(product(levels, repeat=2))
    factors = {m: factor(m, w, period, scale) for m in sorted({trials(p, j) for p, j in pairs})}
    columns = {}
    n = 3 * len(levels)
    for p, j in pairs:
        end = n + 2 + int(p > 0) + int(j > 0)
        columns[p, j] = slice(n, end)
        n = end
    nodes = np.linspace(0, 1, 5)
    bernstein_basis = np.array([[comb(4, i) * z ** i * (1 - z) ** (4 - i) for i in range(5)] for z in nodes])

    def constraints(j, x):
        t = 2.0 ** (-j)
        v = [x * (t * x - 2 * (1 - float(c_min)))]
        if j:
            v.append(x * (2 * (1 - float(c_max)) - 2 * t * x))
        return v

    system, terms = [], []
    for p, j in pairs:
        if scale is None and (p, j) == (2, 2):
            # Zero multipliers and exact residual (lambda-1)(7-lambda)v_2/16.
            continue
        rho = float(factors[trials(p, j)])
        for i in range(cells):
            vals = np.zeros((5, 1 + n))
            for k, node in enumerate(nodes):
                z = (i + node) / cells
                x = 1 + (L - 1) * z
                base = np.array([(1 - z) ** 2, 2 * z * (1 - z), z ** 2])
                bp, bj = (1 - 2.0 ** (-p) * x) ** 2, (1 - 2.0 ** (-j) * x) ** 2
                vals[k, 0] = bp * (rho - bj)
                row = vals[k, 1:]
                row[3 * p:3 * p + 3] += rho * base
                row[3 * j:3 * j + 3] -= bp * base
                row[columns[p, j]] = constraints(p, x) + [bp * v for v in constraints(j, x)]
            bern = np.linalg.solve(bernstein_basis, vals)
            system.extend(-bern[:, 1:])
            terms.extend(bern[:, 0] - 1e-5)
    lp = linprog(np.ones(n), A_ub=system, b_ub=terms, bounds=(0, None), method="highs",
                 options={"primal_feasibility_tolerance": 1e-8, "dual_feasibility_tolerance": 1e-8})
    if not lp.success:
        raise RuntimeError(lp.message)

    def round_off(v):
        return [str(F(round(x * 10 ** 10), 10 ** 10)) for x in v]

    return {"L": str(L), "c_min": str(c_min), "c_max": str(c_max), "w": "inf" if w is None else str(w),
            "factors": {str(m): str(v) for m, v in factors.items()}, "cells": cells,
            "potentials": [round_off(lp.x[3 * p:3 * p + 3]) for p in levels],
            "multipliers": {f"{p}{j}": round_off(lp.x[columns[p, j]]) for p, j in pairs}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    data = json.loads((FOLDER / "quadratics_T_c.json").read_text())
    for piece in data["pieces"]:
        if "corollary" in piece:
            continue
        c_min, c_max = map(F, piece["c_interval"])
        p, j = (int(it.split(",")[-1]) for it in piece["witness"]["cycle"].split("|"))
        period = trials(p, j) + trials(j, p)
        scale = F(piece["upper_bound_scale"])
        piece["certificates"] = [generate(c_min, c_max, w, period, scale) for w in [F(0), W]]
    data["exact_quadratic_cost"] = [generate(F(1, 6), F(1, 5), w, 2, None) for w in [F(1), None]]
    # The file is verified in a temporary folder and replaces the destination only after success.
    with TemporaryDirectory(dir=output.resolve().parent) as folder:
        candidate = Path(folder) / output.name
        candidate.write_text(json.dumps(data, indent=1) + "\n")
        verify(candidate)
        candidate.replace(output)


if __name__ == "__main__":
    main()
