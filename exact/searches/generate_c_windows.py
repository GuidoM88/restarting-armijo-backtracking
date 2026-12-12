"""Regenerates with SciPy (linear programs) the certificates of quadratics_T_c_windows.json: the seven three-level
windows of Proposition 16 on [9/40, 2971/12500], the certificate on the number of gradients on [9/40, 119/500] and
the 88 periodic blocks of the open problems. The rationals are verified with verify_c_windows.py on a temporary
file, which replaces the destination only after success; the script reports whether the file obtained is identical
to the stored one (different solutions prove the same factors). It takes about half a minute.

Usage, from the repository root:  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python exact/searches/generate_c_windows.py output.json
"""
import argparse
import json
from fractions import Fraction as F
from functools import lru_cache, reduce
from itertools import product
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from sympy import integer_nthroot

from verify_c_windows import (
    FOLDER, C_MAX, C_MIN, END, LEVELS, R, code, period_cost, main as verify_file, primitive, trials,
    rotations,
)
from generate_c import factor, generate as generate_gradient

# Right endpoint, degree of u, number of cells. The left endpoint comes from the previous piece.
PIECES = [
    (F(47, 200), 4, 6), (F(237, 1000), 4, 6), (F(19, 80), 4, 12),
    (F(297, 1250), 6, 10), (F(4753, 20000), 6, 10), (F(23767, 100000), 6, 10),
    (END, 6, 10),
]


def mul(a, b):
    """Multiplies polynomials in Bernstein form, one row per subinterval."""
    m, n = a.shape[1]-1, b.shape[1]-1
    result = np.zeros((a.shape[0], m+n+1))
    for j in range(n+1):
        for i in range(m+1):
            weight = float(F(comb(m, i)*comb(n, j), comb(m+n, i+j)))
            result[:, i+j] += weight*a[:, i]*b[:, j]
    return result


@lru_cache(None)
def elevation(m, n):
    return np.array([
        [float(F(comb(m,i)*comb(n-m,k-i), comb(n,k))) if i <= k <= i+n-m else 0
         for k in range(n+1)] for i in range(m+1)
    ])


def elevate(a, deg):
    return a @ elevation(a.shape[1]-1, deg)


@lru_cache(None)
def polynomials(cells, c_min, c_max):
    nodes = np.linspace(1, 7, cells+1)
    x = np.stack((nodes[:-1], nodes[1:]), axis=1)
    factors, test = [], []
    for j in LEVELS:
        step = 2.0**(-j)
        factors.append(mul(1-step*x, 1-step*x))
        local = [mul(x, step*x-2*(1-float(c_min)))]
        if j:
            local.append(mul(x, 2*(1-float(c_max))-2*step*x))
        test.append(local)
    return factors, test


def block(word, cells, c_min, c_max, deg):
    factors, test = polynomials(cells, c_min, c_max)
    prefix = np.ones((cells,1))
    constraints = []
    for level in word:
        constraints.extend(elevate(mul(prefix, p), deg).ravel() for p in test[level])
        previous = prefix
        prefix = mul(prefix, factors[level])
    return previous, prefix, constraints


def rationals(vector):
    return [str(F(str(float(x)))) for x in vector]


def find_period(ordering, repetitions):
    power = period_cost(ordering)*repetitions
    objective = float(R)**(power/3)
    sequence = ordering*repetitions
    _, final, test = block(sequence, 12, C_MIN, C_MAX, 2*len(sequence))
    term = (objective-final).ravel()
    matrix = np.array(test).T
    scale = np.maximum(np.max(abs(matrix),axis=0), 1e-100)
    matrix = matrix/scale
    row_scale = np.max(np.column_stack((abs(term), abs(objective*matrix),
                                        np.full(len(term), objective))), axis=1)
    lp = linprog(np.ones(len(test)), A_ub=-objective*matrix/row_scale[:,None],
                 b_ub=(term-1e-6*objective)/row_scale, bounds=(0,None), method="highs",
                 options={"primal_feasibility_tolerance":1e-9, "dual_feasibility_tolerance":1e-9})
    if not lp.success:
        return None
    fraction = R**power
    den = 10**18
    num, _ = integer_nthroot(fraction.numerator*den**3//fraction.denominator, 3)
    return {"rotation": list(ordering), "repetitions": repetitions,
            "eta": str(F(int(num),den)), "weights": rationals(lp.x*objective/scale)}


def periods():
    results = {}
    for n in range(1,5):
        for word in primitive(n):
            if word in [(2,), (1,3)]:
                continue
            attempts = (find_period(p,h) for h in (1,2) for p in rotations(word))
            cert = next((v for v in attempts if v is not None), None)
            if cert is None:
                raise RuntimeError(f"No certificate found for {word}")
            results[code(word)] = cert
    return results


def window(left, right, deg, cells):
    memory = 3
    dimension = deg+1
    residual_degree = max(2*(memory+1), deg+2)
    states = list(product(LEVELS, repeat=memory))
    start = {s:i*dimension for i,s in enumerate(states)}
    n = len(states)*dimension
    z = np.stack((np.arange(cells)/cells, (np.arange(cells)+1)/cells), axis=1)
    one = np.ones((cells,1))

    def power(base, i):
        return reduce(mul, [base]*i, one)

    bases = [comb(deg,i)*mul(power(z,i),power(1-z,deg-i)) for i in range(dimension)]
    factors, _ = polynomials(cells, left, right)
    rho = {m:factor(m,F(1),2,None) for m in range(1,5)}
    rows, columns, vals, terms = [], [], [], []
    intervals = {}
    block_size = cells*(residual_degree+1)
    for history in product(LEVELS, repeat=memory+1):
        if history == (2,)*(memory+1):
            continue
        r = float(rho[trials(*history[-2:])])
        before, after, test = block(history,cells,left,right,residual_degree)
        line_start = len(terms)
        terms.extend((r*elevate(before,residual_degree)-elevate(after,residual_degree)).ravel()-1e-6)
        col_before = start[history[:-1]]
        col_after = start[history[1:]]
        indices = [*range(col_before,col_before+dimension), *range(col_after,col_after+dimension),
                   *range(n,n+len(test))]
        blocks = [r*elevate(a,residual_degree).ravel() for a in bases]
        blocks.extend(-elevate(mul(factors[history[0]],a),residual_degree).ravel() for a in bases)
        blocks.extend(test)
        intervals[history] = slice(n,n+len(test))
        n += len(test)
        for col, column_block in zip(indices,blocks):
            rows.extend(range(line_start,line_start+block_size))
            columns.extend([col]*block_size)
            vals.extend(-column_block)
    matrix = sparse.coo_matrix((vals,(rows,columns)),shape=(len(terms),n)).tocsr()
    lp = linprog(np.ones(n), A_ub=matrix, b_ub=terms, bounds=(0,None), method="highs",
                 options={"primal_feasibility_tolerance":1e-8, "dual_feasibility_tolerance":1e-8})
    if not lp.success:
        raise RuntimeError(f"Linear program on [{left},{right}]: {lp.message}")
    return {"lo":str(left), "hi":str(right), "win":memory, "degree":deg, "cells":cells,
            "w":"1", "factor":{str(m):str(v) for m,v in rho.items()},
            "u":{code(s):rationals(lp.x[i:i+dimension]) for s,i in start.items()},
            "mult":{code(s):rationals(lp.x[space]) for s,space in intervals.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    output = parser.parse_args().output
    windows = []
    left = C_MIN
    for right,deg,cells in PIECES:
        windows.append(window(left,right,deg,cells))
        left = right
    data = {"endpoint":str(END), "windows":windows, "gradients":generate_gradient(C_MIN,C_MAX,None,2,None),
            "periods":periods()}
    txt = (json.dumps(data, indent=1) + "\n").encode("utf-8")
    reference = FOLDER/"quadratics_T_c_windows.json"
    stored = reference.read_bytes() if reference.is_file() else None
    with TemporaryDirectory(dir=output.resolve().parent) as folder:
        candidate = Path(folder)/output.name
        candidate.write_bytes(txt)
        verify_file(candidate)
        candidate.replace(output)
    if stored is None:
        print("file generated and verified")
    else:
        print("identical to the stored file" if txt == stored
              else "different from the stored file, but verified: it proves the same factors")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The exact check needs assertions: run without -O.")
    main()
