"""Certificates and witness of the searches P and T at kappa = 7 (mu = t0 = 1, c = 1/4, beta = 1/2), on the iterates of R.

The certificates are certificates of restarting R (same transitions and same virtual values of the rejected
trials), with factors tied to the trials of the search that follows the same iterates:
- P (half the cap first), window of three iterations: factor 9/16 on levels 0, 1, 2 and 27/64 = (9/16)^(3/2)
  on level 3. P makes 2, 2, 2, 3 trials, so D_P(w) <= (2 + w) c0 for every w > 0.
- T (two-way from the previous level), window of three iterations. From level p to level j T makes
  m(p, j) = 1 + |j - p| + [0 < j <= p] trials.
  - At w = 1 the factor is (106/125)^(1 + m(p, j)): D_T(1) <= ln10 / ln(125/106).
  - At W = 19/6 the factor rho_m depends only on m and is the largest multiple of 1/100000 with
    rho_m^31 <= (9/16)^(6m + 19), that is rho_m <= q^(m + W) with q = (9/16)^(6/31): D_T(19/6) <= (2 + 19/6) c0.
The self-similar restart witness for the cycle that alternately accepts levels 1 and 3, with scale
947/2000, comes from exact/witness.py; on it T makes 7 trials per period.
The witness of Corollary 14 (levels 0 and 2 alternating, L = 27/4, scale 53/100, strict rejections at c = 1/9 and
acceptances at c = 1/8) comes from exact/witness.py with --c-interval; T makes 3 + 3 trials per period on it.

The semidefinite program usually has several solutions: regenerated in another environment, the rationals may
change, but the certificates prove the same factors. At w = 19/6 the factors are near-equalities and with
some versions Clarabel does not converge (with Python 3.12, CVXPY 1.9.3 and Clarabel 0.11.1 the file is regenerated
identical): the script reports it, goes on with the other files and exits with code 1. The stored files are
verified in exact arithmetic by exact/verify_certificate.py (modes factors_per_pair and threshold_T) and by
exact/verify_witness.py, called by verify.py. It needs cvxpy and Clarabel.

Usage, from the repository root:  OPENBLAS_NUM_THREADS=1 python exact/searches/generate.py [folder]   (default exact/searches)
"""
import json
import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

from sympy import integer_nthroot

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "exact"))
import certificate as cc  # noqa: E402

THRESHOLD = F(19, 6)


def tight_structure_p():
    """In the window of three transitions at level 2 the exact orbit of step 1/4 saturates the decrease:
    zero weight on the rejected trials and the two directions of the orbit (eigenvalues 1 and 7) in the kernel."""
    points = {0, 1, 4, 7, 10}
    rejected = (2, 3, 5, 6, 8, 9)
    kernel = [[F(i == j) for j in range(11)] for i in rejected]
    for lam in (F(1), F(7)):
        g = [F(0)] * 11
        g[0] = 1
        for i in range(4):
            g[1 + 3 * i] = lam * (1 - lam / 4) ** i
        kernel.append(g)
    zero_list = {(2, 2): ([1, 2, 4, 5], [2, 3, 5, 6])}
    return ((2, 2, 2), points, kernel), zero_list


def trials_T(p, j):
    return 1 + abs(j - p) + int(0 < j <= p)


def threshold_factor(m):
    """The largest multiple of 1/100000 with rho^31 <= (9/16)^(6m + 19)."""
    objective = F(9, 16) ** (6 * m + 19)
    den = 100_000
    root, _ = integer_nthroot((objective.numerator * den ** 31) // objective.denominator, 31)
    return F(int(root), den)


def generate(name, destination):
    k = 3
    if name == "P":
        mode = "factors_per_pair"
        tight, zero_list = tight_structure_p()
        factors = [[F(9, 16), F(9, 16), F(9, 16), F(27, 64)] for _ in range(4)]
    elif name == "T1":
        mode, tight, zero_list = "factors_per_pair", None, {}
        q = F(106, 125)
        factors = [[q ** (1 + trials_T(p, j)) for j in range(4)] for p in range(4)]
    else:
        mode = "threshold_T"
        tight, zero_list = tight_structure_p()
        factors = [[threshold_factor(trials_T(p, j)) for j in range(4)] for p in range(4)]
    pairs = {(p, j): factors[p][j] for p in range(4) for j in range(4)}
    trans, steps, windows, blocks, a, Q, lam = cc.exact("restart", F(7), pairs, k, tight, zero_list)
    failed = cc.verify(blocks, a, Q, lam)
    if failed:
        raise RuntimeError(f"blocks not verified for {name}: {failed}")
    half = {"rule": "restart", "L": "7", "k": k, "mode": mode}
    cc.save(destination, half, trans, steps, windows, blocks, a, Q, lam, dict(enumerate(factors[0])))
    data = json.loads(destination.read_text())
    del data["rates"]
    if name == "P":
        data["factors_per_pair"] = [[str(x) for x in row] for row in factors]
        data.update(search="P", beta="1/2", t0="1")
    else:
        data.update(search="T", beta="1/2", t0="1", w=1 if name == "T1" else str(THRESHOLD))
        data["factors_per_pair"] = [[str(x) for x in row] for row in factors]
        if name == "T1":
            data["q"] = "106/125"
    destination.write_text(json.dumps(data, indent=1) + "\n")


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    folder.mkdir(parents=True, exist_ok=True)
    failed = []
    for name, file in (("P", "certificate_P_L7.json"), ("T1", "certificate_T_L7_w1.json"),
                       ("T19/6", "certificate_T_L7_w19_6.json")):
        try:
            generate(name, folder / file)
            print(folder / file)
        except Exception as e:                       # for example the solver not converging
            failed.append(file)
            print(f"{file}: not generated ({type(e).__name__}: {e})", file=sys.stderr)
    witness = folder / "witness_T_AC_L7.json"
    subprocess.run([sys.executable, str(ROOT / "exact" / "witness.py"), "--L", "7", "--cycle", "0,1|0,1,2,3",
                    "--s", "947/2000", "--M", "10", "--angles", "1:0,0:1,-1:0", "--json", str(witness)], check=True)
    print(witness)
    # Corollary 14: steps 1 and 1/4 alternating at L = 27/4, the same trajectory for every c in [1/9, 1/8]
    witness = folder / "witness_T_levels02_L27_4.json"
    subprocess.run([sys.executable, str(ROOT / "exact" / "witness.py"), "--L", "27/4", "--c-interval", "1/9",
                    "1/8", "--cycle", "0|0,1,2", "--s", "53/100", "--M", "10", "--json", str(witness)], check=True)
    print(witness)
    if failed:
        sys.exit(f"not generated: {', '.join(failed)}")


if __name__ == "__main__":
    main()
