"""Scale of the first trial at kappa = 7: theta = 7 t0 with t0 in [1, 2).

Equivalence: (mu, L, t0) = (1, 7, t0) is equivalent to (t0, 7 t0, 1). For each theta:
- upper bounds from the two-step certificates (certificates/lyapunov_k_steps.py), with the
  correction from the primal check: r_corrected = r * max(1, ratio)^(1 / minimum cost);
- lower bounds from the best self-similar witness among the reachable cycles of period
  1 and 2 in A, B, C, D (exact/scan_cycles.py); the unreachable cycles are excluded
  analytically and those without a witness are discarded.
A row is validated only if every lower bound lies below the corresponding upper bound.
At theta = 7 the script also checks that the upper bounds do not fall below the exact values
(memory (2 + w) c0, restart (3 + w) c0, with c0 = ln 10 / ln(16/9)).

These are numerical estimates: the certificates are neither rounded to rationals nor verified in
exact arithmetic. Usage: python theta/scan.py > theta/results.csv  (about 15 minutes)
"""
import csv
import io
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
LN10 = math.log(10)
T0 = (1.0, 1.125, 1.25, 1.375, 1.5, 1.625, 1.75, 1.875)
PRICES = (1, 2)


def certificate(mu, L, w, rule):
    """Corrected certified factor (per iteration if w = inf, per unit of cost otherwise)."""
    cmd = [PY, "-W", "ignore", "lyapunov_k_steps.py", "--mu", str(mu), "--L", str(L), "--w", str(w),
           "--k", "2", "--rules", rule, "--r-min", "0.3", "--r-max", "0.995"]
    row = subprocess.run(cmd, cwd=ROOT / "certificates", capture_output=True,
                         text=True).stdout.strip().splitlines()[-1].split(",")
    r, ratio = float(row[4]), float(row[6])
    cost_min = 1.0 if w == "inf" else 1.0 + float(w)
    return r * max(1.0, ratio) ** (1.0 / cost_min), ratio


def witnesses(mu, L):
    cmd = [PY, "-W", "ignore", "exact/scan_cycles.py", "--mu", str(mu), "--L", str(L),
           "--letters", "ABCD", "--period", "1", "2", "--rho1", "A:0.5,B:0.56,C:0.5,D:0.45",
           "--M", "8", "--processes", "1"]
    txt = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True).stdout
    return [r for r in csv.DictReader(io.StringIO(txt)) if r["outcome"] == "ok"]


def one_theta(t0):
    mu, L = t0, 7 * t0
    r_mem, k_mem = certificate(mu, L, "inf", "memory")
    q = {w: certificate(mu, L, w, "restart") for w in PRICES}
    cycles = witnesses(mu, L)
    rows = []
    for w in PRICES:
        mem_sup = (2 + w) * LN10 / math.log(1 / r_mem)
        rst_sup = LN10 / math.log(1 / q[w][0])
        unit = lambda c: LN10 / math.log(1 / float(c["rho_period"]))
        rst = max(((int(c["trials_restart"]) + int(c["iterations"]) * w) * unit(c), c["cycle"])
                  for c in cycles)
        mem = max(((int(c["trials_memory"]) + int(c["iterations"]) * w) * unit(c), c["cycle"])
                  for c in cycles if c["trials_memory"])
        ok = rst[0] <= rst_sup * (1 + 1e-6) and mem[0] <= mem_sup * (1 + 1e-6)
        if t0 == 1.0:                       # check against the exact quadratic at theta = 7
            c0 = LN10 / math.log(16 / 9)
            ok = ok and mem_sup >= (2 + w) * c0 * (1 - 1e-6) and rst_sup >= (3 + w) * c0 * (1 - 1e-6)
        rows.append((7 * t0, w, mem[0], mem_sup, rst[0], rst_sup, rst[0] / mem_sup, rst_sup / mem[0],
                     rst[1], "yes" if ok else "no", max(k_mem, q[w][1])))
    return rows


def main():
    print("theta,w,mem_inf,mem_sup,rst_inf,rst_sup,ratio_min,ratio_max,witness_rst,"
          "validated,primal_check_max")
    with ThreadPoolExecutor(4) as ex:
        for rows in ex.map(one_theta, T0):
            for r in rows:
                print(f"{r[0]:g},{r[1]},{math.floor(r[2] * 1e3) / 1e3:.3f},{math.ceil(r[3] * 1e3) / 1e3:.3f},"
                      f"{math.floor(r[4] * 1e3) / 1e3:.3f},{math.ceil(r[5] * 1e3) / 1e3:.3f},"
                      f"{math.floor(r[6] * 1e3) / 1e3:.3f},{math.ceil(r[7] * 1e3) / 1e3:.3f},"
                      f"{r[8]},{r[9]},{r[10]:.6f}", flush=True)


if __name__ == "__main__":
    main()
