"""Memory / restart separation on pieces, using the inclusion of classes.

A piece is a family of classes F(p), with p in [a, b], and two fixed classes with
    F_{mu_w, L_w}  ⊆  F(p)  ⊆  F_{mu_c, L_c}      for every p in the piece
(the first trial is always 1). Then, for every p in the piece:
- a per-iteration memory certificate in F_{mu_c, L_c}, with factor r, gives
  D_M(w) <= (2 + w) ln10 / ln(1/r) (telescoping count of the trials);
- a self-similar witness in F_{mu_w, L_w}, on which restarting follows a cycle of
  p iterations and m trials with contraction rho per period, gives D_R(w) >= (m + p w) ln10 / ln(1/rho).
Memory is strictly better for 0 < w <= W if rho^(2 + w) > r^(m + p w) at w = 0
and at w = W, because the logarithm of the ratio is affine in w.

Used by theta/octave.py (kappa = 7, varying theta) and by exact/interval.py
(t0 = 1/mu, varying kappa).
"""
import json
import math
import subprocess
import sys
from fractions import Fraction as Fr
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "exact"))
sys.path.insert(0, str(ROOT / "certificates"))
import lyapunov_k_steps as lk  # noqa: E402
import witness as tr  # noqa: E402

LEVEL = {"A": 1, "B": 2, "C": 3, "D": 4}
CYCLES = ("A", "B", "C", "D", "AB", "BC", "CD", "BBC", "BCC")
GRID = "1:0,209/241:120/241,451/901:780/901,0:1,-451/901:780/901,-209/241:120/241,-1:0"
M_WITNESS = 10


def angles():
    ang = [tuple(Fr(v) for v in c.split(":")) for c in GRID.split(",")]
    return [math.atan2(float(b), float(a)) for a, b in ang]


def reachable(word, mu, L, c=Fr(1, 4)):
    """Accepted step 2^-l <= 2(1-c)/mu and rejected step 2^-(l-1) > 2(1-c)/L (see scan_cycles)."""
    return all(Fr(1, 2 ** LEVEL[ch]) <= 2 * (1 - c) / mu
               and Fr(1, 2 ** (LEVEL[ch] - 1)) * L > 2 * (1 - c) for ch in word)


def trials(word):
    """(trials, iterations) of restarting on the cycle."""
    return sum(LEVEL[ch] + 1 for ch in word), len(word)


def task(arg):
    kind, (mu, L), word = arg
    if kind == "certificate":
        r, pot = lk.best_r("memory", float(mu), float(L), math.inf, 2, tol=1e-6, lo=0.3, hi=0.97)
        ratio = lk.primal_check("memory", float(mu), float(L), math.inf, r, 2, pot)
        return arg, r * max(1.0, ratio)
    if not reachable(word, mu, L):
        return arg, None
    guess = {"A": 0.72, "B": 0.72, "C": 0.66, "D": 0.6}
    s0 = math.prod(guess[ch] for ch in word) * 1.1 ** (len(word) - 1)
    cycle = [list(range(LEVEL[ch] + 1)) for ch in word]
    s, _ = tr.max_s_secant(cycle, angles(), float(mu), float(L), M_WITNESS, min(s0, 0.95))
    return arg, s


def threshold(m, p, a, b):
    """W with (m + p w) b > (2 + w) a for 0 <= w < W (a = ln 1/rho, b = ln 1/r); -1 if not even at w = 0."""
    if m * b <= 2 * a:
        return -1.0
    return math.inf if a <= p * b else (m * b - 2 * a) / (a - p * b)


def dict_key(arg):
    kind, (mu, L), word = arg
    return f"{kind}|{mu}|{L}|{word}"


def explore(pieces, cycles=CYCLES, processes=4, cache=None):
    """pieces: list of (label a, label b, class of the certificate, class of the witness).
    Prints and returns (a, b, r, cycle, s, W) with the best cycle for W. With cache (a JSON
    file) the numerical results already computed are not recomputed."""
    tasks = sorted({("certificate", t[2], "") for t in pieces}
                   | {("witness", t[3], c) for t in pieces for c in cycles})
    memo = json.load(open(cache)) if cache and Path(cache).exists() else {}
    rs = {arg: memo[dict_key(arg)] for arg in tasks if dict_key(arg) in memo}
    with Pool(processes) as pool:
        for arg, v in pool.imap_unordered(task, [a for a in tasks if a not in rs]):
            rs[arg] = v
            print("#", arg[0], *map(float, arg[1]), arg[2], v, file=sys.stderr, flush=True)
            if cache:
                memo[dict_key(arg)] = v
                Path(cache).write_text(json.dumps(memo, indent=0))
    out = []
    print("a,b,r,cycle,s,W")
    for a, b, cl_c, cl_w in pieces:
        r = rs[("certificate", cl_c, "")]
        best = (None, None, -math.inf)
        for c in cycles:
            s = rs[("witness", cl_w, c)]
            if s is not None:
                W = threshold(*trials(c), -2 * math.log(s), -math.log(r))
                if W > best[2]:
                    best = (c, s, W)
        out.append((a, b, r) + best)
        print(f"{a},{b},{r:.7f},{best[0]},{best[1] or 0:.6f},{best[2]:.3f}", flush=True)
    return out


def file_name(prefix, mu, L):
    f = lambda x: f"{float(x):g}" if Fr(float(x)) == x else str(x).replace("/", "_")
    return f"{prefix}_mu{f(mu)}_L{f(L)}.json"


def exact(cl_c, cl_w, r_num, word, s_num, folder):
    """Exact certificate and witness for a piece, with some margin, in the given subfolder
    (outside exact/ the files do not enter the table of certificates/comparison.py).
    Returns the entry of the summary."""
    (ROOT / folder).mkdir(parents=True, exist_ok=True)
    (mu_c, L_c), (mu_w, L_w) = cl_c, cl_w
    cert = ROOT / folder / file_name("certificate_memory", mu_c, L_c)
    if cert.exists():                               # already built: verify.py checks it again
        r = Fr(json.load(open(cert))["r"])
    else:
        r = Fr(math.ceil(r_num * (1 + 1e-4) * 1e4), 10 ** 4)
        for _ in range(5):
            cmd = [sys.executable, "-W", "ignore", "exact/certificate.py", "--mu", str(mu_c), "--L", str(L_c),
                   "--rule", "memory", "--mode", "iteration", "--k", "2", "--r", str(r), "--json", str(cert)]
            if subprocess.run(cmd, cwd=ROOT, capture_output=True).returncode == 0:
                break
            r += Fr(1, 10 ** 4)
        else:
            sys.exit(f"exact certificate not found in F_({mu_c}, {L_c})")
    cycle = "|".join(",".join(str(v) for v in range(LEVEL[ch] + 1)) for ch in word)
    test = ROOT / folder / file_name(f"witness_{word}", mu_w, L_w)
    if test.exists():
        s = Fr(json.load(open(test))["s"])
    else:
        s0 = Fr(math.floor(s_num * (1 - 2e-5) * 1e4), 10 ** 4)
        # periods checked exactly: with s >= 0.7 (cycles B and C near kappa = 7) more periods are
        # needed for the tail to close after rounding
        M0 = M_WITNESS if s0 < Fr(7, 10) else math.ceil(math.log(1e-4) / math.log(float(s0)))
        # rounding can violate a tight constraint: another M changes the numerical solution
        for s, M in ((s0 - Fr(i, 10 ** 4), M) for i in range(5) for M in (M0, M0 + 2, 2 * M0)):
            cmd = [sys.executable, "-W", "ignore", "exact/witness.py", "--mu", str(mu_w), "--L", str(L_w),
                   "--cycle", cycle, "--s", str(s), "--angles", GRID, "--M", str(M), "--json", str(test)]
            if subprocess.run(cmd, cwd=ROOT, capture_output=True).returncode == 0:
                break
        else:
            sys.exit(f"exact witness not found in F_({mu_w}, {L_w})")
    entry = {"certificate": str(cert.relative_to(ROOT)), "witness": str(test.relative_to(ROOT)),
             "r": str(r), "s": str(s)}
    entry["W"] = exact_threshold(entry)
    return entry


def exact_threshold(entry):
    """The largest integer w (up to 1000) with rho^(2 + w) > r^(m + p w), in rationals; -1 if not even at w = 0."""
    g = json.load(open(ROOT / entry["witness"]))
    cycle = g["cycle"].split("|")
    m, p = sum(len(it.split(",")) for it in cycle), len(cycle)
    rho, r = Fr(g["s"]) ** 2, Fr(entry["r"])
    if not rho ** 2 > r ** m:
        return -1
    w = 0
    while w < 1000 and rho ** (3 + w) > r ** (m + p * (w + 1)):
        w += 1
    return w


def read_table(route):
    import csv
    return [(Fr(x["a"]), Fr(x["b"]), float(x["r"]), x["cycle"], float(x["s"]), float(x["W"]))
            for x in csv.DictReader(open(route))]
