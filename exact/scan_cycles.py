"""Largest self-similar rate of the restart cycles, to select the worst cases.

Each letter is an iteration of restarting, labeled by the accepted step:
U = 1 ("0A"), A = 1/2 ("0R 1A"), B = 1/4 ("0R 1R 2A"), C = 1/8 ("0R 1R 2R 3A").
It is the convention of analysis/ at kappa = 10 (B = 1/4, C = 1/8).

For each cycle (up to rotations, without powers of shorter cycles) the script searches
for the largest s for which a self-similar trajectory (witness.py) with the given
angles exists, and prints the resulting cost per decade for restarting,
D(w) = (trials + p w) ln10 / ln(1/s^2), and for memory if it follows the same iterates.
These are numerical estimates: the rigorous bounds come from witness.py and
verify_witness.py on the selected cycles.

Example: python exact/scan_cycles.py --L 5 --letters AB --period 1 5 --processes 3
"""
import argparse
import itertools
import math
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import witness as tr  # noqa: E402

LEVEL = {"U": 0, "A": 1, "B": 2, "C": 3, "D": 4}
WEIGHTS_W = (1, 2, 4, 8, 16, 32)


def necklaces(p, letters):
    """Words of length p up to rotations, excluding powers of shorter words."""
    seen, out = set(), []
    for word in itertools.product(letters, repeat=p):
        rot = min("".join(word[i:] + word[:i]) for i in range(p))
        if rot in seen:
            continue
        seen.add(rot)
        if not any(p % d == 0 and rot == rot[:d] * (p // d) for d in range(1, p)):
            out.append(rot)
    return out


def restart_cycle(word):
    return [list(range(LEVEL[c] + 1)) for c in word]


def trials_memory(word):
    """Trials of memory on the same iterates (it starts from max(l_prev - 1, 0)), or None."""
    lv = [LEVEL[c] for c in word]
    tot = 0
    for i, l in enumerate(lv):
        first = max(lv[i - 1] - 1, 0)
        if l < first:
            return None
        tot += l - first + 1
    return tot


def reachable(word, mu, L, c=0.25):
    """Is the cycle compatible with F_{mu,L} (largest step 1)?

    A step t > 2(1 - c)/mu is always rejected (strong convexity), one with t L <= 2(1 - c)
    always accepted (descent lemma). The accepted step 2^-l must therefore lie below
    2(1 - c)/mu, and the rejected one 2^-(l-1) above 2(1 - c)/L."""
    for ch in word:
        l = LEVEL[ch]
        if 2.0 ** -l > 2 * (1 - c) / mu:
            return False
        if l >= 1 and 2.0 ** -(l - 1) * L <= 2 * (1 - c):
            return False
    return True


def compute(arg):
    """Largest s by regula falsi on the margin (witness.max_s_secant).

    Outcome: ok, unreachable (excluded analytically) or no_witness."""
    word, mu, L, step, M, s_guess = arg
    if not reachable(word, mu, L):
        return word, float("nan"), "unreachable"
    alphas = [math.radians(a) for a in range(0, 181, step)]
    cycle = restart_cycle(word)
    s, _ = tr.max_s_secant(cycle, alphas, mu, L, M, s_guess, tol=1e-6)
    if s is None:
        return word, float("nan"), "no_witness"
    return word, s * s, "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--L", type=float, default=5.0)
    ap.add_argument("--mu", type=float, default=1.0,
                    help="with t0 = 1: (mu, L) = (t0' mu', t0' L') describes t0' != 1 at the same kappa")
    ap.add_argument("--letters", default="AB")
    ap.add_argument("--period", type=int, nargs=2, default=[1, 5], metavar=("MIN", "MAX"))
    ap.add_argument("--cycles", default="", help="explicit list of comma-separated words")
    ap.add_argument("--grid", type=int, default=30, help="step of the grid of angles, in degrees")
    ap.add_argument("--M", type=int, default=6, help="periods checked in the SDP")
    ap.add_argument("--rho1", default="U:0.33,A:0.4254,B:0.3408,C:0.3",
                    help="per-iteration rates of the letters, for the search interval")
    ap.add_argument("--correction", type=float, default=1.25,
                    help="factor for each letter beyond the first in the initial estimate of s^2")
    ap.add_argument("--processes", type=int, default=1)
    a = ap.parse_args()
    rho1 = {k: float(v) for k, v in (c.split(":") for c in a.rho1.split(","))}
    words = a.cycles.split(",") if a.cycles else [
        w for p in range(a.period[0], a.period[1] + 1) for w in necklaces(p, a.letters)]
    tasks = []
    for w in words:
        # starting point: the product of the rates of the letters, corrected upwards
        # because mixed iterations are slower than the single letters
        guess = math.sqrt(math.prod(rho1[c] for c in w) * a.correction ** (len(w) - 1))
        tasks.append((w, a.mu, a.L, a.grid, a.M, min(0.99, guess)))
    print("cycle,iterations,trials_restart,trials_memory,rho_period,"
          + ",".join(f"D_rst_w{w}" for w in WEIGHTS_W) + ",grid,M,outcome")
    with Pool(a.processes) as pool:
        for word, rho, outcome in pool.imap(compute, tasks):
            p, trials = len(word), sum(LEVEL[c] + 1 for c in word)
            pm = trials_memory(word)
            unit = math.log(10) / -math.log(rho) if 0 < rho < 1 else float("nan")
            D = ",".join(f"{(trials + p * w) * unit:.4f}" for w in WEIGHTS_W)
            if outcome != "ok":
                D, rho_s = ",".join("" for _ in WEIGHTS_W), ""
            else:
                rho_s = f"{rho:.7f}"
            print(f"{word},{p},{trials},{'' if pm is None else pm},{rho_s},{D},{a.grid},{a.M},{outcome}",
                  flush=True)


if __name__ == "__main__":
    main()
