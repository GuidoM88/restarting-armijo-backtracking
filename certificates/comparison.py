"""Comparison between lower bounds (cycles, analysis/) and upper bounds (certificates) on the cost per decade.

For each kappa and w:
- D_inf: envelope of the converged cycles (variation of rho <= 2%), that is what
  the adversary surely imposes;
- D_sup: the best available certificate (one-, two- or three-step).
The true cost per decade D lies between the two. The ratio restart / memory therefore
lies between D_inf(rst) / D_sup(mem) and D_sup(rst) / D_inf(mem). The separation is
proved when D_sup(memory) < D_inf(restart), with a relative margin
of at least TOLERANCE.

Rigorous bounds (exact/). Where they exist, they replace the numerical estimates:
- from above, the rational certificates (exact_ones());
- from below, the explicit worst functions (rigorous_ones()): the exact self-similar
  witnesses at kappa = 5 and the quadratic at kappa = 7.
If both sides are rigorous the separation is a theorem and the strict inequality
suffices, without TOLERANCE. The column rigorous only says that the two
ingredients of the comparison (mem_sup and rst_inf) are rigorous: the separation is a
theorem when the column separation also says yes (at kappa = 5, w = 32 it remains
undecided). The lower bounds are rounded down, the upper bounds
up.

Twins. If memory can follow the sequence of accepted steps of a cycle of
restarting, on the same sequence its trials are a subset of those of
restarting: the adversary has fewer constraints, so the worst error
of memory is at least that of restarting, at every horizon. Every converged
cycle of restarting thus also gives a line for memory, with the
contraction of restarting and the trials of memory.
"""
import argparse
import csv
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOLERANCE = 1e-3   # smallest relative margin: below it, the difference is numerical noise
sys.path.insert(0, str(ROOT / "analysis"))
from efficiency import LN10, envelope, straight_lines, evaluate  # noqa: E402


def levels(period):
    """Accepted levels in a period: "0R 1R 2A 0R 1A" -> [2, 1]."""
    return [int(t[:-1]) for t in period.split() if t.endswith("A")]


def trials_memory(lv):
    """Trials of memory on the cyclic sequence of levels lv, or None if it cannot follow it.

    After accepting level l, memory first tries level
    max(l - 1, 0): it can accept only steps at most twice the previous one.
    """
    tot = 0
    for i, l in enumerate(lv):
        first = max(lv[i - 1] - 1, 0)
        if l < first:
            return None
        tot += l - first + 1
    return tot


def sequence(period):
    """Cyclic sequence of the accepted levels, up to rotations."""
    lv = levels(period)
    return min(tuple(lv[i:] + lv[:i]) for i in range(len(lv)))


def convergents(routes, max_variation=0.02):
    """{(L, rule): lines of the converged cycles}, with the twins for memory.

    For memory, each sequence of steps appears only once: among the estimate
    of memory and those of the twins of restarting (at every rotation) the
    most converged one is kept. Both bound the contraction of memory from
    below: that of the twins because, by Theorem 31 of the paper, on a
    cycle of restarting in which every accepted level is at least the previous
    one minus one, memory makes the same steps. A
    shorter series stops at a ratio less close to the limit, and usually
    higher.
    """
    out = {}
    for (mu, L), per_rule in straight_lines(routes).items():
        for rule, lines in per_rule.items():
            out[(L, rule)] = [l for l in lines
                              if not math.isnan(l[4]) and l[4] <= max_variation]
        candidates = {}
        for line in out.get((L, "memory"), []):
            candidates.setdefault(sequence(line[2]), []).append(line)
        for q, m, period, rho, var in out.get((L, "restart"), []):
            lv = levels(period)
            p = trials_memory(lv)
            if p is not None:
                a = LN10 / -math.log(rho)
                candidates.setdefault(sequence(period), []).append(
                    (a * p, a * len(lv), "twin of " + period, rho, var))
        if candidates:
            out[(L, "memory")] = [min(c, key=lambda l: l[4]) for c in candidates.values()]
    return out


def lowers(routes, max_variation=0.02):
    return {k: envelope(lines, 1e3)
            for k, lines in convergents(routes, max_variation).items()}


def r_corrected(row):
    """Certified factor, corrected with the primal check.

    The primal check is the maximum, over the transitions, of V_after / (r^cost V_before).
    If it exceeds 1, the potential certifies only r * ratio^(1/cost). The smallest
    possible cost, 1 + w (1 if w is infinite), is used: it is the cautious choice.
    """
    r, ratio, w = float(row["r"]), float(row["primal_check"]), float(row["w"])
    cost_min = 1.0 if math.isinf(w) else 1.0 + w
    return r * max(1.0, ratio) ** (1.0 / cost_min)


def uppers(routes):
    out = {}
    for route in routes:
        with open(route, newline="") as fh:
            for r in csv.DictReader(fh):
                dict_key = (float(r["L"]), r["rule"], float(r["w"]))
                d = LN10 / -math.log(r_corrected(r))
                out[dict_key] = min(d, out.get(dict_key, math.inf))
    return out


def exact_ones(folder=ROOT / "exact"):
    """Rigorous upper bounds from the rational certificates of exact/.

    Returns (per_w, per_iter): per_w[(L, rule, w)] is a bound on D(w) at a
    fixed w (mode cost); per_iter[(L, rule)] is a factor r per iteration.
    For memory a factor per iteration gives D(w) <= (2 + w) ln10 / ln(1/r) for
    every w, because memory makes on average at most 2 trials per iteration
    (Lemma 2 of the paper). At kappa = 7 restarting has D(w) <= (3 + w) ln10 / ln(16/9).
    The files must be verified with exact/verify_certificate.py.
    """
    per_w, per_iter = {}, {}
    for p in sorted(Path(folder).glob("certificate_*.json")):
        d = json.load(open(p))
        if Fraction(d.get("mu", "1")) != 1:     # the table is at mu = 1 (t0 = 1/mu)
            continue
        L, rule, mode = float(Fraction(d["L"])), d["rule"], d["mode"]
        if mode == "cost":
            per_w[(L, rule, float(d["w"]))] = LN10 / -math.log(Fraction(d["q"]))
        elif mode == "iteration":
            per_iter[(L, rule)] = float(Fraction(d["r"]))
        elif mode == "kappa7" and L == 7:      # verify_certificate.py checks L and the factors
            per_iter[(L, rule)] = 9 / 16
    return per_w, per_iter


def exact_limit(dict_key, per_w, per_iter):
    """Rigorous bound on D(w) for (L, rule, w), if it exists."""
    L, rule, w = dict_key
    c = per_iter.get((L, rule))
    if c is not None and rule == "memory":
        return (2 + w) * LN10 / -math.log(c)
    if c is not None and rule == "restart" and L == 7:
        return (3 + w) * LN10 / -math.log(c)
    return per_w.get(dict_key)


def cycle_trials(cycle, rule):
    """Trials per period that the rule makes following the cycle, or None if it does not follow it.

    cycle: for each iteration the listed levels (rejected, then the accepted one).
    The rule follows the cycle if the levels it tries are among the listed ones:
    restarting tries 0, ..., a; memory max(a_prev - 1, 0), ..., a, and at the first
    iteration it starts from level 0.
    """
    tot = 0
    for i, it in enumerate(cycle):
        a = it[-1]
        first = 0 if rule == "restart" else max(cycle[i - 1][-1] - 1, 0)
        if first > a or not set(range(first, a + 1)) <= set(it):
            return None
        tot += a - first + 1
    if rule == "memory" and not set(range(0, cycle[0][-1] + 1)) <= set(cycle[0]):
        return None
    return tot


def rigorous_ones(folder=ROOT / "exact"):
    """Rigorous lower bounds: {(L, rule): [(a, b, name, contraction per iteration)]}
    with D(w) >= a + b w.

    - Exact self-similar witnesses (exact/witness_*.json, to be verified with
      exact/verify_witness.py): each period of p iterations contracts
      f - f* by rho = s^2, so D(w) >= (trials + p w) ln10 / ln(1/rho).
    - kappa = 7: the quadratic of exact/quadratic.py contracts by 9/16 at every
      iteration; memory makes 2 trials per iteration, restarting 3.
    """
    out = {}
    for p in sorted(Path(folder).glob("witness_*.json")):
        d = json.load(open(p))
        if Fraction(d.get("mu", "1")) != 1:
            continue
        L = float(Fraction(d["L"]))
        cycle = [[int(v) for v in it.split(",")] for it in d["cycle"].split("|")]
        rho = Fraction(d["s"]) ** 2
        unit = LN10 / -math.log(rho)
        for rule in ("memory", "restart"):
            trials = cycle_trials(cycle, rule)
            if trials is not None:
                out.setdefault((L, rule), []).append(
                    (trials * unit, len(cycle) * unit, p.stem, float(rho) ** (1 / len(cycle))))
    c0 = LN10 / math.log(16 / 9)
    out.setdefault((7.0, "memory"), []).append((2 * c0, c0, "quadratic", 9 / 16))
    out.setdefault((7.0, "restart"), []).append((3 * c0, c0, "quadratic", 9 / 16))
    return out


def per_iteration(cycles, certificates, max_variation=0.02):
    """Worst contraction per iteration (w -> infinity): cycles against certificates.

    From below: the maximum of rho^(1/iterations) over the converged cycles, twins included.
    From above: the smallest r of the certificates computed with w = inf.
    """
    low, high = {}, {}
    for dict_key, lines in convergents(cycles, max_variation).items():
        for q, m, period, rho, var in lines:
            v = rho ** (1 / len(levels(period)))
            if v > low.get(dict_key, (0, ""))[0]:
                low[dict_key] = (v, period)
    for route in certificates:
        with open(route, newline="") as fh:
            for r in csv.DictReader(fh):
                if math.isinf(float(r["w"])):
                    dict_key = (float(r["L"]), r["rule"])
                    high[dict_key] = min(r_corrected(r), high.get(dict_key, math.inf))
    return low, high


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cycles", nargs="+", type=Path,
                    default=sorted((ROOT / "analysis").glob("cycles_mu1_*.csv")))
    ap.add_argument("--certificates", nargs="+", type=Path,
                    default=sorted((ROOT / "certificates").glob("certificates_*.csv")))
    a = ap.parse_args()
    inf, sup = lowers(a.cycles), uppers(a.certificates)
    per_w, per_iter = exact_ones()
    exact = {}
    for dict_key in list(sup) + list(per_w):
        e = exact_limit(dict_key, per_w, per_iter)
        if e is not None:
            sup[dict_key], exact[dict_key] = e, True
    rg = rigorous_ones()

    def low(L, rule, w):
        """(lower bound, rigorous?): the explicit functions if there are any, otherwise the cycles."""
        if (L, rule) in rg:
            v = max(a_ + b * w for a_, b, _, _ in rg[(L, rule)])
            estimate = evaluate(inf[(L, rule)], w)
            if estimate > v * (1 + TOLERANCE):
                print(f"# warning: L = {L:g}, {rule}, w = {w:g}: a cycle estimates {estimate:.4f}, "
                      f"beyond the rigorous bound {v:.4f}", file=sys.stderr)
            return v, True
        return evaluate(inf[(L, rule)], w), False

    print("L,w,mem_inf,mem_sup,rst_inf,rst_sup,ratio_min,ratio_max,separation,"
          "mem_inf_exact,mem_sup_exact,rst_inf_exact,rst_sup_exact,rigorous")
    for (L, rule, w) in sorted(k for k in sup if k[1] == "memory"):
        if math.isinf(w):
            continue
        (m_inf, m_inf_ex), (r_inf, r_inf_ex) = low(L, "memory", w), low(L, "restart", w)
        # Without a restart certificate the largest ratio stays unknown (inf),
        # but the separation is decided anyway: only m_sup and r_inf are needed.
        m_sup, r_sup = sup[(L, "memory", w)], sup.get((L, "restart", w), math.inf)
        rigorous = bool(exact.get((L, "memory", w))) and r_inf_ex
        separated = m_sup < r_inf if rigorous else m_sup * (1 + TOLERANCE) < r_inf
        sn = lambda v: "yes" if v else "no"
        down = lambda x: f"{math.floor(x * 1e4) / 1e4:.4f}"     # lower bounds rounded down
        up = lambda x: f"{math.ceil(x * 1e4) / 1e4:.4f}"       # upper bounds rounded up
        print(f"{L:g},{w:g},{down(m_inf)},{up(m_sup)},{down(r_inf)},{up(r_sup)},"
              f"{down(r_inf / m_sup)},{up(r_sup / m_inf)},{sn(separated)},"
              f"{sn(m_inf_ex)},{sn(exact.get((L, 'memory', w)))},"
              f"{sn(r_inf_ex)},{sn(exact.get((L, 'restart', w)))},{sn(rigorous)}")
    low_it, high = per_iteration(a.cycles, a.certificates)
    for dict_key, r in per_iter.items():
        if dict_key[0] != 7 or dict_key[1] == "memory":
            high[dict_key] = r
        else:
            high[dict_key] = 9 / 16          # kappa = 7: largest factor of the weighted certificate
    print("\n# worst contraction per iteration (w -> infinity)")
    print("L,rule,cycle_inf,cycle,inf_exact,function,certificate_sup,sup_exact")
    for dict_key in sorted(high):
        v, period = low_it.get(dict_key, (float("nan"), ""))
        e, name = max(((c, n) for _, _, n, c in rg.get(dict_key, [])), default=(None, ""))
        print(f"{dict_key[0]:g},{dict_key[1]},{'' if math.isnan(v) else f'{v:.6f}'},{period},{'' if e is None else f'{e:.7f}'},"
              f"{name},{high[dict_key]:.7f},{'yes' if dict_key in per_iter else 'no'}")


if __name__ == "__main__":
    main()
