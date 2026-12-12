"""Checks with a single command all the exact results of the repository.

Runs, in parallel:
1. exact/verify_certificate.py on every Lyapunov certificate (exact/**/certificate_*.json);
2. exact/verify_witness.py on every self-similar witness (exact/**/witness_*.json);
3. exact/quadratic.py (exact lower bound at kappa = 7);
4. the rational checks of the corollaries: thresholds on [7, 10] (w = 1 and every w <= 4), at kappa = 10,
   for every real price (convexity in w), for theta near 7, at theta = 21/2, on the whole octave
   of theta in pieces (exact/theta_octave.json) and beyond, by doubling the cap, on [7, 10] in short pieces
   (exact/kappa_interval.json), and the exact orbits of the proposition for large kappa;
   and the presence of every required file;
5. certificates/comparison.py, comparing the regenerated table with certificates/comparison.csv;
6. Tables 4, 9 and 10 of the paper, transcribed in tables/, against the summaries and the certificate
   and witness files.
The certificates of the searches P and T at kappa = 7 (exact/searches/) go through item 1; the counts of the
trials, the quadratic that separates T from P and the inequalities that follow are in checks_search_T().
The polynomial certificates on quadratics (Propositions 13, 15 and 16, Corollary 14), including those with windows
of three levels of Proposition 16 and those of the short periods of the open problems, the identities of
Proposition 17 and Corollary 18, the classification of the alternations for every kappa (not in the paper) and the
witnesses valid on intervals of c have their own verifiers in exact/searches/, run in parallel with the others.

Usage (from the repository root):  python verify.py [--processes 4]
Exits with code 0 only if everything passes.
"""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction as Fr
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def execute(cmd):
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    output = (r.stdout + r.stderr).strip().splitlines()
    return r.returncode == 0, output[-1] if output else ""


def checks_rational():
    """Inequalities between rationals that close the corollaries of the paper."""
    out = []
    # [7, 10], w = 1: (3 + w) c0 > (2 + w) b  <=>  (9/16)^(2+w) ... at w = 1: (9/16)^3 > r^4
    out.append(("corollary [7, 10] at w = 1: (9/16)^3 > (6443/10000)^4",
                Fr(9, 16) ** 3 > Fr(6443, 10000) ** 4))
    # kappa = 10: rho^(2+w) > r^(24+7w) holds at w = 193 and not at w = 194
    rho, r = Fr(106147, 500000) ** 2, Fr(6443, 10000)
    out.append(("kappa = 10: separation at w = 193", rho ** 195 > r ** 1375))
    out.append(("kappa = 10: no certified separation at w = 194", not rho ** 196 > r ** 1382))
    # [7, 10] for every 0 < w <= 4: three pieces, witness on the left and certificate of memory on the right.
    # On each piece the difference of the bounds is affine in w: the sign at w = 0 and at w = 4 suffices,
    # that is rho^(2+w) > r^(m+pw) with rho per period, m trials and p iterations of the witness.
    pieces = [("[7, 8.5]", Fr(9, 16), 3, 1, Fr(609847, 10 ** 6)),
              ("[8.5, 9]", Fr(4407, 10 ** 4) ** 2, 10, 3, Fr(62593, 10 ** 5)),
              ("[9, 10]", Fr(2439, 5000) ** 2, 10, 3, Fr(6443, 10 ** 4))]
    for name, rho_t, m, p, r_t in pieces:
        out.append((f"kappa in {name}: separation at w = 0 and w = 4",
                    rho_t ** 2 > r_t ** m and rho_t ** 6 > r_t ** (m + 4 * p)))
    return out


# Files that the statements require: if one is missing, the verification fails even if the others pass.
REQUIRED = (
    [f"exact/certificate_memory_L{L}.json" for L in ("5", "7", "8.5", "9", "10")]
    + [f"exact/certificate_restart_L5_w{w}.json" for w in (1, 2, 4, 8, 16, 32)]
    + ["exact/certificate_restart_L7.json"]
    + [f"exact/certificate_restart_L10_w{w}.json" for w in (1, 2, 4, 8, 16, 32, 64)]
    + [f"exact/witness_{c}_L5.json" for c in ("A", "AB", "ABB", "ABABB")]
    + [f"exact/witness_{c}_L10.json" for c in ("BBC", "BBCBC", "BBCBCBC")]
    + ["exact/witness_BBC_L8.5.json", "exact/witness_BBC_L9.json", "exact/quadratic.py"]
    + ["exact/certificate_memory_mu1.5_L10.5.json", "exact/witness_BC_mu1.5_L10.5.json",
       "exact/theta_octave.json", "exact/kappa_interval.json",
       "exact/octave/certificate_memory_mu1.75_L12.6875_k3.json"]
    + [f"exact/moderate_kappa/certificate_memory_L{L}.json" for L in (15, 20, 50, 100)]
    + ["exact/searches/certificate_P_L7.json", "exact/searches/certificate_T_L7_w1.json",
       "exact/searches/certificate_T_L7_w19_6.json", "exact/searches/witness_T_AC_L7.json",
       "exact/searches/quadratics_T.json", "exact/searches/verify_quadratics.py",
       "exact/searches/verify_quadratics_sturm.py", "exact/searches/quadratics_T_interval.json",
       "exact/searches/witness_T_levels02_L27_4.json", "exact/searches/verify_interval.py",
       "exact/searches/quadratics_T_c.json", "exact/searches/verify_c.py",
       "exact/searches/quadratics_T_c_extended.json", "exact/searches/verify_c_extended.py",
       "exact/searches/quadratics_T_c_windows.json", "exact/searches/verify_c_windows.py",
       "exact/searches/verify_c_windows_sturm.py", "exact/searches/verify_alternation.py",
       "exact/searches/verify_classification.py"])


def checks_real_prices():
    """Convexity of D in w: between two tabulated prices the chord of the upper bounds is an upper
    bound; from below the maximum of the lines of the witnesses holds. On every subinterval where
    a single line is used the ratio chord/line is monotone: checking it at the endpoints suffices.
    Logarithms in interval arithmetic (mpmath.iv), so the inequalities are rigorous."""
    import json
    from mpmath import iv
    iv.dps = 40
    lnq = lambda x: iv.log(iv.mpf(x.numerator) / x.denominator)
    out = []
    for L, prices, cycles, tol in (("5", (1, 2, 4, 8, 16, 32), ("A", "AB", "ABB", "ABABB"), Fr(35, 10000)),
                                   ("10", (1, 2, 4, 8, 16, 32, 64), ("BBC", "BBCBC", "BBCBCBC"), Fr(94, 10000))):
        U = {w: iv.log(10) / -lnq(Fr(json.load(open(ROOT / f"exact/certificate_restart_L{L}_w{w}.json"))["q"]))
             for w in prices}
        straight_lines = []
        for c in cycles:
            d = json.load(open(ROOT / f"exact/witness_{c}_L{L}.json"))
            iterations = d["cycle"].split("|")
            m, p = sum(len(it.split(",")) for it in iterations), len(iterations)
            a = iv.log(10) / -lnq(Fr(d["s"]) ** 2)
            straight_lines.append((m * a, p * a))
        ok = True
        for w0, w1 in zip(prices, prices[1:]):
            cuts = {Fr(w0), Fr(w1)}
            for (q1, p1), (q2, p2) in ((x, y) for x in straight_lines for y in straight_lines if x != y):
                den = float((p1 - p2).mid)
                if den != 0:
                    wx = Fr(float(((q2 - q1).mid)) / den).limit_denominator(1000)
                    if w0 < wx < w1:
                        cuts.add(wx)
            cuts = sorted(cuts)
            for x0, x1 in zip(cuts, cuts[1:]):
                one_half = (x0 + x1) / 2
                xm = iv.mpf(one_half.numerator) / one_half.denominator
                q_, p_ = max(straight_lines, key=lambda r: float((r[0] + r[1] * xm).mid))
                for x in (x0, x1):
                    xv = iv.mpf(x.numerator) / x.denominator
                    chord = U[w0] + (U[w1] - U[w0]) * (xv - w0) / (w1 - w0)
                    low = (q_ + p_ * xv) * (1 + iv.mpf(tol.numerator) / tol.denominator)
                    ok = ok and chord.b <= low.a
        out.append((f"kappa = {L}: bounds of restarting within {float(tol) * 100:.2f}% for every "
                    f"real w in [{prices[0]}, {prices[-1]}]", ok))
    return out


def checks_theta():
    """kappa = 7, first trial t0 = u/mu: the quadratic diag(u, 8 - u, 7u) with gradient (1, 1, 0)
    forces restarting to 3 trials and contracts by (1 - u/4)^2; the certificate of memory at
    L = 17/2 holds because F_{u,7u} is contained in F_{1,17/2} for 1 <= u <= 17/14."""
    r = Fr(609847, 10 ** 6)
    out = []
    for w_max, u in ((1, Fr(393, 350)), (2, Fr(186, 175)), (4, Fr(701, 700))):
        rho = (1 - u / 4) ** 2
        ok = 1 <= u <= Fr(17, 14) and rho ** 2 > r ** 3 and rho ** (2 + w_max) > r ** (3 + w_max)
        out.append((f"kappa = 7, theta in [7, {float(7 * u):.2f}]: separation for 0 < w <= {w_max}", ok))
    # theta = 21/2: (mu, L) = (3/2, 21/2); witness BC (7 trials in 2 iterations), certificate per iteration
    import json
    try:
        c = json.load(open(ROOT / "exact/certificate_memory_mu1.5_L10.5.json"))
        g = json.load(open(ROOT / "exact/witness_BC_mu1.5_L10.5.json"))
        r, rho = Fr(c["r"]), Fr(g["s"]) ** 2
        ok = (Fr(c["mu"]), Fr(c["L"]), Fr(g["mu"]), Fr(g["L"])) == (Fr(3, 2), Fr(21, 2), Fr(3, 2), Fr(21, 2)) \
            and c["rule"] == "memory" and c["mode"] == "iteration" and g["cycle"] == "0,1,2|0,1,2,3" \
            and rho ** 2 > r ** 7 and rho ** 71 > r ** 145
    except (OSError, KeyError):
        ok = False
    out.append(("kappa = 7, theta = 21/2: separation for 0 < w <= 69", ok))
    return out


def exceeds(rho, r, m, p, w, ratio=Fr(1)):
    """(m + p w) ln(1/r) > ratio (2 + w) ln(1/rho), that is the lower bound of D_R over the upper bound
    of D_M greater than ratio, with integer powers: w = n/q and ratio = a/b."""
    n, q = Fr(w).numerator, Fr(w).denominator
    a, b = ratio.numerator, ratio.denominator
    return rho ** ((2 * q + n) * a) > r ** ((m * q + p * n) * b)


def checks_pieces(summary, dict_key, endpoints, classes, name, W, extra=None):
    """Separation in pieces with the inclusion of the classes (exact/pieces.py). The pieces cover
    the interval of the endpoints; for each one the certificate of memory and the witness of
    restarting lie in the classes given by classes(a, b), restarting follows the cycle of the
    witness, and rho^(2 + w) > r^(m + p w) at w = 0 and at w = W, the threshold stated in the theorem
    (not the one of the summary): the logarithm of the ratio is affine in w. extra(rho, r, m, p) adds
    further checks per piece."""
    import json
    try:
        d = json.load(open(ROOT / summary))
        pieces = d["pieces"]
        chunks = [(Fr(t[dict_key][0]), Fr(t[dict_key][1])) for t in pieces]
        ok = chunks[0][0] == endpoints[0] and chunks[-1][1] == endpoints[1] and all(a < b for a, b in chunks) \
            and all(x[1] == y[0] for x, y in zip(chunks, chunks[1:]))
        for t, (a, b) in zip(pieces, chunks):
            c = json.load(open(ROOT / t["certificate"]))
            g = json.load(open(ROOT / t["witness"]))
            cycle = [[int(v) for v in it.split(",")] for it in g["cycle"].split("|")]
            m, p = sum(len(it) for it in cycle), len(cycle)
            r, rho = Fr(c["r"]), Fr(g["s"]) ** 2
            cl_c, cl_w = classes(a, b)
            ok = ok and c["rule"] == "memory" and c["mode"] == "iteration" \
                and (Fr(c["mu"]), Fr(c["L"])) == cl_c and (Fr(g["mu"]), Fr(g["L"])) == cl_w \
                and all(it == list(range(it[-1] + 1)) for it in cycle) \
                and exceeds(rho, r, m, p, 0) and exceeds(rho, r, m, p, W) \
                and (extra is None or extra(rho, r, m, p))
    except (OSError, KeyError, IndexError):
        return [(f"{name}: summary {summary} missing or incomplete", False)]
    return [(f"{name} ({len(pieces)} pieces): separation for 0 < w <= {W}", ok)]


def checks_octave():
    """kappa = 7, theta = 7u in [7, 14]: certificate in F_{u_a, 7 u_b}, witness in F_{u_b, 7 u_a}.
    Besides the threshold w <= 4: the certified ratios on the whole octave (> 1.15 at w = 1, > 1.08 at w = 2,
    > 1.009 at w = 4) and, for every theta >= 7, rho^7 > r^(9p): by doubling the cap the threshold grows
    by 7/2 at every octave (theta = 7 2^l u: w <= 4 + 7 l / 2)."""
    ratios = ((1, Fr(115, 100)), (2, Fr(108, 100)), (4, Fr(1009, 1000)))
    extra = lambda rho, r, m, p: rho ** 7 > r ** (9 * p) and all(exceeds(rho, r, m, p, w, q) for w, q in ratios)
    return checks_pieces("exact/theta_octave.json", "u", (1, 2), lambda a, b: ((a, 7 * b), (b, 7 * a)),
                         "kappa = 7, every theta >= 7 (first octave in pieces, then doublings of the cap)", 4, extra)


def checks_interval():
    """t0 = 1/mu, kappa = L in [7, 10]: certificate in F_{1, L_b}, witness in F_{1, L_a}."""
    return checks_pieces("exact/kappa_interval.json", "L", (7, 10),
                         lambda a, b: ((1, b), (1, a)), "every kappa in [7, 10]", 7)


def checks_large_kappa():
    """Proposition for large kappa (section "Large condition numbers"): on the quadratic
    diag(1, lambda, kappa) with lambda = 2/h - 1 both rules always accept h, restarting with
    j + 1 trials and memory with 2 after the first iteration, and the gap decreases exactly by (1 - h)^2.
    On a quadratic only the squares of the gradient components (weights) matter, so the orbits
    can be followed in rationals. Then the example kappa = 2^24 - 1 and the example with any c (c <= 1/4)."""
    out = []

    def orbit(c, beta, kappa, theta, steps=8):
        t0 = Fr(theta) / kappa
        h, j = t0, 0
        while h * beta >= Fr(2, kappa + 1):
            h, j = h * beta, j + 1
        a, J = t0, 0
        while a > 2 * (1 - c) / kappa:
            a, J = a * beta, J + 1
        lam, b = 2 / h - 1, (1 + beta) * (1 - c)
        ok = theta >= 2 / beta and j >= 1 and h < b < 2 - h and 1 < lam <= kappa
        for memory in (False, True):
            p1, p2, prec = 2 - h - b, b - h, None          # squares of the gradient components
            gap = p1 / 2 + p2 / (2 * lam)                  # f - f* = 1/2 g^T H^-1 g
            for k in range(steps):
                q = (p1 + lam * p2) / (p1 + p2)            # Rayleigh quotient of the gradient
                t = t0 if (not memory or prec is None) else min(t0, prec / beta)
                trials = 1
                while t * q > 2 * (1 - c):                 # Armijo on a quadratic: t q <= 2(1 - c)
                    t, trials = t * beta, trials + 1
                expected_items = j + 1 if (not memory or k == 0) else 2
                p1, p2 = p1 * (1 - t) ** 2, p2 * (1 - lam * t) ** 2
                new_gap = p1 / 2 + p2 / (2 * lam)
                ok = ok and t == h and trials == expected_items and h * q == b and new_gap == (1 - h) ** 2 * gap
                gap, prec = new_gap, t
        return ok, j, J, h, a

    ok = True
    for c, beta in ((Fr(1, 4), Fr(1, 2)), (Fr(1, 10000), Fr(1, 2)), (Fr(1, 10000), Fr(3, 4)), (Fr(3, 4), Fr(2, 3))):
        for kappa in (20, 50, 100):
            for theta in (kappa, 5, Fr(21, 2), 137):
                ok = ok and orbit(c, beta, kappa, theta)[0]
    out.append(("large kappa: exact orbits on the quadratic (4 pairs c, beta; kappa = 20, 50, 100; 4 theta)", ok))
    c, beta = Fr(1, 4), Fr(1, 2)
    ok, j, J, h, a = orbit(c, beta, 2 ** 24 - 1, 2 ** 24 - 1, steps=2)
    ok = ok and (j, J) == (23, 24) and (1 - h) ** 6 > (1 - 2 * c * a) ** 25
    out.append(("kappa = 2^24 - 1, w = 1: lower bound of D_R above the upper bound of D_M", ok))
    # any c in (0, 1/4]: mu = 1, L = 3/2, t0 = 4; 4 and 2 always rejected, 1 always accepted
    ok = all(2 > 2 * (1 - c) and 1 <= 2 * (1 - c) / Fr(3, 2) for c in (Fr(1, 10000), Fr(1, 100), Fr(1, 4)))
    ok = ok and (1 - Fr(3, 2)) ** 2 == Fr(1, 4) and Fr(3, 2) - 1 == Fr(1, 2)
    out.append(("c <= 1/4, kappa = 3/2, t0 = 4/mu: forced rejections, D_R/D_M = (3 + w)/(2 + w)", ok))
    return out


# moderate kappa (paper, Table 4): (kappa_a, kappa_b, j, maximum price, certified ratio at w = 1).
# Single source of the data: tables/table4.csv is compared with these values in checks_tables().
MODERATE_CASES = ((15, 15, 3, 24, Fr(155, 100)), (15, 20, 3, 3, Fr(1238, 1000)),
                  (31, 50, 4, 2, Fr(1191, 1000)), (63, 100, 5, 2, Fr(1214, 1000)))


def moderate_case(ka, kb, j):
    """(rho, r, correct orbit, correct metadata) for kappa in [ka, kb] with h = 2^-j."""
    import json
    h, lam = Fr(1, 2 ** j), 2 ** (j + 1) - 1
    q = Fr(1 + lam, 2)                                      # Rayleigh quotient of the gradient (1, 1)
    orbit = h * q <= Fr(3, 2) < 2 * h * q and 1 - lam * h == -(1 - h) and lam == ka <= kb
    c = json.load(open(ROOT / f"exact/moderate_kappa/certificate_memory_L{kb}.json"))
    half = (Fr(c["mu"]), Fr(c["L"]), c["rule"], c["mode"], Fr(c["c"])) == (1, kb, "memory", "iteration", Fr(1, 4))
    return (1 - h) ** 2, Fr(c["r"]), orbit, half


def checks_moderate_kappa():
    """c = 1/4, beta = 1/2, t0 = 1/mu, kappa in [lambda, L]: on the quadratic diag(1, lambda, kappa) with
    lambda = 2^(j+1) - 1 and initial gradient (1, 1, 0) restarting always accepts h = 2^-j with j + 1 trials
    and the gap decreases by (1 - h)^2; the certificate of memory in F_{1, L} holds for every kappa <= L.
    It checks the orbit, the metadata of the certificate, rho^(2 + w) > r^(j + 1 + w) at w = 0 and at the stated
    price (which is the largest integer), and the certified ratio at w = 1."""
    out = []
    for ka, kb, j, W, ratio in MODERATE_CASES:
        try:
            rho, r, orbit, half = moderate_case(ka, kb, j)
        except (OSError, KeyError):
            out.append((f"kappa in [{ka}, {kb}]: certificate missing", False))
            continue
        ok = orbit and half and exceeds(rho, r, j + 1, 1, 0) and exceeds(rho, r, j + 1, 1, W) \
            and not exceeds(rho, r, j + 1, 1, W + 1) and exceeds(rho, r, j + 1, 1, 1, ratio)
        out.append((f"kappa in [{ka}, {kb}]: separation for 0 < w <= {W}, D_R/D_M > {float(ratio):g} at w = 1", ok))
    return out


def checks_below_seven():
    """kappa = 7, first trial t = theta/L with 21/4 < theta <= 7: the trial 2t exceeds 2(1-c)/mu and is
    always rejected, so with the caps t and 2t both rules accept the same steps; restarting
    makes one trial less per iteration. On the 8 pieces of [21/2, 14] of the first octave it suffices that
    rho^(2 + w) > r^(m - p + p w): at w = 0 and w = 1 (with the three-step certificate in F_{7/4, 203/16} on the
    piece [12.25, 12.6875]) and at w = 6 on the last one. At the border theta = 21/4 (separate argument, exact/README.md)
    the files at theta = 21/2 give the separation up to w = 21."""
    import json
    try:
        d = json.load(open(ROOT / "exact/theta_octave.json"))
        k3 = json.load(open(ROOT / "exact/octave/certificate_memory_mu1.75_L12.6875_k3.json"))
        ok = (Fr(k3["mu"]), Fr(k3["L"]), k3["rule"], k3["mode"]) == (Fr(7, 4), Fr(203, 16), "memory", "iteration")
        pieces = [t for t in d["pieces"] if Fr(t["u"][0]) >= Fr(3, 2)]
        ok = ok and len(pieces) == 8 and Fr(pieces[-1]["u"][1]) == 2
        for t in pieces:
            ua, ub = (Fr(v) for v in t["u"])
            c = json.load(open(ROOT / t["certificate"]))
            g = json.load(open(ROOT / t["witness"]))
            r = Fr(c["r"])
            if (Fr(k3["mu"]), Fr(k3["L"])) == (ua, 7 * ub):
                r = min(r, Fr(k3["r"]))
            cycle = [it.split(",") for it in g["cycle"].split("|")]
            m, p = sum(len(it) for it in cycle), len(cycle)
            rho = Fr(g["s"]) ** 2
            ok = ok and all(it[0] == "0" for it in cycle) \
                and exceeds(rho, r, m - p, p, 0) and exceeds(rho, r, m - p, p, 1)
            if ua >= Fr(217, 112):                          # theta' >= 217/16, that is theta >= 217/32
                ok = ok and exceeds(rho, r, m - p, p, 6)
        c = json.load(open(ROOT / "exact/certificate_memory_mu1.5_L10.5.json"))
        g = json.load(open(ROOT / "exact/witness_BC_mu1.5_L10.5.json"))
        r, rho = Fr(c["r"]), Fr(g["s"]) ** 2
        border = g["cycle"] == "0,1,2|0,1,2,3" and Fr(1, 16) < r and exceeds(rho, r, 5, 2, 0) and exceeds(rho, r, 5, 2, 21)
    except (OSError, KeyError):
        return [("kappa = 7, theta < 7: files missing", False)]
    return [("kappa = 7, 21/4 < theta <= 7: separation for 0 < w <= 1 (and w <= 6 for theta >= 217/32)", ok),
            ("kappa = 7, theta = 21/4: separation for 0 < w <= 21", border)]


def checks_c_and_caps():
    """Small c (threshold kappa = 2 with cap 1/mu). At kappa = 7, c = 1/10000: h = 1/2 with lambda = 4(1 - c)
    passes Armijo with equality, the trial 1 does not, the gap decreases by (1 - 2c)^2; 3 C exceeds 17267 and more than
    1078 and 1438 times the costs at c = 1/4 (4 c0 and 3 c0), in interval arithmetic. At kappa = 3/2, for
    c <= 1/4, the step 1 is always accepted and the costs equal (1 + w) C(1/4) = log2(10) at w = 1.
    Law of large caps (mu = 1, c = 1/4): with caps t = 2 > 3/2 and t_2 = 8 the two rules have the same
    iterates on three quadratics; restarting pays 2 more trials at every iteration, memory 2 in all."""
    from mpmath import iv
    iv.dps = 40
    c, h = Fr(1, 10000), Fr(1, 2)
    lam = 4 * (1 - c)
    ok = 1 <= lam <= 7 and h * lam == 2 * (1 - c) < lam and (1 - h * lam) ** 2 == (1 - 2 * c) ** 2
    rho = (1 - 2 * c) ** 2
    C = iv.log(10) / -iv.log(iv.mpf(rho.numerator) / rho.denominator)
    c0 = iv.log(10) / iv.log(iv.mpf(16) / 9)
    ok = ok and (3 * C).a > 17267 and (3 * C / (4 * c0)).a > 1078 and (3 * C / (3 * c0)).a > 1438
    out = [("kappa = 7, c = 1/10000: both rules >= 17267 units per decade at w = 1 (> 1078 and 1438 times c = 1/4)", ok)]
    # the step 1 is allowed for c = 1/4, hence for every c <= 1/4 (2(1 - c)/L decreases in c); Q = 1/2 and
    # (1 + 1) C(Q^2) = 2 ln10 / ln 4 = log2(10) exactly, because 4 = 2^2
    ok = 1 <= 2 * (1 - Fr(1, 4)) / Fr(3, 2) and max(abs(1 - Fr(1)), abs(1 - Fr(3, 2))) == Fr(1, 2) \
        and Fr(1, 2) ** 2 == Fr(1, 4) and Fr(4) == Fr(2) ** 2
    out.append(("kappa = 3/2, cap 1/mu, every c <= 1/4: D_R = D_M = log2(10) at w = 1, constant in c", ok))

    def single_run(spectrum, x, cap, memory, steps=24, cc=Fr(1, 4)):
        x, prec, trials, iterates = list(map(Fr, x)), None, 0, []
        for _ in range(steps):
            g = [l * v for l, v in zip(spectrum, x)]
            gg = sum(v * v for v in g)
            q = sum(l * v * v for l, v in zip(spectrum, g)) / gg      # Armijo on a quadratic: t q <= 2(1 - c)
            t = Fr(cap) if (not memory or prec is None) else min(Fr(cap), 2 * prec)
            trials += 1
            while t * q > 2 * (1 - cc):
                t, trials = t / 2, trials + 1
            x = [v - t * gv for v, gv in zip(x, g)]
            iterates.append(tuple(x))
            prec = t
        return iterates, trials

    ok = True
    for spectrum, x in (((1, 7), (1, Fr(1, 5))), ((1, 10), (1, 1)), ((1, 4, 20), (1, Fr(1, 2), Fr(1, 7)))):
        for memory, extra in ((False, 2 * 24), (True, 2)):
            low, n1 = single_run(spectrum, x, 2, memory)
            high, n2 = single_run(spectrum, x, 8, memory)
            ok = ok and low == high and n2 - n1 == extra
    out.append(("caps t = 2 and 8 (mu = 1): same iterates, 2 more trials per iteration for restarting, "
                "2 in all for memory", ok))
    return out


def checks_same_iterates():
    """Corollary at kappa = 7 (first trial t0/2) and proposition on the two-way search.
    - The three-step certificate on the iterates of restarting (exact/searches/certificate_P_L7.json) has
      factor r = 9/16 on the levels 0, 1, 2 and 27/64 = r^(3/2) on the level 3; P makes 2, 2, 2, 3 trials, and
      r^(3/2) <= r^((3+w)/(2+w)) for every w > 0: D_P(w) <= (2 + w) c0 for every w > 0.
    - On the quadratic (a^2 + 7 b^2)/2 from (1, 1/5), in 24 exact iterations, R, P and T have the same
      iterates with 72, 48 and 49 trials.
    - Count of T: for beta = 1/3, 1/2, 3/4, J <= 6 and all the histories of 4 levels,
      trials <= J + K_beta sum beta^-(J - j_i)."""
    import json
    from itertools import product
    out = []
    try:
        d = json.load(open(ROOT / "exact/searches/certificate_P_L7.json"))
        factors = [[Fr(v) for v in row] for row in d["factors_per_pair"]]
    except (OSError, KeyError):
        return [("kappa = 7: certificate of the search P missing", False)]

    def trials_P(threshold):                      # P tries the level 1; if it passes, it also tries the level 0
        if threshold <= 1:
            return 2
        return 1 + (threshold - 1)               # levels 1, 2, ..., threshold

    r = Fr(9, 16)
    # r_j <= r^((m_j + w)/(2 + w)) for every w > 0: equality for m_j = 2; for m_j = 3 r_3^2 <= r^3 suffices,
    # because (3 + w)/(2 + w) < 3/2
    ok = d["search"] == "P" and d["k"] == 3 \
        and all(row == [r, r, r, Fr(27, 64)] for row in factors) and len(factors) == 4 \
        and [trials_P(j) for j in range(4)] == [2, 2, 2, 3] and Fr(27, 64) ** 2 == r ** 3
    out.append(("kappa = 7, first trial t0/2: same iterates and D_P = D_M = (2 + w) c0 for every w > 0 "
                "(factors 9/16 and 27/64 = (9/16)^(3/2))", ok))

    def single_run(rule, steps=24):
        """Counts the actual calls to f: one for the initial point and one for every new trial; the value
        of the accepted trial becomes the current value of the next iteration."""
        calls = 0

        def f(y):
            nonlocal calls
            calls += 1
            return (y[0] ** 2 + 7 * y[1] ** 2) / 2

        x, prec, iterates = (Fr(1), Fr(1, 5)), 0, []
        fx = f(x)
        for _ in range(steps):
            g = (x[0], 7 * x[1])
            gg = g[0] ** 2 + g[1] ** 2
            vals = {}

            def allowed(j):
                t = Fr(1, 2 ** j)
                if j not in vals:
                    y = (x[0] - t * g[0], x[1] - t * g[1])
                    vals[j] = (y, f(y))
                return vals[j][1] <= fx - t * gg / 4

            if rule == "R":
                j = 0
                while not allowed(j):
                    j += 1
            elif rule == "P":
                if allowed(1):
                    j = 0 if allowed(0) else 1
                else:
                    j = 2
                    while not allowed(j):
                        j += 1
            else:                                # T: from the previous level, in both directions
                j = prec
                if allowed(j):
                    while j > 0 and allowed(j - 1):
                        j -= 1
                else:
                    while not allowed(j):
                        j += 1
            x, fx = vals[j]
            iterates.append(x)
            prec = j
        return iterates, calls

    (iR, nR), (iP, nP), (iT, nT) = single_run("R"), single_run("P"), single_run("T")
    out.append(("quadratic of the theorem at kappa = 7, 24 iterations: same iterates, 72/48/49 trials "
                "(73/49/50 calls to f with the initial one)", iR == iP == iT and (nR, nP, nT) == (73, 49, 50)))

    def trials_T(starting_point, threshold):
        if starting_point >= threshold:                 # allowed: goes up towards longer steps
            return 1 + (starting_point - threshold) + (1 if threshold > 0 else 0)
        return 1 + (threshold - starting_point)

    ok = True
    for beta in (Fr(1, 3), Fr(1, 2), Fr(3, 4)):
        q = 1 / beta
        K = max(Fr(2), 2 * beta / (1 - beta))
        for J in range(7):
            for history in product(range(J + 1), repeat=4):
                starting_points = (None,) + history[:-1]
                nf = sum((threshold + 1) if p is None else trials_T(p, threshold)
                         for p, threshold in zip(starting_points, history))
                ok = ok and nf <= J + K * sum(q ** (J - j) for j in history) \
                    and all(trials_T(p, j) <= 2 + abs(p - j) for p, j in zip(history[:-1], history[1:]))
    out.append(("two-way search: trials <= J + K_beta sum beta^-(J - j_i) on all the histories of 4 levels", ok))
    return out


def checks_minimax():
    """Proposition on the memoryless searches at kappa = 7 (mu = t0 = 1, c = 1/4, beta = 1/2).
    - Orbit: H = diag(1, 7, 7), x0 = (2, 1/7, 2/7); quotient 13/3, allowed step 1/4, gap times 9/16, for 32
      exact iterations.
    - Alternatives: for every first trial h = 2^-k, k = 0..64, Q_h(h) = 13/3 (same value as the quadratic);
      if h <= 1/4 the step 1/2 is allowed, if h >= 1/2 the step 1/4 is rejected; 1/8 is always allowed."""
    ok = True
    x = (Fr(2), Fr(1, 7), Fr(2, 7))
    H = (1, 7, 7)
    gap = lambda y: sum(l * v * v for l, v in zip(H, y)) / 2
    for _ in range(32):
        g = tuple(l * v for l, v in zip(H, x))
        q = sum(l * v * v for l, v in zip(H, g)) / sum(v * v for v in g)
        ok = ok and q == Fr(13, 3) and Fr(1, 4) * q <= Fr(3, 2) < Fr(1, 2) * q
        new = tuple(v - Fr(1, 4) * gv for v, gv in zip(x, g))
        ok = ok and gap(new) == Fr(9, 16) * gap(x)
        x = new

    def Q(t, h):                             # average curvature of the function with curvature 7 up to h/3, then 1
        a = min(Fr(1), h / (3 * t))
        return 1 + 6 * (2 * a - a * a)

    for k in range(65):
        h = Fr(1, 2 ** k)
        ok = ok and Q(h, h) == Fr(13, 3) and Fr(1, 8) * Q(Fr(1, 8), h) <= Fr(3, 2)
        if h <= Fr(1, 4):
            ok = ok and Fr(1, 2) * Q(Fr(1, 2), h) <= Fr(3, 2)
        else:
            ok = ok and Fr(1, 4) * Q(Fr(1, 4), h) > Fr(3, 2)
    return [("kappa = 7: every memoryless search on the grid pays at least (2 + w) c0; P is optimal for every w > 0", ok)]


def checks_search_T():
    """Two-way search T at kappa = 7 (mu = t0 = 1, c = 1/4, beta = 1/2).
    - Trials of T from the level p to the accepted level j, simulating Algorithm 2: m(p, j) = 1 + |j - p| + [0 < j <= p],
      at most 4. Certificates in exact/searches/: at w = 1 factor (106/125)^(1 + m(p, j)); at w = 19/6 factors
      rho_m that depend only on m, with rho_2 = 9/16 and rho_m^31 <= (9/16)^(6m + 19).
    - Witness exact/searches/witness_T_AC_L7.json: cycle of the levels 1 and 3, scale s = 947/2000, on which T
      makes 3 + 4 = 7 trials per period: D_T(w) >= (7 + 2w) h, h = ln10 / ln(1/s^2).
    - rho^2 > (9/16)^7 and rho^5 > (9/16)^13 (D_T > D_P for 0 < w <= 3), (106/125)^15 < (9/16)^4 (D_T < D_R for
      every w > 0), and the numerical values in interval arithmetic.
    - Alternating quadratic of Proposition 13 (k = 1298/291, active eigenvalues u = 2 - a and v = 2 + k a), simulated
      on the spectral measure: R, P and T alternately accept the levels 1 and 3, T pays 3 and 4 trials, the gap is
      multiplied by (2719778666913/6262154330450)^2 every two iterations.
    - Proposition 13: rational comparisons between quadratics and the general class and values in interval
      arithmetic; the polynomial certificates are checked by exact/searches/verify_quadratics.py (Bernstein)
      and verify_quadratics_sturm.py (Sturm), run by main()."""
    import json
    from mpmath import iv
    out = []

    def trials_T(p, threshold):                 # Algorithm 2: the allowed levels are those >= threshold
        trials, j = 1, p
        if p >= threshold:
            while j > 0:
                trials += 1
                if j - 1 < threshold:
                    break
                j -= 1
        else:
            while j < threshold:
                j += 1
                trials += 1
        return trials

    m = {(p, j): trials_T(p, j) for p in range(4) for j in range(4)}
    ok = all(m[(p, j)] == 1 + abs(j - p) + int(0 < j <= p) <= 4 for p, j in m)
    try:
        d = json.load(open(ROOT / "exact/searches/certificate_T_L7_w1.json"))
        q = Fr(d["q"])
        ok = ok and d["search"] == "T" and d["w"] == 1 and q == Fr(106, 125) and d["k"] == 3 and all(
            Fr(d["factors_per_pair"][p][j]) == q ** (1 + m[(p, j)]) for p, j in m)
        d = json.load(open(ROOT / "exact/searches/certificate_T_L7_w19_6.json"))
        rho_m = {}
        for p, j in m:
            rho_m.setdefault(m[(p, j)], set()).add(Fr(d["factors_per_pair"][p][j]))
        ok = ok and d["search"] == "T" and Fr(d["w"]) == Fr(19, 6) and d["mode"] == "threshold_T" \
            and all(len(v) == 1 for v in rho_m.values()) and rho_m[2] == {Fr(9, 16)} \
            and all(x ** 31 <= Fr(9, 16) ** (6 * mm + 19) for mm, v in rho_m.items() for x in v)
        g = json.load(open(ROOT / "exact/searches/witness_T_AC_L7.json"))
        s_AC = Fr(g["s"])
        levels_AC = [len(it.split(",")) - 1 for it in g["cycle"].split("|")]
        ok = ok and levels_AC == [1, 3] and s_AC == Fr(947, 2000) and Fr(g["rho"]) == s_AC ** 2 \
            and m[(3, 1)] + m[(1, 3)] == 7
    except (OSError, KeyError):
        ok = False
    out.append(("search T: m(p, j) = 1 + |j - p| + [0 < j <= p] <= 4 trials on 16 pairs; certificates at w = 1 "
                "((106/125)^(1 + m)) and at w = 19/6 (rho_m^31 <= (9/16)^(6m + 19)); "
                "witness AC with 7 trials of T per period", ok))

    # alternating quadratic of Proposition 13, simulated in exact arithmetic on the spectral measure:
    # masses lambda_i x_i^2 / 2 on the active eigenvalues u and v (x0 = (0, 1/u, sqrt(z)/v, 0), gradient (0, 1, sqrt(z), 0))
    k = Fr(1298, 291)
    a_q = 6 * (k - 1) / (1 + k * k)
    u, v = 2 - a_q, 2 + k * a_q
    z = (3 - u) / (v - 3)
    eigenvalues, masses0 = (u, v), (1 / (2 * u), z / (2 * v))

    def spectral_run(rule, steps=12):
        masses, prec, levels, trials = masses0, 0, [], []
        for _ in range(steps):
            gap = sum(masses)
            gg = sum(2 * l * m for l, m in zip(eigenvalues, masses))
            tried = set()

            def allowed(j):
                tried.add(j)
                t = Fr(1, 2 ** j)
                return sum(m * (1 - t * l) ** 2 for l, m in zip(eigenvalues, masses)) <= gap - t * gg / 4

            if rule == "R":
                j = 0
                while not allowed(j):
                    j += 1
            elif rule == "P":
                if allowed(1):
                    j = 0 if allowed(0) else 1
                else:
                    j = 2
                    while not allowed(j):
                        j += 1
            else:
                j = prec
                if allowed(j):
                    while j > 0 and allowed(j - 1):
                        j -= 1
                else:
                    while not allowed(j):
                        j += 1
            levels.append(j)
            trials.append(len(tried))
            t = Fr(1, 2 ** j)
            masses = tuple(m * (1 - t * l) ** 2 for l, m in zip(eigenvalues, masses))
            prec = j
        return levels, trials, masses

    (lR, mR, fR), (lP, mP, fP), (lT, mT, fT) = (spectral_run(x) for x in ("R", "P", "T"))
    s_q = Fr(2719778666913, 6262154330450)
    ok = 1 < u < v < 7 and z > 0 and (u + v * z) / (1 + z) == 3 and lR == lP == lT == [1, 3] * 6 \
        and mT == [2] + [3, 4] * 5 + [3] and mR == [2, 4] * 6 and mP == [2, 3] * 6 \
        and (1 - u / 2) * (1 - u / 8) == s_q == -(1 - v / 2) * (1 - v / 8) \
        and fR == fP == fT == tuple(m * s_q ** 12 for m in masses0)
    out.append(("kappa = 7, alternating quadratic diag(1, u, v, 7) with k = 1298/291 (spectral measure, 12 exact "
                "iterations): same levels 1 and 3 for R, P and T, T with 7 trials per period, gap times "
                "(2719778666913/6262154330450)^2", ok))

    r = Fr(9, 16)
    iv.dps = 40
    rho_AC = Fr(947, 2000) ** 2
    c0 = iv.log(10) / iv.log(iv.mpf(16) / 9)
    h = iv.log(10) / iv.log(iv.mpf(rho_AC.denominator) / rho_AC.numerator)
    low = 9 * h
    U = iv.log(10) / iv.log(iv.mpf(125) / 106)
    w0 = (7 * h - 2 * c0) / (c0 - 2 * h)
    ok = rho_AC ** 2 > r ** 7 and rho_AC ** 5 > r ** 13 and Fr(106, 125) ** 15 < r ** 4 \
        and low.a > 13.8597 and U.b < 13.9657 and U.a > 13.9656 and w0.a > 3.0107415 and w0.b < 3.0107416
    out.append(("kappa = 7: (2 + w) c0 <= D_T(w) < (3 + w) c0 for every w > 0, D_T > (2 + w) c0 for 0 < w <= 3 "
                "(crossing of the witness at 3.0107415...), threshold w* <= 19/6; 13.8597 <= D_T(1) <= 13.9657", ok))

    # Proposition 13: quadratics against the general class
    rho_q = s_q * s_q
    h_q = iv.log(10) / iv.log(iv.mpf(rho_q.denominator) / rho_q.numerator)
    U_q = iv.log(10) / iv.log(iv.mpf(125) / 104)
    U_8 = iv.log(10) / iv.log(iv.mpf(200) / 169)
    w_q = (7 * h_q - 2 * c0) / (c0 - 2 * h_q)
    ok = rho_AC > Fr(104, 125) ** 9 and rho_AC > Fr(169, 200) ** 9 and rho_AC ** 4 > r ** 11 and rho_AC ** 7 > r ** 20 \
        and rho_q ** 10 > r ** 29 and (9 * h_q).a > 12.4244 and U_q.b < 12.5193 and U_8.b < 13.6718 \
        and w_q.a > 1.3372549 and w_q.b < 1.3372550
    out.append(("kappa = 7, quadratics: 12.4244 <= D_Q(1) <= 12.5193 < 13.8597 <= D_T(1); D_Q < D_T for w < w* "
                "(line 7(4 + w)c0/11 below (7 + 2w)h on [0, 3/2]); threshold of the quadratics in (1.3372549, 3/2]; "
                "at w = 1 also for 6.999 <= kappa <= 8 (13.6718)", ok))

    # Corollary 14: 27/4 <= kappa <= 7, 1/9 <= c <= 1/8, 0 < w <= 6/5
    s2, q2 = Fr(53, 100), Fr(423, 500)
    rho2 = s2 * s2
    h2 = iv.log(10) / iv.log(iv.mpf(rho2.denominator) / rho2.numerator)
    U2 = iv.log(10) / iv.log(iv.mpf(500) / 423)
    ok = Fr(1, 4) <= 2 * (1 - Fr(1, 8)) / 7 and m[(0, 2)] == m[(2, 0)] == 3 \
        and max(m[(p, j)] for p in range(3) for j in range(3)) == 3 \
        and rho2 > q2 ** 8 and rho2 ** 11 > q2 ** 84 and (8 * h2).a > 14.5072 and U2.b < 13.7685 \
        and (1 - 2 * Fr(1, 10)) ** 8 > s2 ** 3
    out.append(("Corollary 14: for 27/4 <= kappa <= 7, 1/9 <= c <= 1/8 the step 1/4 is always allowed, T makes at most 3 "
                "trials and 3 + 3 on the witness; D_Q(1) <= 13.7685 < 14.5072 <= D_T(1), separation up to w = 6/5; "
                "at c = 1/10 the quadratic on the axis 4(1 - c) already exceeds the witness", ok))

    # Proposition 16: at kappa = 7 and w = 1 the alternating quadratic with k = 65/14 exceeds 3 c0 for 6/25 <= c <= 1/4
    s3 = Fr(16498755, 39090482)
    rho3 = s3 * s3
    alt = 9 * iv.log(10) / iv.log(iv.mpf(rho3.denominator) / rho3.numerator)
    ok = s3 > Fr(27, 64) and alt.a > 12.01217 and (3 * c0).b < 12.00589 \
        and 4 * (1 - Fr(1, 6)) < 4 <= 8 * (1 - Fr(2971, 12500))
    out.append(("Proposition 16: at kappa = 7, diag(1, 7) from the gradient (1, 1) stays at level 2 for 1/6 <= c <= "
                "2971/12500; "
                "for 6/25 <= c <= 1/4 the alternating quadratic (k = 65/14) gives D_Q(1) >= 12.01217 > 3 c0 = 12.00588", ok))

    # Proposition 17: the threshold c_alt from the closed form, in interval arithmetic (second check of the
    # rational endpoints of exact/searches/verify_c_extended.py); the margins exceed 3e-12, much more
    # than the rounding of the decimals. Then the non-monotonicity of c -> D_Q(1; c) at kappa = 7.
    z = (iv.sqrt(7) - 1) / 8
    c_alt = 1 - (6 - 9 * z + iv.sqrt(4 + 12 * z - 63 * z ** 2)) / 8
    ok = c_alt.a > iv.mpf("0.23768538516").b and c_alt.b < iv.mpf("0.23768538517").a \
        and (1 - 2 * Fr(1, 10)) ** 2 > Fr(9, 16)

    # Proposition 17(i): maximum of the alternation (7 + 2w) ln10 / ln(1/S(q)^2), here at w = 1, from the closed form of
    # S(q); at c_alt it equals 27/64. Cheaper alternation at c = 1/4 with k = 5 (s = 135/338).
    def max_alternation(c):
        q = 4 * (1 - c)
        zq = (30 - 9 * q + iv.sqrt((9 * q - 30) ** 2 - 144 * (q * q - 6 * q + 8))) / 72
        kq = (1 + iv.sqrt(1 - 4 * zq * zq)) / (2 * zq)
        aq = 6 * (kq - 1) / (1 + kq * kq)
        return aq * (6 + aq) / 16

    costs = [9 * iv.log(10) / iv.log(1 / max_alternation(iv.mpf(x.numerator) / x.denominator) ** 2)
             for x in (Fr(1, 5), Fr(9, 40), Fr(6, 25), Fr(1, 4))]
    # The last endpoint also certifies the upper bound 12.42445 used in the proof of Proposition 13.
    expected_values = [("10.688355", "10.688365"), ("11.567885", "11.567895"),
                       ("12.085085", "12.085095"), ("12.424445", "12.42445")]
    c_trial = iv.mpf(2377) / 10000
    trial_cost = 9 * iv.log(10) / iv.log(1 / max_alternation(c_trial) ** 2)
    s_alt = max_alternation(1 - (6 - 9 * z + iv.sqrt(4 + 12 * z - 63 * z ** 2)) / 8)
    s5 = Fr(135, 338)
    cost5 = 9 * iv.log(10) / iv.log(iv.mpf((s5 * s5).denominator) / (s5 * s5).numerator)
    ok = (ok and all(x.a > iv.mpf(lo).b and x.b < iv.mpf(hi).a for x, (lo, hi) in zip(costs, expected_values))
          and c_alt.b < c_trial.a and (3 * c0).b < trial_cost.a
          and trial_cost.b < iv.mpf("12.01217").a
          and abs(s_alt - iv.mpf(27) / 64).b < iv.mpf("1e-30").a
          and cost5.a > iv.mpf("11.28999").b and cost5.b < iv.mpf("11.29").a < (3 * c0).a)
    out.append(("Proposition 17: threshold of the alternation 1/2, 1/8 c_alt = 0.2376853851... between 9/40 and 6/25; "
                "maximum of the alternation at w = 1: 10.68836 at c = 1/5, 11.56789 at 9/40, 3 c0 at c_alt, "
                "12.08509 at 6/25, 12.42445 at 1/4; at c = 0.2377 it equals 12.00638, between 3 c0 and 12.01217; "
                "at c = 1/4 an alternation costs 11.29 < 3 c0; "
                "at w = 1 the quadratic cost is not "
                "monotone in c (above 3 c0 at c = 1/10, equal at 1/5, above at 6/25)", ok))
    return out


def checks_off_grid():
    """Off-grid trials on the orbit of the memoryless proposition (mu = 1, c = 1/4): E(t) = -3t/4 + 13t^2/6.
    - Decision only: E(1/3) = -1/108 lies in the window (-h(b - h)/2, h(h - a)/2] with a = 1/4, b = 1/2, hence
      E(1/4) <= -5/288 and E(1/2) >= 1/36 on every compatible function; the window contains exactly the h in
      (3/10, 3/8] among those tried.
    - Pair (step, value): for every first trial h != 1/4 the function with the deformation B((t - a)/delta)
      coincides with p at 0, h, b, has a value lower by delta^2/8 at a, still allows a and rejects b; the
      curvature stays in [10/3, 29/6] because -4 <= B'' <= 8."""
    a, b, c = Fr(1, 4), Fr(1, 2), Fr(1, 4)
    p = lambda t: -t + Fr(13, 6) * t * t
    E = lambda t: p(t) + c * t
    h = Fr(1, 3)
    ok = E(h) == Fr(-1, 108) and -h * (b - h) / 2 < E(h) <= h * (h - a) / 2 \
        and a * E(h) / h - a * (h - a) / 2 == Fr(-5, 288) and b * E(h) / h + b * (b - h) / 2 == Fr(1, 36)
    for i in range(101, 200):
        t = Fr(i, 400)
        ok = ok and ((-t * (b - t) / 2 < E(t) <= t * (t - a) / 2) == (Fr(3, 10) < t <= Fr(3, 8)))
    out = [("off grid, decision only: a trial at 1/3 certifies the step 1/4 on the orbit", ok)]

    def deformed(t, delta):
        v = (t - a) / delta
        return p(t) - delta ** 2 / 8 * max(Fr(0), 1 - v * v) ** 2

    ok = True
    for h in (Fr(1, 1000), a - Fr(1, 10 ** 8), a + Fr(1, 10 ** 8), Fr(1, 3), Fr(3, 8), b, Fr(1), Fr(100)):
        delta = min(a, b - a, abs(h - a)) / 2
        ok = ok and delta > 0 and all(deformed(t, delta) == p(t) for t in (Fr(0), h, b)) \
            and p(a) - deformed(a, delta) == delta ** 2 / 8 \
            and deformed(a, delta) + c * a < 0 < deformed(b, delta) + c * b
    ok = ok and 1 <= Fr(13, 3) - Fr(8, 8) and Fr(13, 3) + Fr(4, 8) <= 7
    out.append(("off grid, pair (step, value): one trial is not enough for any h; P stays optimal", ok))
    return out


def checks_tables():
    """Tables 9 (pieces) and 10 (octave) of the paper, transcribed in tables/table9.csv and tables/table10.csv,
    coincide with the summaries and with the files: endpoints, cycle, s, r and the threshold of the piece, which
    must be the largest integer that separates. Table 4 (moderate kappa, tables/table4.csv) coincides with
    MODERATE_CASES and with the certificate files."""
    import csv
    import json
    ok = True
    for table, summary, dict_key, column, scale in (("table9.csv", "exact/kappa_interval.json", "L", "kappa", 1),
                                                    ("table10.csv", "exact/theta_octave.json", "u", "theta", 7)):
        try:
            d = json.load(open(ROOT / summary))
            rows = list(csv.DictReader(open(ROOT / "tables" / table)))
        except OSError:
            return [(f"Tables 4, 9 and 10: tables/{table} or {summary} missing", False)]
        ok = ok and len(rows) == len(d["pieces"])
        for row, t in zip(rows, d["pieces"]):
            a, b, cycle = row[f"{column}_min"], row[f"{column}_max"], row["witness_R"]
            s, r, W = row["s"], row["memory_r"], row["w_max"]
            c = json.load(open(ROOT / t["certificate"]))
            g = json.load(open(ROOT / t["witness"]))
            levels = [it.split(",") for it in g["cycle"].split("|")]
            m, p = sum(len(it) for it in levels), len(levels)
            rho, rr = Fr(g["s"]) ** 2, Fr(c["r"])
            ok = ok and (Fr(a), Fr(b)) == tuple(Fr(v) * scale for v in t[dict_key]) \
                and cycle == "".join("UABCD"[int(it[-1])] for it in levels) \
                and Fr(s) == Fr(t["s"]) == Fr(g["s"]) and Fr(r) == Fr(t["r"]) == rr \
                and int(W) == int(t["W"]) and exceeds(rho, rr, m, p, int(W)) and not exceeds(rho, rr, m, p, int(W) + 1)
    # Table 4 (moderate kappa): rows = MODERATE_CASES = certificate files
    try:
        rows = list(csv.DictReader(open(ROOT / "tables" / "table4.csv")))
    except OSError:
        return [("Tables 4, 9 and 10: tables/table4.csv missing", False)]
    ok = ok and len(rows) == len(MODERATE_CASES)
    for row, instance in zip(rows, MODERATE_CASES):
        rho, rr, _, _ = moderate_case(instance[0], instance[1], instance[2])
        ok = ok and (int(row["kappa_min"]), int(row["kappa_max"]), int(row["j"]), int(row["w_max"]),
                     Fr(row["ratio_w1_above"])) == instance and Fr(row["memory_r"]) == rr
    return [("Tables 4, 9 and 10 of the paper (tables/) = summaries = certificate and witness files (33 + 4 rows)", ok)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processes", type=int, default=4)
    a = ap.parse_args()
    tasks = [[PY, "exact/verify_certificate.py", str(p.relative_to(ROOT))]
             for p in sorted((ROOT / "exact").rglob("certificate_*.json"))]
    tasks += [[PY, "exact/verify_witness.py", str(p.relative_to(ROOT))]
              for p in sorted((ROOT / "exact").rglob("witness_*.json"))]
    tasks.append([PY, "exact/quadratic.py"])
    tasks += [[PY, "exact/searches/verify_quadratics.py"], [PY, "exact/searches/verify_quadratics_sturm.py"],
              [PY, "exact/searches/verify_interval.py"], [PY, "exact/searches/verify_c.py"],
              [PY, "exact/searches/verify_c_extended.py"], [PY, "exact/searches/verify_c_windows.py"],
              [PY, "exact/searches/verify_c_windows_sturm.py"], [PY, "exact/searches/verify_alternation.py"],
              [PY, "exact/searches/verify_classification.py"]]
    failures = 0
    missing = [f for f in REQUIRED if not (ROOT / f).exists()]
    print(f"[{'ok' if not missing else 'FAILED'}] {len(REQUIRED)} required files present"
          + (f"; missing: {', '.join(missing)}" if missing else ""))
    failures += bool(missing)
    with ThreadPoolExecutor(a.processes) as ex:
        for cmd, (ok, last) in zip(tasks, ex.map(execute, tasks)):
            name = cmd[2] if len(cmd) > 2 else cmd[1]
            print(f"[{'ok' if ok else 'FAILED'}] {name}: {last.strip()[:110]}", flush=True)
            failures += not ok
    checks = (checks_rational() + checks_real_prices() + checks_theta() + checks_octave()
              + checks_interval() + checks_large_kappa() + checks_moderate_kappa()
              + checks_below_seven() + checks_c_and_caps() + checks_same_iterates()
              + checks_minimax() + checks_off_grid() + checks_search_T() + checks_tables())
    for name, ok in checks:
        print(f"[{'ok' if ok else 'FAILED'}] {name}")
        failures += not ok
    r = subprocess.run([PY, "certificates/comparison.py"], cwd=ROOT, capture_output=True, text=True)
    equal = r.returncode == 0 and r.stdout == (ROOT / "certificates" / "comparison.csv").read_text()
    print(f"[{'ok' if equal else 'FAILED'}] certificates/comparison.csv regenerated identical")
    failures += not equal
    print(f"\n{'ALL VERIFIED' if failures == 0 else f'{failures} CHECKS FAILED'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
