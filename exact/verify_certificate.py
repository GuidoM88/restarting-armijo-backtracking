"""Independent verification of an exact certificate saved by certificate.py.

Rebuilds from scratch, with sympy and rational numbers, the steps of every transition
(from their names, such as "1R 2A") and all the constraints of the PEPs, and checks:
- that the transitions are exactly the possible ones of the rule, and that the
  windows of the potentials and of the decrease blocks are all the compatible
  sequences of length k - 1 and k;
- that the metadata are those of the theorem (0 < mu < L, c = 1/4, positivity > 0) and that
  the declared factors are consistent with the mode: r per iteration, q^(trials + w)
  per unit of cost, or, in mode kappa7, mu = 1, L = 7 with 9/16 (and 13/28 for the
  restart transition with 4 trials);
- for every block: multipliers >= 0, exact equality on the values of f and
  positive semidefinite dual matrix S (S u = 0 on the declared kernel and positive
  leading principal minors on the complement).
Finally it prints the bound on the cost per decade that the certificate proves.

Usage: python exact/verify_certificate.py exact/certificate_memory_L7.json
"""
import json
import math
import sys

import sympy as sp

R = sp.Rational


def levels(name):
    """'1R 2A' -> list of the levels tried [1, 2]."""
    return [int(tok[:-1]) for tok in name.split()]


def expected_transitions(rule, L, c, mu):
    threshold = 2 * (1 - c) / L                  # steps <= threshold: always accepted
    jmax = 0
    while R(1, 2 ** jmax) > threshold:
        jmax += 1
    # a step t > 2(1 - c)/mu is never accepted (strong convexity), except at the minimum
    acceptable = lambda l: R(1, 2 ** l) <= 2 * (1 - c) / mu
    states = [0] if rule == "restart" else list(range(max(1, jmax)))
    return {tuple(range(s, l + 1)) for s in states for l in range(s, jmax + 1) if acceptable(l)}, jmax


def following(rule, name):
    return 0 if rule == "restart" else max(levels(name)[-1] - 1, 0)


def compatible(rule, names, seq_length):
    out = [(n,) for n in names]
    for _ in range(seq_length - 1):
        out = [s + (n,) for s in out for n in names if levels(n)[0] == following(rule, s[-1])]
    return set(out)


def geometry(names):
    lists = [[R(1, 2 ** l) for l in levels(nm)] for nm in names]
    n = 2 + sum(len(p) for p in lists)
    X, Gr = sp.zeros(n, n), sp.zeros(n, n)
    X[1, 0] = 1
    Gr[1, 1] = 1
    armijo, starts, current, k = [], [], 1, 2
    for steps in lists:
        starts.append(current)
        for i, t in enumerate(steps):
            X[k, :] = X[current, :] - t * Gr[current, :]
            Gr[k, k] = 1
            armijo.append((current, k, t, i == len(steps) - 1))
            k += 1
        current = k - 1
    return X, Gr, armijo, starts


def constraint(tag, X, Gr, armijo, mu, L, c):
    """Matrix C and vector b of the constraint with the given label ('int|i|j', 'rej|ic|ip', ...)."""
    kind, i, j = tag.split("|")
    i, j = int(i), int(j)
    n = X.shape[0]
    if kind == "int":
        dx = (X[i, :] - X[j, :]).T
        dg = (Gr[i, :] - Gr[j, :]).T
        gj = Gr[j, :].T
        coef = 1 / (2 * (1 - mu / L))
        Cm = (gj * dx.T + dx * gj.T) / 2 + coef * (dg * dg.T / L + mu * dx * dx.T
                                                   - mu / L * (dg * dx.T + dx * dg.T))
        b = sp.zeros(n, 1)
        b[j] += 1
        b[i] -= 1
        return Cm, b
    t = next(tt for ic, ip, tt, _ in armijo if (ic, ip) == (i, j))
    acc = next(a for ic, ip, _, a in armijo if (ic, ip) == (i, j))
    assert (kind == "acc") == acc, f"Armijo constraint with the wrong sign: {tag}"
    s = 1 if acc else -1
    g = Gr[i, :].T
    b = sp.zeros(n, 1)
    b[j] += s
    b[i] -= s
    return s * c * t * g * g.T, b


def semidefinite(S, kernel):
    n = S.shape[0]
    for u in kernel:
        if S * u != sp.zeros(n, 1):
            return False
    comp = []
    for i in range(n):
        e = sp.zeros(n, 1)
        e[i] = 1
        if sp.Matrix.hstack(*(list(kernel) + comp + [e])).rank() > len(kernel) + len(comp):
            comp.append(e)
    B = sp.Matrix.hstack(*comp)
    M = B.T * S * B
    return all(M[:k, :k].det() > 0 for k in range(1, M.shape[0] + 1))


def main(route):
    d = json.load(open(route))
    rule, k, mode = d["rule"], int(d["k"]), d["mode"]
    mu, L, c, pos = (R(d[x]) for x in ("mu", "L", "c", "positivity"))
    names = d["transitions"]
    rates = {n: R(v) for n, v in d.get("rates", {}).items()}
    pairs = None
    if mode in ("factors_per_pair", "threshold_T"):  # the factor also depends on the previous transition
        pairs = {(a, b): R(v) for a, row in zip(names, d["factors_per_pair"]) for b, v in zip(names, row)}
        rates = {n: pairs[(names[0], n)] for n in names}
    assert 0 < mu < L and c == R(1) / 4, "metadata: 0 < mu < L and c = 1/4 are required"
    assert pos > 0, "metadata: nonpositive positivity coefficient"
    if mode in ("factors_per_pair", "threshold_T"):
        assert "beta" in d and "t0" in d, "metadata: beta and t0 are required"
    assert R(d.get("beta", "1/2")) == R(1, 2) and R(d.get("t0", "1")) == 1, \
        "metadata: the geometry of the verifier uses the grid 2^-j (t0 = 1, beta = 1/2)"
    assert k >= 2 and mode in ("iteration", "cost", "kappa7", "factors_per_pair", "threshold_T"), "metadata: invalid k or mode"

    # 1. coverage and consistency of the factors
    expected_items, jmax = expected_transitions(rule, L, c, mu)
    assert {tuple(levels(n)) for n in names} == expected_items, "transitions do not match"
    for n in names:
        lv = levels(n)
        assert lv == list(range(lv[0], lv[-1] + 1)), f"invalid name: {n}"
        assert n in rates and 0 < rates[n] < 1
    if mode == "iteration":
        r = R(d["r"])
        assert all(v == r for v in rates.values())
    elif mode == "cost":
        q, w = R(d["q"]), R(d["w"])
        assert w > 0 and w.denominator == 1, "mode cost: the price must be a positive integer"
        assert all(rates[n] == q ** (len(levels(n)) + w) for n in names)
    elif mode == "factors_per_pair":    # searches P and T at kappa = 7 on the iterates of restarting
        assert rule == "restart" and mu == 1 and L == 7 and d["search"] in ("P", "T")
        level = lambda n: levels(n)[-1]
        if d["search"] == "P":           # factors 9/16 on levels 0, 1, 2 and (9/16)^(3/2) on level 3
            assert all(pairs[(a, b)] == (R(27, 64) if level(b) == 3 else R(9, 16)) for a, b in pairs)
        else:                             # factor q^(m + w) with m(p, j) = 1 + |j - p| + [0 < j <= p] trials of T
            q, w = R(d["q"]), R(d["w"])
            assert w > 0 and w.denominator == 1, "mode T: integer price"
            m = lambda p, j: 1 + abs(j - p) + int(0 < j <= p)
            assert 0 < q < 1 and all(pairs[(a, b)] == q ** (m(level(a), level(b)) + w) for a, b in pairs)
    elif mode == "threshold_T":    # T at a price W = a/b: rho <= (9/16)^((m + W)/(2 + W)) on every pair
        assert rule == "restart" and mu == 1 and L == 7 and d["search"] == "T"
        price = R(d["w"])
        assert price > 0
        level = lambda n: levels(n)[-1]
        m = lambda p, j: 1 + abs(j - p) + int(0 < j <= p)
        a_w, b_w = price.numerator, price.denominator
        assert all(pairs[(x, y)] ** (2 * b_w + a_w) <= R(9, 16) ** (m(level(x), level(y)) * b_w + a_w)
                   for x, y in pairs)
    else:                       # kappa7: the printed theorem holds only with these factors
        assert mu == 1 and L == 7, "mode kappa7 with mu other than 1 or L other than 7"
        for n in names:
            expected = R(13, 28) if (rule == "restart" and len(levels(n)) == 4) else R(9, 16)
            assert rates[n] == expected, f"mode kappa7: factor {rates[n]} for {n}, expected {expected}"
    pot = {tuple(p["window"]): (sp.Matrix([-sum(R(v) for v in p["a"])] + [R(v) for v in p["a"]]),
                                sp.Matrix([[R(v) for v in row] for row in p["Q"]]))
           for p in d["potentials"]}
    assert set(pot) == compatible(rule, names, k - 1), "incomplete windows of the potentials"
    assert all(Qm.is_symmetric() for _, Qm in pot.values())

    # 2. blocks
    expected_values = {("pos", W) for W in pot} | {("decr", S) for S in compatible(rule, names, k)}
    seen = set()
    for block in d["blocks"]:
        kind, W = block["kind"], tuple(block["window"])
        seen.add((kind, W))
        X, Gr, arm, starts = geometry(W)
        n = X.shape[0]
        if kind == "pos":
            fv, Qm = pot[W]
            Phi = -Qm
            phiF = -fv
            phiF[n - 1] += pos
            phiF[0] -= pos
        else:
            f1, Q1 = pot[W[:-1]]
            f2, Q2 = pot[W[1:]]
            n1 = Q1.shape[0]
            s = starts[1]
            P1 = sp.eye(n)[:, :n1]
            P2 = sp.Matrix.hstack(X[s, :].T, Gr[s, :].T, *[Gr[j, :].T for j in range(s + 1, n)])
            idx1 = list(range(n1))
            idx2 = [0, s] + list(range(s + 1, n))
            rho = pairs[(W[-2], W[-1])] if pairs else rates[W[-1]]
            Phi = P2 * Q2 * P2.T - rho * P1 * Q1 * P1.T
            phiF = sp.zeros(n, 1)
            for i, j in enumerate(idx2):
                phiF[j] += f2[i]
            for i, j in enumerate(idx1):
                phiF[j] -= rho * f1[i]
        S, F = -Phi, sp.zeros(n, 1)
        for tag, amount in block["multipliers"].items():
            lam = R(amount)
            assert lam >= 0, f"negative multiplier in {kind} {W}"
            Cm, b = constraint(tag, X, Gr, arm, mu, L, c)
            S += lam * Cm
            F += lam * b
        assert F == phiF, f"equality on f violated in {kind} {W}"
        assert S.is_symmetric()
        kernel = [sp.Matrix([R(v) for v in u]) for u in block["kernel"]]
        assert semidefinite(S, kernel), f"matrix not semidefinite in {kind} {W}"
    assert seen == expected_values, f"missing blocks: {len(expected_values - seen)}"

    # 3. what it proves
    print(f"{route}: {len(seen)} blocks verified in exact arithmetic "
          f"({rule}, mu = {mu}, L = {L}, k = {k}, mode {mode})")
    if mode == "iteration":
        cpd = math.ceil(math.log(10) / -math.log(float(r)) * 1e5) / 1e5     # rounded up
        sentence = (f"D_memory(w) <= (2 + w) * {cpd:.5f} for every w > 0" if rule == "memory"
                    else f"contraction per iteration <= {r}")
        print(f"   factor per iteration r = {r} = {float(r):.7f}: {sentence}")
    elif mode == "cost":
        print(f"   q = {q} at w = {w}: D_{rule}({w}) <= ln10 / ln(1/q) = "
              f"{math.ceil(math.log(10) / -math.log(float(q)) * 1e4) / 1e4:.4f}")
    elif mode == "factors_per_pair" and d["search"] == "P":
        print("   factors 9/16 on levels 0, 1, 2 and 27/64 = (9/16)^(3/2) on level 3; with the trials of P "
              "(2, 2, 2, 3): D_P(w) <= (2 + w) ln10 / ln(16/9) for every w > 0")
    elif mode == "threshold_T":
        print(f"   T at w = {price}: factors <= (9/16)^((m + w)/(2 + w)) on all pairs: "
              f"D_T({price}) <= (2 + {price}) ln10 / ln(16/9)")
    elif mode == "factors_per_pair":
        print(f"   T, q = {q} at w = {w}: D_T({w}) <= ln10 / ln(1/q) = "
              f"{math.ceil(math.log(10) / -math.log(float(q)) * 1e5) / 1e5:.5f}")
    else:
        print(f"   factors {sorted(set(map(str, rates.values())))}: exact theorem at kappa = 7")


if __name__ == "__main__":
    main(sys.argv[1])
