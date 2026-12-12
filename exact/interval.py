"""kappa in [7, 10] with t0 = 1/mu, on shorter pieces: separation for higher prices w.

With mu = 1 and first trial 1, on a piece [L_a, L_b] the inclusions
    F_{1, L_a}  ⊆  F_{1, L}  ⊆  F_{1, L_b}     for every L in [L_a, L_b]
hold: the restart witness is computed at L_a, the memory certificate at L_b
(exact/pieces.py explains why this suffices). The corollary with three pieces holds for w <= 4;
with shorter pieces the common threshold rises (to w <= 7 with 17 pieces).

Phases:
  python exact/interval.py explore [cache.json] > table.csv
  python exact/interval.py exact [table.csv]   # exact files in exact/interval/ and summary
                                                # exact/kappa_interval.json
"""
import json
import sys
from fractions import Fraction as Fr
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "exact"))
import pieces as T  # noqa: E402

# step 1/4, halved between 7.5 and 8.75 where the threshold is lower
ENDPOINTS = ([Fr(28 + i, 4) for i in range(2)] + [Fr(60 + i, 8) for i in range(10)]
             + [Fr(35 + i, 4) for i in range(6)])
CYCLES = ("B", "C", "BC", "BBC", "BCC")


def pieces_kappa():
    return [(La, Lb, (Fr(1), Lb), (Fr(1), La)) for La, Lb in zip(ENDPOINTS, ENDPOINTS[1:])]


def best_certificate(entry, Lb):
    """If exact/ already has a per-iteration memory certificate in F_{1, L_b} with smaller r
    (for example a three-step one, as at L = 17/2), the piece uses it."""
    for p in sorted((ROOT / "exact").glob("certificate_memory_L*.json")):
        d = json.load(open(p))
        if d["mode"] == "iteration" and Fr(d.get("mu", "1")) == 1 and Fr(d["L"]) == Lb \
                and Fr(d["r"]) < Fr(entry["r"]):
            entry.update(certificate=str(p.relative_to(ROOT)), r=d["r"])
            entry["W"] = T.exact_threshold(entry)


def main():
    phase = sys.argv[1] if len(sys.argv) > 1 else "explore"
    pieces = pieces_kappa()
    rows = (T.read_table(sys.argv[2]) if phase == "exact" and len(sys.argv) > 2
            else T.explore(pieces, cycles=CYCLES, cache=sys.argv[2] if len(sys.argv) > 2 else None))
    if phase != "exact":
        return
    classes = {(a, b): (cc, cw) for a, b, cc, cw in pieces}
    entries = []
    for a, b, r, cycle, s, _ in rows:
        entry = T.exact(*classes[(a, b)], r, cycle, s, "exact/interval")
        best_certificate(entry, b)
        entry["L"] = [str(a), str(b)]
        entries.append(entry)
        print(f"kappa in [{float(a):g}, {float(b):g}]: r = {entry['r']}, {cycle} with s = {entry['s']}, "
              f"W = {entry['W']}", flush=True)
    W = min(v["W"] for v in entries)
    (ROOT / "exact" / "kappa_interval.json").write_text(json.dumps({"W": W, "pieces": entries}, indent=1))
    print(f"separation on all of [7, 10] for 0 < w <= {W}")


if __name__ == "__main__":
    main()
