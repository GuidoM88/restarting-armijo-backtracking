"""The whole octave theta in [7, 14] at kappa = 7, in exact arithmetic, on pieces.

With t0 = u / mu the normalized class is F_{u, 7u} (first trial 1), theta = 7u, u in [1, 2].
On a piece [u_a, u_b] the inclusions
    F_{u_b, 7 u_a}  ⊆  F_{u, 7u}  ⊆  F_{u_a, 7 u_b}     for every u in [u_a, u_b]
hold: the memory certificate is computed in F_{u_a, 7 u_b}, the restart witness in
F_{u_b, 7 u_a} (exact/pieces.py explains why this suffices).

Phases:
  python theta/octave.py explore [cache.json] > table.csv   # numerical: r, best cycle, threshold W
  python theta/octave.py exact [table.csv]     # exact files in exact/octave/ and summary
                                               # exact/theta_octave.json with the common threshold W
The exact files are verified with exact/verify_certificate.py and verify_witness.py;
verify.py also checks the summary (coverage, classes, inequalities).
"""
import json
import sys
from fractions import Fraction as Fr
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "exact"))
import pieces as T  # noqa: E402

# endpoints in u = theta / 7: step 1/16
U = [Fr(16 + i, 16) for i in range(17)]


def pieces_octave():
    """(theta_a, theta_b, class of the certificate, class of the witness) for each piece."""
    return [(7 * ua, 7 * ub, (ua, 7 * ub), (ub, 7 * ua)) for ua, ub in zip(U, U[1:])]


def main():
    phase = sys.argv[1] if len(sys.argv) > 1 else "explore"
    pieces = pieces_octave()
    if phase == "exact" and len(sys.argv) > 2:
        rows = T.read_table(sys.argv[2])
    else:
        rows = T.explore(pieces, cache=sys.argv[2] if len(sys.argv) > 2 else None)
    if phase != "exact":
        return
    classes = {(a, b): (cc, cw) for a, b, cc, cw in pieces}
    entries = []
    for a, b, r, cycle, s, _ in rows:
        entry = T.exact(*classes[(a, b)], r, cycle, s, "exact/octave")
        entry["u"] = [str(a / 7), str(b / 7)]
        entries.append(entry)
        print(f"theta in [{float(a):g}, {float(b):g}]: r = {entry['r']}, {cycle} with s = {entry['s']}, "
              f"W = {entry['W']}", flush=True)
    W = min(v["W"] for v in entries)
    (ROOT / "exact" / "theta_octave.json").write_text(json.dumps({"W": W, "pieces": entries}, indent=1))
    print(f"separation on the whole octave for 0 < w <= {W}")


if __name__ == "__main__":
    main()
