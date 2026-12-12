"""Regenerates with SciPy (a linear program) the six spectral certificates of quadratics_T_c_extended.json, which extend
Proposition 16 to 1/5 <= c <= 9/40, and verifies them with exact/searches/verify_c_extended.py. Different solutions
prove the same factors; the script reports whether the file obtained is identical to the stored one.

Usage, from the repository root:  OPENBLAS_NUM_THREADS=1 python exact/searches/generate_c_extended.py output.json
"""
import argparse
import json
from fractions import Fraction as F
from pathlib import Path
from tempfile import TemporaryDirectory

from generate_c import generate
from verify_c_extended import FOLDER, ENDPOINTS, main as verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    data = {"unit_cost": [generate(a, b, F(1), 2, None) for a, b in zip(ENDPOINTS, ENDPOINTS[1:])],
            "gradient_count": generate(ENDPOINTS[0], ENDPOINTS[-1], None, 2, None)}
    txt = (json.dumps(data, indent=2) + "\n").encode("utf-8")
    reference = FOLDER / "quadratics_T_c_extended.json"
    stored = reference.read_bytes() if reference.is_file() else None
    with TemporaryDirectory(dir=output.parent) as folder:
        candidate = Path(folder) / "certificates.json"
        candidate.write_bytes(txt)
        verify(candidate)
        candidate.replace(output)
    if stored is None:
        print("file generated and verified")
    elif txt == stored:
        print("identical to the stored file")
    else:
        print("different from the stored file, but verified: it proves the same factors")


if __name__ == "__main__":
    main()
