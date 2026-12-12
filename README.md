# The worst-case cost of restarting Armijo backtracking

Software and data for the paper *The worst-case cost of restarting Armijo backtracking* by Guido Morgante.

Gradient descent with Armijo backtracking pays one function evaluation per trial step. The paper compares, in the worst case over smooth strongly convex functions, two choices of the first trial: restarting from a fixed cap, and starting one backtracking step above the previously accepted step (memory). Costs are measured per decade of accuracy, with one unit per function value and *w* > 0 per gradient. Several results rest on computer-assisted proofs: rational Lyapunov certificates give upper bounds and self-similar trajectories (witnesses) give lower bounds. This repository contains these certificates and witnesses, the programs that found them, verifiers in exact rational arithmetic, and the numerical experiments of Section 4.

## Verifying the results

Python 3.11 or later. The exact verification needs only SymPy and mpmath:

```sh
pip install sympy==1.14.0 mpmath==1.3.0
python verify.py
```

It runs 158 checks in three to five minutes on four cores (`--processes N` sets the number of processes), prints `ALL VERIFIED` at the end and exits with code 0 only if every check passes. It checks

- the 61 Lyapunov certificates `exact/**/certificate_*.json` with `exact/verify_certificate.py`;
- the 45 self-similar witnesses `exact/**/witness_*.json` with `exact/verify_witness.py`;
- the exact lower bound at κ = 7 (`exact/quadratic.py`);
- the polynomial certificates on quadratics and the constructions of Proposition 13 to Corollary 18 (`exact/searches/verify_*.py`);
- the rational and interval-arithmetic inequalities used in the proofs;
- `certificates/comparison.csv` (the source of Tables 2 and 3 of the paper) against a fresh computation;
- Tables 4, 9 and 10 of the paper, transcribed in [`tables/`](tables/), against the certificate and witness files.

The verifiers are separate from the programs that generated the data.

The experiments of Section 4 need NumPy and SciPy:

```sh
pip install numpy==2.5.3 scipy==1.18.1
python experiments/check.py
```

It reruns the experiments, compares their output with the stored CSV files and checks Tables 6–8 of the paper, transcribed in [`tables/`](tables/), against them; it ends with `EXPERIMENTS REPRODUCED`. [`requirements.txt`](requirements.txt) pins every version used, including CVXPY, Clarabel and SCS for the numerical search of certificates and witnesses, and Matplotlib for the figures.

## Layout

| Folder | Content | Paper |
| --- | --- | --- |
| [`exact/`](exact/) | rational certificates and witnesses, their generators and verifiers | Section 3, Appendix A |
| [`exact/searches/`](exact/searches/) | the searches P and T: certificates, witnesses and polynomial certificates on quadratics | Section 3.3 |
| [`certificates/`](certificates/) | numerical Lyapunov certificates and the comparison table | Section 3.6 |
| [`analysis/`](analysis/) | numerical lower bounds from periodic cycles | Section 3.6 |
| [`theta/`](theta/) | the cap at κ = 7: numerical scan and generator of the pieces of Theorem 20 | Section 3.5 |
| [`experiments/`](experiments/) | finite-precision experiments | Section 4 |
| [`tables/`](tables/) | the values of Tables 4 and 6–10, checked by the two scripts above | Tables 4, 6–10 |
| [`figures/`](figures/) | scripts that draw the figures from the data files | Figures 1 and 2 |

## Figures

`python figures/searches.py` and `python figures/ratios.py` draw Figures 1 and 2 of the paper (`figures/searches.pdf` and `figures/ratios.pdf`) from the data files in `exact/`.

## Citation

```bibtex
@misc{morgante2026restarting,
  author = {Guido Morgante},
  title  = {The worst-case cost of restarting {Armijo} backtracking},
  year   = {2026},
  note   = {Preprint}
}
```

## License

MIT, see [LICENSE](LICENSE).
