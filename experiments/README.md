# Finite-precision experiments

The experiments of Section 4 of the paper, in double precision with NumPy and SciPy. They concern typical instances, not worst cases.

## Setup

- Cap t0 = 1/μ, β = 1/2, w = 1; each run stops at the first relative gap ≤ 10⁻⁸. The 50 starting points (seed 416) are shared by all searches; c = 1/4 and c = 10⁻⁴.
- Least squares: f(x) = ½ Σ λ_i x_i² in dimension 32, with eigenvalues equispaced on a logarithmic scale between 1 and κ, for κ = 20, 50, 100.
- Regularized logistic regression: n = 500 Gaussian examples in dimension 50 (data seed 7) and λ = L_data/(κ − 1), so that μ = λ and L ≤ κλ; κ bounds the condition number from above. The minimum is computed with Newton's method.
- The cost N_f + w N_g leaves out the initial evaluation, which is the same for all searches. The paper counts it (Proposition 33); adding it moves the median ratios by at most 0.007.
- A run that reaches the iteration limit without the requested accuracy raises an error; this never happens.

## Scripts

| Script | Output | Paper |
| --- | --- | --- |
| `compare_searches.py` | `compare_searches.csv` | Tables 6 and 7 |
| `logistic_sensitivity.py` | `logistic_sensitivity.csv` | Table 8 |
| `least_squares.py` | `least_squares.csv` | independent implementation of R and M on least squares |
| `check.py` | | checks all of the above and Tables 6–8 |

`compare_searches.py` runs the four searches of Algorithm 2 (R, M, P and T) on both problems and checks, run by run, that P and T accept the same levels as R (columns `P_iterates_of_R` and `T_iterates_of_R`). The other columns are the medians of the paired cost ratios (`R/M` is the median of the 50 ratios C_R/C_M); the numbers of starts at which T costs less than, the same as, or more than M (`T_wins`, `ties`, `M_wins`); the minimum and maximum of C_R/C_M; the median ratio of the numbers of iterations of R and M (`iterations_R/M`, the same for P and T); and the medians of the trials per iteration N_f/N_g (`trials_R` to `trials_T`). The searches do not depend on w, so the counts of a run give its cost at every price. The last three columns use this to compare R and M: `M_fewer_gradients` and `M_more_gradients` count the starts at which M uses fewer or more gradients than R, and `threshold_w_R/M` is the largest v such that M costs strictly less than R at every start for every 0 < w < v (`inf` if this holds at every price).

`logistic_sensitivity.py` repeats the comparison of T and M on logistic regression at κ = 100 with the data seeds 0 to 9 (seed 7 is that of `compare_searches.py`), with the same starts, stopping rule and cost. The costs at w = 4 reweight the counts of the same runs.

## Running

```sh
python experiments/least_squares.py > experiments/least_squares.csv
python experiments/compare_searches.py > experiments/compare_searches.csv
python experiments/logistic_sensitivity.py > experiments/logistic_sensitivity.csv
python experiments/check.py
```

Each script runs in a few seconds. `check.py` reruns the three scripts and compares their output with the stored CSV files line by line. It also checks that P and T reproduce the iterates of R in every run and that no run stops short of the requested accuracy, that the two implementations of R and M on least squares give the same minimum, median and maximum of C_R/C_M, and that Tables 6–8 of the paper, transcribed in `tables/table6.csv`, `table7.csv` and `table8.csv`, match the CSV files cell by cell. It ends with `EXPERIMENTS REPRODUCED`. Other versions of NumPy or BLAS may change a few digits through rounding; the script lists any difference.

For simplicity the scripts keep every trial point of an iteration and the history of the levels. An implementation with O(d) memory, as in Proposition 33, keeps only the last admissible trial and the current trial point.
