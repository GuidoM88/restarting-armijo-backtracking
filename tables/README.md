# Tables of the paper

The values of the tables of the paper that the scripts check, as printed in the paper, one CSV file per table. Fractions are written as in the paper (for example `5759/10000`), and so are the values of c (`1/4`, `10^-4`).

| File | Table | Columns | Checked by |
| --- | --- | --- | --- |
| `table4.csv` | Table 4: moderate κ | κ interval, j, factor r of the memory certificate, certified lower bound on D_R/D_M at w = 1, largest separating price | `verify.py` |
| `table6.csv` | Table 6: median paired cost ratios | problem, κ, c, the five median ratios, the numbers of starts at which T costs less than, the same as, or more than M | `experiments/check.py` |
| `table7.csv` | Table 7: trials per iteration | problem, κ, c, median trials per iteration of R, M, P and T, median ratio of the iterations of R and M | `experiments/check.py` |
| `table8.csv` | Table 8: sensitivity to the data | data set, median of C_T/C_M at w = 1 and w = 4 for each c | `experiments/check.py` |
| `table9.csv` | Table 9: pieces of [7, 10] | κ interval, restarting witness, its scale s, factor r of the memory certificate, window, largest separating price | `verify.py` |
| `table10.csv` | Table 10: pieces of the octave θ ∈ [7, 14] | θ interval, restarting witness, s, r, largest separating price | `verify.py` |

`verify.py` checks Tables 4, 9 and 10 against the certificate and witness files in `exact/` and their summaries `exact/kappa_interval.json` and `exact/theta_octave.json`, including that each price is the largest integer at which the certified bounds separate. `experiments/check.py` checks Tables 6–8 against the CSV files in `experiments/`.
