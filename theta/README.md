# The cap at κ = 7

Here κ = 7 is fixed and the cap t0 varies over an octave, t0 ∈ [1, 2) with μ = 1, that is θ = t0 L ∈ [7, 14). Multiplying f by t0 and dividing the steps by t0 leaves iterates and tests unchanged, so (μ, L, t0) is equivalent to (t0 μ, t0 L, 1).

## Numerical scan (`scan.py`, `results.csv`)

Section 3.5 quotes these point estimates. Upper bounds come from two-step certificates (`certificates/`), corrected with the primal check; lower bounds from the best self-similar witness among the reachable cycles of period 1 and 2. Cycles that the rule cannot reach are excluded analytically, cycles without a witness are discarded, and every row is validated against these rules. Endpoints are rounded outwards.

| θ | w | Memory | Restarting | Ratio | Witness | Validated |
| ---: | ---: | --- | --- | --- | --- | --- |
| 7 | 1 | $3c_0 = 12.00588\ldots$ | $4c_0 = 16.00784\ldots$ | $4/3$ | B | exact |
| 7 | 2 | $4c_0 = 16.00784\ldots$ | $5c_0 = 20.00980\ldots$ | $5/4$ | B | exact |
| 7.875 | 1 | 10.936–11.881 | 14.582–17.124 | 1.227–1.566 | B | yes |
| 7.875 | 2 | 14.582–15.841 | 18.228–21.159 | 1.150–1.451 | B | yes |
| 8.75 | 1 | 10.292–11.531 | 14.005–16.897 | 1.214–1.642 | BC | yes |
| 8.75 | 2 | 13.723–15.375 | 17.153–20.767 | 1.115–1.514 | B | yes |
| 9.625 | 1 | 10.603–11.108 | 15.905–16.630 | 1.431–1.569 | BC | yes |
| 9.625 | 2 | 14.138–14.810 | 19.439–20.366 | 1.312–1.441 | BC | yes |
| 10.5 | 1 | 10.573–10.804 | 15.860–17.020 | 1.468–1.610 | BC | yes |
| 10.5 | 2 | 14.097–14.405 | 19.384–20.760 | 1.345–1.473 | BC | yes |
| 11.375 | 1 | 10.173–10.670 | 15.260–17.926 | 1.430–1.762 | BC | yes |
| 11.375 | 2 | 13.564–14.227 | 18.651–21.734 | 1.311–1.603 | BC | yes |
| 12.25 | 1 | 9.933–11.381 | 16.030–19.793 | 1.408–1.993 | C | yes |
| 12.25 | 2 | 13.244–15.175 | 19.236–23.869 | 1.267–1.803 | C | yes |
| 13.125 | 1 | 10.707–12.149 | 17.846–20.360 | 1.469–1.902 | C | yes |
| 13.125 | 2 | 14.277–16.198 | 21.415–24.474 | 1.322–1.715 | C | yes |

At θ = 7 the table gives the exact values of Theorem 5 (c0 = ln 10 / ln(16/9)); the CSV keeps the numerical estimates. At every θ, for w = 1 and w = 2, the lower bound for restarting exceeds the upper bound for memory; the ratio is at least 1.214 at w = 1 and 1.115 at w = 2, both at θ = 8.75. These are estimates: at θ = 7 and w = 2 the numerical factor of restarting, 0.8913011, lies 1.3 · 10⁻⁷ below the exact value (9/16)^(1/5), within the tolerances of bisection and solver, so the check of that row can fail depending on the numerical libraries.

## Exact pieces (`octave.py`)

`octave.py` splits the octave into 16 pieces and uses the inclusion of classes on each: a memory certificate in the larger class and a restarting witness in the smaller one (`exact/pieces.py`). Its output is `exact/octave/` and `exact/theta_octave.json`, which give Theorem 20 and Table 10.

## Running

```sh
python theta/scan.py > theta/results.csv
python theta/octave.py explore cache.json > table.csv
python theta/octave.py exact table.csv
```

The scan takes about a quarter of an hour with four processes; the `explore` phase of `octave.py` about half an hour, and the `exact` phase about ten minutes.
