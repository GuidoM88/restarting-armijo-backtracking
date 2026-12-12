# Numerical Lyapunov certificates

Numerical upper bounds on the worst-case cost per decade D(w), and the table that combines them with the lower bounds of `analysis/` and with the exact bounds of `exact/`. Parameters: μ = 1, c = 1/4, β = 1/2, t0 = 1, so κ = L.

A potential V that bounds a positive multiple of f − f* from above and decreases at every iteration by the factor r^(m+1+w), where m + 1 is the number of trials of the iteration, gives D(w) ≤ ln 10 / ln(1/r). For a fixed r, by duality with the performance-estimation problems of the transitions, these conditions form a semidefinite feasibility problem, linear in the coefficients of V; the smallest feasible r is found by bisection. Each certificate is then checked by solving the primal problems: the column `primal_check` must be at most 1 up to the solver tolerance. These bounds are numerical. They guided the choice of the factors of the rational certificates in `exact/`, which are the ones used in the proofs.

- `lyapunov.py`: potentials that depend on the current point and on the state of the rule.
- `lyapunov_two_steps.py`: potentials that depend on the whole last iteration; the condition is imposed on every pair of consecutive iterations allowed by the rule.
- `lyapunov_k_steps.py`: the same with windows of k iterations; k = 2 reproduces `lyapunov_two_steps.py`.
- `tight_pairs.py`: the transitions that make a two-step certificate tight.
- `comparison.py`: for every κ and w, the lower bound from the cycles of `analysis/`, the best upper bound, and the resulting interval for the ratio restarting/memory. Where `exact/` has rational certificates or exact witnesses, it uses them instead of the numerical bounds (columns `*_exact`); the column `rigorous` marks the rows where both bounds needed for the separation are rigorous. Its output `comparison.csv` is the source of Tables 2 and 3 of the paper, and `verify.py` checks that a fresh run reproduces it.

## Running

```sh
python certificates/lyapunov.py --L 5 10 20 --w 1 2 4 8 16 32 > certificates/certificates_one_step.csv
python certificates/lyapunov_two_steps.py --L 5 10 --w 1 2 4 8 16 32 > certificates/certificates_two_steps.csv
python certificates/lyapunov_two_steps.py --L 20 --w 2 --rules memory > certificates/certificates_two_steps_L20_w2.csv
python certificates/lyapunov_two_steps.py --L 20 --w 8 --rules memory > certificates/certificates_two_steps_L20_w8.csv
python certificates/lyapunov_two_steps.py --L 20 --w 16 --rules memory > certificates/certificates_two_steps_L20_w16.csv
python certificates/lyapunov_two_steps.py --L 10 --w 64 --rules memory > certificates/certificates_two_steps_L10_w64.csv
python certificates/tight_pairs.py --L 10 --w inf --rule memory
python certificates/tight_pairs.py --L 10 --w inf --rule restart
python certificates/lyapunov_k_steps.py --L 10 --w inf --k 3 --rules memory --r-min 0.63 --r-max 0.6456 > certificates/certificates_three_steps_L10_inf_memory.csv
python certificates/lyapunov_k_steps.py --L 10 --w inf --k 3 --rules restart --r-min 0.63 --r-max 0.6456 > certificates/certificates_three_steps_L10_inf_restart.csv
python certificates/tight_pairs.py --L 10 --w 2 --rule memory
for L in 6 7 8; do python certificates/lyapunov_two_steps.py --L $L --w 1 2 4 8 32 > certificates/certificates_two_steps_L$L.csv; done
for L in 6 7 8; do for r in memory restart; do python certificates/tight_pairs.py --L $L --w inf --rule $r; done; done
python certificates/lyapunov_k_steps.py --L 6 --w inf --k 3 --r-min 0.44 --r-max 0.52 > certificates/certificates_three_steps_L6_inf.csv
python certificates/lyapunov_k_steps.py --L 8 --w inf --k 3 --r-min 0.58 --r-max 0.6058181 > certificates/certificates_three_steps_L8_inf.csv
python certificates/lyapunov_k_steps.py --L 6 --w 1 2 4 --k 3 --rules memory --r-min 0.75 --r-max 0.8881656 > certificates/certificates_three_steps_L6.csv
python certificates/lyapunov_k_steps.py --L 6 --w 8 --k 3 --rules memory --r-min 0.92 --r-max 0.9313136 | tail -n +2 >> certificates/certificates_three_steps_L6.csv
python certificates/lyapunov_k_steps.py --L 6 --w 32 --k 3 --rules memory --r-min 0.976 --r-max 0.9792882 | tail -n +2 >> certificates/certificates_three_steps_L6.csv
python certificates/lyapunov_k_steps.py --L 8 --w 1 2 4 --k 3 --rules memory --r-min 0.80 --r-max 0.9186324 > certificates/certificates_three_steps_L8.csv
python certificates/lyapunov_k_steps.py --L 8 --w 8 --k 3 --rules memory --r-min 0.94 --r-max 0.9503559 | tail -n +2 >> certificates/certificates_three_steps_L8.csv
python certificates/lyapunov_k_steps.py --L 8 --w 32 --k 3 --rules memory --r-min 0.983 --r-max 0.9851356 | tail -n +2 >> certificates/certificates_three_steps_L8.csv
python certificates/comparison.py > certificates/comparison.csv
```

With `--w inf` every iteration costs 1, and r is the worst contraction per iteration, the limit of very expensive gradients. The files `certificates_two_steps_L10_inf.csv` and `certificates_two_steps_L678_inf.csv` collect the per-iteration certificates with k = 2 at κ = 6, 7, 8, 10 printed by `tight_pairs.py`. The options `--r-min` and `--r-max` only restrict the bisection; `--r-max` is the factor already certified with two steps. A two-step certificate takes from a few seconds (κ = 5) to several minutes (κ = 20) for each w, a three-step certificate from one to about ten minutes for κ ≤ 8. The programs need NumPy, CVXPY and the solvers in `requirements.txt`.
