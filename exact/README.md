# Exact certificates and witnesses

Rational data behind the computer-assisted proofs of Section 3 and Appendix A, the programs that produce them, and the verifiers that check them in exact arithmetic. `python verify.py`, run from the root of the repository, calls every verifier.

Conventions: c = 1/4 and β = 1/2. Unless a file name gives `mu`, μ = 1 and the cap is t0 = 1, so `L` is κ. Level j is the step t0 β^j. In the names of cycles, U, A, B, C and D are the accepted levels 0 to 4, that is the steps t0, t0/2, t0/4, t0/8 and t0/16.

## Certificates and witnesses

- A certificate `certificate_<rule>_*.json` (rule `memory` or `restart`) stores a Lyapunov potential with rational coefficients for every transition of the rule. A factor r per iteration (mode `iteration`) gives D_M(w) ≤ (2 + w) ln 10 / ln(1/r) for every w > 0 (Lemma 3); a factor q at a fixed price w (mode `cost`) gives D(w) ≤ ln 10 / ln(1/q). It is checked by `verify_certificate.py`.
- A witness `witness_<cycle>_*.json` stores a self-similar trajectory: the cycle of accepted levels, the scale s per period and the interpolation data. If a rule makes m trials in the p iterations of a period, then D(w) ≥ (m + pw) ln 10 / ln(1/s²) (Lemma 4). It is checked by `verify_witness.py`.

The files are produced by `certificate.py` and `witness.py`; the verifiers share no code with them.

| Result | Files | Produced by |
| --- | --- | --- |
| Theorem 5: κ = 7 | `certificate_memory_L7.json`, `certificate_restart_L7.json`; the lower bounds come from the quadratic of `quadratic.py` | `certificate.py --mode kappa7` |
| Corollary 19 and Table 9: κ ∈ [7, 10] | `interval/` (17 pieces) and the summary `kappa_interval.json`; `certificate_memory_L8.5.json`, also used in Appendix A | `interval.py`, with `pieces.py` |
| Theorem 20, Table 10 and Proposition 34: caps θ ∈ [7, 14] | `octave/` (16 pieces and one certificate with window 3) and the summary `theta_octave.json` | `theta/octave.py`, with `pieces.py` |
| Proposition 21 (θ = 21/2) and the boundary θ = 21/4 | `certificate_memory_mu1.5_L10.5.json`, `witness_BC_mu1.5_L10.5.json` | `certificate.py`, `witness.py` |
| Theorem 25 and Table 2: κ = 5 | `certificate_memory_L5.json`, `certificate_restart_L5_w*.json`, `witness_{A,AB,ABB,ABABB}_L5.json`; the scan of the cycles of restarting in `cycles_restart_L5.csv` | `certificate.py`, `witness.py`, `scan_cycles.py` |
| Theorem 26 and Table 3: κ = 10 | `certificate_memory_L10.json`, `certificate_restart_L10_w*.json`, `witness_{BBC,BBCBC,BBCBCBC}_L10.json` | `certificate.py`, `witness.py` |
| Proposition 28 and Table 4: moderate κ | `moderate_kappa/` (memory certificates at L = 15, 20, 50, 100) | `certificate.py` |
| Section 3.3: the searches P and T | `searches/`, see below | `searches/generate*.py` |

`certificate_memory_L9.json`, `witness_BBC_L8.5.json` and `witness_BBC_L9.json` cover [7, 10] with three coarser pieces, enough for w ≤ 4; `verify.py` checks this too.

## The searches P and T (`searches/`)

| Result | Files | Verified by | Produced by |
| --- | --- | --- | --- |
| Corollary 7 and Proposition 12: P and T on the iterates of restarting at κ = 7 | `certificate_P_L7.json`, `certificate_T_L7_w1.json`, `certificate_T_L7_w19_6.json`, `witness_T_AC_L7.json` | `verify_certificate.py` (modes `factors_per_pair` and `threshold_T`), `verify_witness.py` | `generate.py` |
| Proposition 13: T on quadratics | `quadratics_T.json` | `verify_quadratics.py` (Bernstein coefficients), `verify_quadratics_sturm.py` (Sturm sequences) | `generate_quadratics.py` |
| Corollary 14: 1/9 ≤ c ≤ 1/8 | `quadratics_T_interval.json`, `witness_T_levels02_L27_4.json` | `verify_interval.py` | `generate_interval.py`; the witness by `generate.py` |
| Propositions 15 and 16 | `quadratics_T_c.json` | `verify_c.py` | `generate_c.py` |
| Proposition 16(i) for 1/5 ≤ c ≤ 9/40, identities of Proposition 17 | `quadratics_T_c_extended.json` | `verify_c_extended.py` | `generate_c_extended.py` |
| Propositions 16(i) and 17 beyond c = 9/40; short periods in the open problems | `quadratics_T_c_windows.json` | `verify_c_windows.py`, `verify_c_windows_sturm.py` | `generate_c_windows.py` |
| Corollary 18 | | `verify_alternation.py` | |
| Alternations of T on quadratics for every κ (not in the paper) | | `verify_classification.py` | |

The polynomial certificates on quadratics are checked twice, with Bernstein coefficients on subintervals and with Sturm sequences. The generators solve linear programs with SciPy, or semidefinite programs with CVXPY and Clarabel in `generate.py`. These programs have many solutions, so a regenerated file may differ from the stored one while proving the same factors.

## The boundary θ = 21/4

Section 3.5 refers to this argument. At κ = 7 and θ = 21/4 the cap is t0 = 3/(4μ), and the trial 2t0 = 3/(2μ) = 2(1 − c)/μ can be accepted.

- If the memory rule with cap 2t0 accepts 2t0 at a point x with gradient g ≠ 0, the Armijo condition and strong convexity force equality in the quadratic lower bound between x and x − 2t0 g.
- The convex function f − μ‖·‖²/2 then coincides with its supporting hyperplane on the segment and has a constant gradient there. Hence ∇f(x − sg) = (1 − μs) g for 0 ≤ s ≤ 2t0, and the minimizer is x − g/μ.
- The memory rules with caps t0 and 2t0 have the same iterates up to their first divergence. From there on, the rule with cap t0 stays on this segment, and the gap decreases by the factor (1 − μt0)² = 1/16 at every step.
- The memory certificate at θ = 21/2 has r = 5277/10⁴ > 1/16, so its bound holds along the whole trajectory.
- The BC witness at θ = 21/2 rejects 2t0 at both iterations of its period; with the cap halved, the restarting rule makes 5 trials in 2 iterations. The inequality ρ^(2+w) > r^(5+2w), with ρ = s², holds at w = 0 and at w = 21 (the crossing is near w = 21.93), and both sides are log-linear in w. This gives the separation for every 0 < w ≤ 21.

`verify.py` checks these inequalities.

## Regenerating the data

```sh
python exact/certificate.py --L 7 --rule memory --mode kappa7 --json exact/certificate_memory_L7.json
python exact/certificate.py --L 7 --rule restart --mode kappa7 --json exact/certificate_restart_L7.json
python exact/quadratic.py
python exact/certificate.py --L 5 --rule memory --mode iteration --r 425391/1000000 --json exact/certificate_memory_L5.json
python exact/certificate.py --L 10 --rule memory --mode iteration --k 3 --r 6443/10000 --json exact/certificate_memory_L10.json
python exact/certificate.py --L 5 --rule restart --mode cost --w 1 --k 5 --q 78221/100000 --json exact/certificate_restart_L5_w1.json
python exact/certificate.py --L 10 --rule restart --mode cost --w 1 --k 3 --q 905691/1000000 --json exact/certificate_restart_L10_w1.json
python exact/certificate.py --L 10 --rule restart --mode cost --w 2 --q 922727/1000000 --json exact/certificate_restart_L10_w2.json
for f in exact/certificate_*.json; do python exact/verify_certificate.py $f; done
python exact/witness.py --L 5 --cycle 0,1 --s 652219/1000000 --M 60 --json exact/witness_A_L5.json
python exact/witness.py --L 5 --cycle "0,1|0,1,2" --s 41553/100000 --M 40 \
    --angles "1:0,0:1,-161/289:240/289,-209/241:120/241,-1:0" --json exact/witness_AB_L5.json
python exact/witness.py --L 5 --cycle "0,1|0,1,2|0,1,2" --s 1269/5000 --M 15 \
    --angles "1:0,209/241:120/241,451/901:780/901,0:1,-451/901:780/901,-209/241:120/241,-1:0" --json exact/witness_ABB_L5.json
python exact/witness.py --L 5 --cycle "0,1|0,1,2|0,1|0,1,2|0,1,2" --s 68/625 --M 6 \
    --angles "1:0,209/241:120/241,451/901:780/901,0:1,-451/901:780/901,-209/241:120/241,-1:0" --json exact/witness_ABABB_L5.json
python exact/witness.py --L 10 --cycle "0,1,2|0,1,2|0,1,2,3" --s 10091/20000 --M 12 \
    --angles "1:0,209/241:120/241,451/901:780/901,0:1,-451/901:780/901,-209/241:120/241,-1:0" --json exact/witness_BBC_L10.json
python exact/witness.py --L 10 --cycle "0,1,2|0,1,2|0,1,2,3|0,1,2|0,1,2,3" --s 32713/100000 --M 8 \
    --angles "1:0,209/241:120/241,451/901:780/901,0:1,-451/901:780/901,-209/241:120/241,-1:0" --json exact/witness_BBCBC_L10.json
python exact/witness.py --L 10 --cycle "0,1,2|0,1,2|0,1,2,3|0,1,2|0,1,2,3|0,1,2|0,1,2,3" --s 106147/500000 --M 5 \
    --angles "1:0,209/241:120/241,451/901:780/901,0:1,-451/901:780/901,-209/241:120/241,-1:0" --json exact/witness_BBCBCBC_L10.json
for f in exact/witness_*.json; do python exact/verify_witness.py $f; done
python exact/scan_cycles.py --L 5 --letters AB --period 1 5 --processes 3 > exact/cycles_restart_L5.csv
python exact/certificate.py --mu 3/2 --L 21/2 --rule memory --mode iteration --r 5277/10000 --json exact/certificate_memory_mu1.5_L10.5.json
python exact/witness.py --mu 3/2 --L 21/2 --cycle "0,1,2|0,1,2,3" --s 5207/10000 --M 10 \
    --angles "1:0,209/241:120/241,451/901:780/901,0:1,-451/901:780/901,-209/241:120/241,-1:0" --json exact/witness_BC_mu1.5_L10.5.json
python theta/octave.py explore cache_octave.json > octave.csv && python theta/octave.py exact octave.csv
python exact/interval.py explore cache_interval.json > interval.csv && python exact/interval.py exact interval.csv
```

The other restarting certificates at κ = 5 and 10 differ only in `--w`, `--k` and `--q`, which every file records. The factors r and q are the numerical optima of `certificates/lyapunov_two_steps.py` or `certificates/lyapunov_k_steps.py`, rounded up. A certificate with a window of two or three iterations takes a few seconds, one with a window of five about four minutes; a witness takes a few seconds (ABABB about half a minute). The `explore` phases of `octave.py` and `interval.py` take between half an hour and two hours with four processes and can be resumed from their cache; the `exact` phases take about ten minutes. The scripts in `searches/` give their usage in their docstrings.
