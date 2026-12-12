# Lower bounds from periodic cycles

Numerical lower bounds on the worst-case cost per decade D(w), used by `certificates/comparison.py`. Parameters: μ = 1, c = 1/4, β = 1/2, t0 = 1, so κ = L.

An iteration is described by the number m of rejections before the accepted trial. The rule fixes the first trial, so a sequence of values of m determines all the tests. A cycle is a repeated sequence of values of m, possibly after a prefix that brings the rule to the right state. For k repetitions of a cycle, `cycles.py` computes with performance estimation the worst error v_k over the class of μ-strongly convex L-smooth functions, and checks that every rejection can be strict. The ratio ρ = v_k / v_(k−1) estimates the contraction per period, which does not depend on w. The repetitions stop when the error falls below 10⁻⁵ or a solver returns an inaccurate solution; the column `rho_previous` gives the previous ratio, to judge convergence.

`efficiency.py` turns each cycle with p trials and n iterations per period into the line D(w) = ln 10 · (p + wn) / ln(1/ρ) and takes the upper envelope of the lines of each rule. The envelope bounds the true D(w) from below, up to the accuracy of the solvers; the rigorous lower bounds of the paper are the exact witnesses in `exact/`.

## Running

```sh
python analysis/cycles.py --mu 1 --L 5 --iterations 12 --csv analysis/cycles_mu1_L5.csv --cycles restart:/0 restart:/1 restart:/2 restart:/0,1 restart:/0,2 restart:/1,2 restart:/1,1,2 restart:/1,2,2 restart:/0,1,2 memory:/0 memory:/1 memory:/0,1 memory:2/1 memory:/2,0 memory:/1,2,0 memory:/2,1,0 memory:/0,2,0
python analysis/cycles.py --mu 1 --L 10 --iterations 10 --csv analysis/cycles_mu1_L10.csv
python analysis/cycles.py --mu 1 --L 10 --iterations 12 --csv analysis/cycles_mu1_L10_extra.csv --cycles memory:2/2,0 memory:/1,2,0 restart:/1,1,2
python analysis/cycles.py --mu 1 --L 10 --iterations 12 --csv analysis/cycles_mu1_L10_mixed.csv --cycles memory:2/1,2,0 memory:2/2,1,0 memory:2/1,1,2,0 memory:2/2,1,1,0
python analysis/cycles.py --mu 1 --L 10 --iterations 14 --csv analysis/cycles_mu1_L10_mixed2.csv --cycles memory:2/1,2,1,0 memory:2/1,2,0,2,0
python analysis/cycles.py --mu 1 --L 10 --iterations 18 --csv analysis/cycles_mu1_L10_inversion_memory.csv --cycles memory:2/2,0
python analysis/cycles.py --mu 1 --L 10 --iterations 18 --csv analysis/cycles_mu1_L10_inversion_restart.csv --cycles restart:/2,3,2 restart:/2,3
python analysis/cycles.py --mu 1 --L 10 --iterations 16 --csv analysis/cycles_mu1_L10_inversion_restart2.csv --cycles restart:/2,2,2,3 restart:/2,2,3,3 restart:/2,2,3,2,3
python analysis/cycles.py --mu 1 --L 10 --iterations 20 --csv analysis/cycles_mu1_L10_inversion_restart3.csv --cycles restart:/2,2,3,2,3
python analysis/cycles.py --mu 1 --L 10 --iterations 21 --csv analysis/cycles_mu1_L10_inversion_memory2.csv --cycles memory:3/0,1,2,0,2 memory:3/0,1,2,0,2,0,2 memory:3/0,1,2,0,1,2,0,2
python analysis/cycles.py --mu 1 --L 10 --iterations 27 --csv analysis/cycles_mu1_L10_inversion_memory3.csv --cycles memory:3/0,1,2,0,2,0,2,0,2
python analysis/cycles.py --mu 1 --L 10 --iterations 21 --csv analysis/cycles_mu1_L10_inversion_restart4.csv --cycles restart:/2,2,3,2,3,2,3
python analysis/cycles.py --mu 1 --L 20 --iterations 8 --csv analysis/cycles_mu1_L20.csv --cycles restart:/0 restart:/1 restart:/2 restart:/3 restart:/4 memory:/0 memory:/1 memory:2/1 memory:3/1 memory:4/1
for L in 6 7 8; do python analysis/cycles.py --mu 1 --L $L --iterations 12 --csv analysis/cycles_mu1_L$L.csv; done
python analysis/cycles.py --mu 1 --L 6 --iterations 20 --csv analysis/cycles_mu1_L6_mixed.csv --cycles memory:/2,0 restart:/2,1 memory:/2,1,0 restart:/2,2,1 memory:/2,1,1,0 restart:/2,2,2,1
python analysis/cycles.py --mu 1 --L 8 --iterations 16 --csv analysis/cycles_mu1_L8_mixed.csv --cycles memory:2/1,2,0 restart:/2,2,3 memory:3/0,1,2,0,2 restart:/2,2,3,2,3
python analysis/cycles.py --mu 1 --L 8 --iterations 18 --csv analysis/cycles_mu1_L8_mixed2.csv --cycles restart:/1,2,3 restart:/2,3 memory:2/2,0
python analysis/efficiency.py analysis/cycles_mu1_*.csv --w 1 2 4 8 16 32
```

Each computation of cycles takes from a few minutes to about ten minutes. A cycle is written `rule:prefix/cycle`, with the values of m separated by commas; without `--cycles` the script uses the cycles of period 1 and 2 of restarting and the natural cycles of memory. `cycles.py` needs NumPy and CVXPY.
