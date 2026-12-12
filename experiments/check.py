"""Rechecks the experiments of Section 4 of the paper (separately from verify.py, which works in exact arithmetic).

Reruns least_squares.py, compare_searches.py and logistic_sensitivity.py and compares their output with the stored
CSV files, row by row. It also checks that P and T reproduce the iterates of R in every run (columns 50/50) and
that no run stops at max_iter without the required precision (compare_searches.py raises an error). On the
stored CSV files it then checks that the two independent implementations of R and M on least squares give the
same ratios (median, minimum and maximum), and that Tables 6-8 of the paper, transcribed in tables/, match the
CSV files cell by cell. The comparison is exact: with other versions of numpy or BLAS, small rounding
differences can change a few digits, and the script lists them.
Usage, from the root of the repository: python experiments/check.py   (a few seconds)
"""
import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
SCRIPT = ("least_squares", "compare_searches", "logistic_sensitivity")
C_PAPER = {"0.25": "1/4", "0.0001": "10^-4"}


def read(name):
    return list(csv.DictReader(open(FOLDER / f"{name}.csv")))


def two_implementations():
    """least_squares.py and compare_searches.py implement R and M independently: on least squares the
    median, minimum and maximum of C_R/C_M must coincide, and memory must cost less in every run."""
    comparison = {(r["kappa"], r["c"]): r for r in read("compare_searches") if r["problem"] == "least_squares"}
    rows = read("least_squares")
    try:
        return len(rows) == len(comparison) == 6 and all(
            (r["median"], r["minimum"], r["maximum"], r["memory_cheaper"])
            == (*(comparison[(r["kappa"], r["c"])][k] for k in ("R/M", "R/M_min", "R/M_max")), "50/50")
            for r in rows)
    except KeyError:
        return False


def paper_tables():
    """Tables 6-8 of the paper, transcribed in tables/table6.csv, table7.csv and table8.csv, match the stored
    CSV files cell by cell."""
    try:
        comparison, sensitivity = read("compare_searches"), read("logistic_sensitivity")
        transcribed = {n: list(csv.reader(open(FOLDER.parent / "tables" / f"table{n}.csv")))[1:] for n in (6, 7, 8)}
        expected = {
            6: [[r["problem"], r["kappa"], C_PAPER[r["c"]]] + [r[k] for k in ("R/M", "R/P", "R/T", "P/M", "T/M",
                                                                              "T_wins", "ties", "M_wins")]
                for r in comparison],
            7: [[r["problem"], r["kappa"], C_PAPER[r["c"]]] + [r[k] for k in ("trials_R", "trials_M", "trials_P",
                                                                              "trials_T", "iterations_R/M")]
                for r in comparison],
            8: [[s] + [f"{float(r[k]):.3f}" for c in ("0.25", "0.0001") for r in sensitivity
                       if r["seed"] == s and r["c"] == c
                       for k in ("median_T_over_M_w1", "median_T_over_M_w4")] for s in map(str, range(10))],
        }
        return all(transcribed[n] == rows for n, rows in expected.items())
    except (OSError, KeyError):
        return False


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    all_ok = True
    for name in SCRIPT:
        output = subprocess.run([sys.executable, str(FOLDER / f"{name}.py")], cwd=FOLDER, env=environment,
                                capture_output=True, text=True)
        if output.returncode != 0:
            print(f"[NO] {name}.py ended with an error:\n{output.stderr}")
            all_ok = False
            continue
        regenerated = output.stdout.splitlines()
        stored = (FOLDER / f"{name}.csv").read_text().splitlines()
        different = [(i, a, b) for i, (a, b) in enumerate(zip(stored, regenerated)) if a != b]
        if len(regenerated) != len(stored) or different:
            all_ok = False
            print(f"[NO] {name}.csv: {len(stored)} stored rows, {len(regenerated)} regenerated")
            for i, a, b in different:
                print(f"     row {i}: stored      {a}\n            regenerated {b}")
        else:
            print(f"[ok] {name}.csv regenerated identical ({len(regenerated) - 1} rows)")
        if name == "compare_searches":
            rows = list(csv.DictReader(regenerated))
            if all(r["P_iterates_of_R"] == r["T_iterates_of_R"] == "50/50" for r in rows):
                print("[ok] P and T reproduce the iterates of R in all 600 runs")
            else:
                all_ok = False
                print("[NO] P or T do not reproduce the iterates of R in some run")
    checks = [("the two implementations of R and M give the same ratios on least squares", two_implementations()),
              ("Tables 6-8 of the paper (tables/table6.csv, table7.csv, table8.csv) match the CSV files",
               paper_tables())]
    for descr, outcome in checks:
        print(f"[{'ok' if outcome else 'NO'}] {descr}")
        all_ok = all_ok and outcome
    print("EXPERIMENTS REPRODUCED" if all_ok else "DIFFERENCES FOUND")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
