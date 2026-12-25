"""Runs all analyses in order, from the audit to the figures and tables.

Usage: python code/run_all.py [--out FOLDER] [--skip-cnn] [--cnn-python INTERPRETER]

The audio folders are described in data/README.md. All outputs go to one new folder (default
results_new, with the subfolders figures and tables), so that the files in results/ stay unchanged.
The two network scripts need PyTorch; --cnn-python runs them with the Python interpreter of a
second environment (requirements-cnn.txt).
"""

import argparse
import os
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
CNN = ("s06_cnn", "s11_corpus2_cnn")  # these two scripts need PyTorch
STEPS = (
    "s01_audit",
    "s02_features",
    "s03_similarity",
    "s04_nested",
    "s05_added",
    "s06_cnn",
    "s07_resampling",
    "s08_intervals",
    "s09_corpus2_audit",
    "s10_corpus2_eval",
    "s11_corpus2_cnn",
    "s12_figures",
    "s13_tables",
)
# s10 computes its intervals before the CNN has run; this call repeats them with the CNN included
REPEAT = "import s10_corpus2_eval; s10_corpus2_eval.intervals()"


def main():
    """Runs the scripts one after the other and stops at the first error."""
    p = argparse.ArgumentParser(description="Runs all analyses in order.")
    p.add_argument("--out", default="results_new", help="folder for all outputs")
    p.add_argument("--skip-cnn", action="store_true", help="leave out the two network scripts")
    p.add_argument("--cnn-python", default=sys.executable, help="interpreter with PyTorch")
    a = p.parse_args()
    env = dict(
        os.environ,
        HLS_OUT=a.out,
        HLS_FIG=os.path.join(a.out, "figures"),
        HLS_TAB=os.path.join(a.out, "tables"),
        PYTHONPATH=CODE,
    )
    start = time.time()
    for s in STEPS:
        if s in CNN and a.skip_cnn:
            continue
        print(f"== {s}", flush=True)
        t = time.time()
        python = a.cnn_python if s in CNN else sys.executable
        subprocess.run([python, os.path.join(CODE, s + ".py")], env=env, check=True)
        if s == "s11_corpus2_cnn":
            subprocess.run([sys.executable, "-c", REPEAT], env=env, check=True)
        print(f"== {s} finished after {time.time() - t:.0f} s", flush=True)
    print(f"all steps finished after {(time.time() - start) / 60:.0f} min; outputs in {a.out}")


if __name__ == "__main__":
    main()
