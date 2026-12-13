"""
regress.py – Parameterized Scaling Regression Runner for K-Means FP16 Accelerator.

Default (no arguments):
  Runs the 5 baseline configurations (mode="separated", EARLY_STOP=0) x 3 seeds = 15 runs:
    (N=32,  K=3, DIM=2)
    (N=64,  K=4, DIM=2)
    (N=128, K=4, DIM=2)
    (N=64,  K=5, DIM=2)
    (N=64,  K=3, DIM=3)

With --hard:
  Runs the 4 hard configurations x 3 seeds x EARLY_STOP={0,1} = 24 runs:
    (64,  4, 2, "overlapping")
    (128, 5, 2, "mixed_sign")
    (64,  3, 3, "outliers")
    (256, 6, 4, "separated")

For each run:
  1. Generates clusters and hardware-matched golden outputs via gen_dataset.py.
  2. Compiles kmeans_top + tb_regress with iverilog parameter overrides (-P).
  3. Runs vvp and verifies exact label match and centroids within 1%.
  4. Prints a PASS/FAIL table and exits with code 1 if any run fails.
"""

import argparse
import os
import re
import sys
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "python"))
from gen_dataset import write_dataset

RTL_FILES = [
    os.path.join(ROOT, "rtl", "fp16_addsub.v"),
    os.path.join(ROOT, "rtl", "fp16_mul.v"),
    os.path.join(ROOT, "rtl", "fp16_cmp.v"),
    os.path.join(ROOT, "rtl", "dist_unit.v"),
    os.path.join(ROOT, "rtl", "argmin_unit.v"),
    os.path.join(ROOT, "rtl", "accum_update.v"),
    os.path.join(ROOT, "rtl", "kmeans_top.v"),
]
TB_FILE = os.path.join(ROOT, "tb", "tb_regress.v")
REG_DIR = os.path.join(ROOT, "data", "regress")

CONFIGS = [
    (32,  3, 2),
    (64,  4, 2),
    (128, 4, 2),
    (64,  5, 2),
    (64,  3, 3),
]

HARD_CONFIGS = [
    (64,  4, 2, "overlapping"),
    (128, 5, 2, "mixed_sign"),
    (64,  3, 3, "outliers"),
    (256, 6, 4, "separated"),
]

SEEDS = [101, 202, 303]
ITERATIONS = 5


def run_one(num_points, k, dim, seed, mode="separated", early_stop=0):
    """Run one (N, K, DIM, seed, mode, early_stop) test and return result dict."""
    write_dataset(
        REG_DIR,
        num_points=num_points,
        k=k,
        dim=dim,
        iterations=ITERATIONS,
        seed=seed,
        early_stop=bool(early_stop),
        mode=mode,
    )

    vvp_path = os.path.join(ROOT, "tb_regress.vvp")
    cmd_compile = [
        "iverilog",
        "-o", vvp_path,
        f"-Ptb_regress.NUM_POINTS={num_points}",
        f"-Ptb_regress.K={k}",
        f"-Ptb_regress.DIM={dim}",
        f"-Ptb_regress.ITERATIONS={ITERATIONS}",
        f"-Ptb_regress.EARLY_STOP={early_stop}",
    ] + RTL_FILES + [TB_FILE]

    comp = subprocess.run(cmd_compile, capture_output=True, text=True, cwd=ROOT)
    if comp.returncode != 0:
        return {
            "n": num_points, "k": k, "dim": dim, "mode": mode, "seed": seed,
            "es": early_stop, "status": "FAIL", "cycles": "-", "iters": "-",
            "cpi": "-", "lbl_err": "-", "cent_err": "-", "max_err": "-",
            "detail": f"Compile error:\n{comp.stderr}",
        }

    sim = subprocess.run(["vvp", vvp_path], capture_output=True, text=True, cwd=ROOT)
    out = sim.stdout

    m = re.search(
        r"METRICS:\s+N=(\d+)\s+K=(\d+)\s+DIM=(\d+)\s+ITER=(\d+)\s+ES=(\d+)\s+"
        r"CYCLES=(\d+)\s+ITERS=(\d+)\s+LABEL_ERR=(\d+)\s+CENT_ERR=(\d+)\s+MAX_ERR_PCT=([0-9.]+)",
        out,
    )
    passed = ("PASS" in out and "FAIL" not in out)

    if m:
        cycles = int(m.group(6))
        iters = int(m.group(7))
        cpi = f"{(cycles / iters):.1f}" if iters else "-"
        return {
            "n": num_points, "k": k, "dim": dim, "mode": mode, "seed": seed,
            "es": early_stop,
            "status": "PASS" if passed else "FAIL",
            "cycles": cycles,
            "iters": iters,
            "cpi": cpi,
            "lbl_err": int(m.group(8)),
            "cent_err": int(m.group(9)),
            "max_err": f"{float(m.group(10)):.4f}%",
            "detail": out if not passed else "",
        }
    return {
        "n": num_points, "k": k, "dim": dim, "mode": mode, "seed": seed,
        "es": early_stop, "status": "FAIL", "cycles": "-", "iters": "-",
        "cpi": "-", "lbl_err": "-", "cent_err": "-", "max_err": "-",
        "detail": out + "\n" + sim.stderr,
    }


def run_default():
    """Run the 5 baseline configs x 3 seeds (mode='separated', EARLY_STOP=0)."""
    results = []
    for (n, k, dim) in CONFIGS:
        for seed in SEEDS:
            res = run_one(n, k, dim, seed, mode="separated", early_stop=0)
            results.append(res)
            if res["status"] != "PASS":
                print(f"\n[FAILURE DETAIL] N={n}, K={k}, DIM={dim}, seed={seed}:")
                print(res["detail"])

    print("\n" + "=" * 78)
    print(f"{'Config (N,K,DIM)':<18} {'Seed':<6} {'Cycles':<8} {'LblErr':<8} {'CentErr':<8} {'MaxDiff':<10} {'Result'}")
    print("-" * 78)
    failures = 0
    for r in results:
        cfg = f"({r['n']},{r['k']},{r['dim']})"
        print(f"{cfg:<18} {r['seed']:<6} {str(r['cycles']):<8} {str(r['lbl_err']):<8} {str(r['cent_err']):<8} {str(r['max_err']):<10} {r['status']}")
        if r["status"] != "PASS":
            failures += 1
    print("=" * 78)
    print(f"Total runs: {len(results)}, Passed: {len(results) - failures}, Failed: {failures}")
    if failures > 0:
        sys.exit(1)


def run_hard():
    """Run HARD_CONFIGS x 3 seeds x EARLY_STOP={0,1} = 24 runs."""
    results = []
    for (n, k, dim, mode) in HARD_CONFIGS:
        for seed in SEEDS:
            for es in (0, 1):
                res = run_one(n, k, dim, seed, mode=mode, early_stop=es)
                results.append(res)
                if res["status"] != "PASS":
                    print(f"\n[FAILURE DETAIL] N={n}, K={k}, DIM={dim}, mode={mode}, seed={seed}, ES={es}:")
                    print(res["detail"])

    print("\n" + "=" * 106)
    print(
        f"{'Config':<14} {'Mode':<13} {'Seed':<6} {'ES':<4} {'Cycles':<8} "
        f"{'ItersUsed':<11} {'Cycles/Iter':<13} {'LblErr':<8} {'CentErr':<9} {'MaxDiff':<10} {'Result'}"
    )
    print("-" * 106)
    failures = 0
    for r in results:
        cfg = f"({r['n']},{r['k']},{r['dim']})"
        print(
            f"{cfg:<14} {r['mode']:<13} {r['seed']:<6} {r['es']:<4} {str(r['cycles']):<8} "
            f"{str(r['iters']):<11} {str(r['cpi']):<13} {str(r['lbl_err']):<8} "
            f"{str(r['cent_err']):<9} {str(r['max_err']):<10} {r['status']}"
        )
        if r["status"] != "PASS":
            failures += 1
    print("=" * 106)
    print(f"Total runs: {len(results)}, Passed: {len(results) - failures}, Failed: {failures}")
    if failures > 0:
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="K-Means FP16 Scaling Regression Runner")
    parser.add_argument(
        "--hard",
        action="store_true",
        help="Run only the hard configurations (overlapping, mixed_sign, outliers, 256x6x4)",
    )
    args = parser.parse_args()

    if args.hard:
        run_hard()
    else:
        run_default()


if __name__ == "__main__":
    main()
