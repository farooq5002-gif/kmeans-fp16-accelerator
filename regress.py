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

With --sse:
  Runs all 5 baseline configs (mode="separated") + 4 hard configs x 3 seeds x
  EARLY_STOP={0,1} = 54 runs with SSE_EN=1, verifying exact Q39.24 SSE match
  and printing SSE as a decimal number.

With --sse-monotonic:
  Runs the 5 baseline configs + (64,4,2,"overlapping") x 3 seeds for
  ITERATIONS = 1..5 (SSE_EN=1, EARLY_STOP=0), verifying exact match with
  golden sse_history[n-1] and non-increasing SSE across iterations.

For each run:
  1. Generates clusters and hardware-matched golden outputs via gen_dataset.py.
  2. Compiles kmeans_top + tb_regress with iverilog parameter overrides (-P).
  3. Runs vvp and verifies exact label match, centroids within 1%, and SSE (when SSE_EN=1).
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

METRICS_RE = re.compile(
    r"METRICS:\s+N=(\d+)\s+K=(\d+)\s+DIM=(\d+)\s+ITER=(\d+)\s+ES=(\d+)\s+"
    r"CYCLES=(\d+)\s+ITERS=(\d+)\s+LABEL_ERR=(\d+)\s+CENT_ERR=(\d+)\s+"
    r"MAX_ERR_PCT=([0-9.]+)(?:\s+SSE_ERR=(\d+)\s+SSE_HEX=([0-9a-fA-F]+))?"
)


def run_one(num_points, k, dim, seed, mode="separated", early_stop=0, sse_en=0, iterations=ITERATIONS):
    """Run one (N, K, DIM, seed, mode, early_stop, sse_en, iterations) test and return result dict."""
    info = write_dataset(
        REG_DIR,
        num_points=num_points,
        k=k,
        dim=dim,
        iterations=iterations,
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
        f"-Ptb_regress.ITERATIONS={iterations}",
        f"-Ptb_regress.EARLY_STOP={early_stop}",
        f"-Ptb_regress.SSE_EN={sse_en}",
    ] + RTL_FILES + [TB_FILE]

    comp = subprocess.run(cmd_compile, capture_output=True, text=True, cwd=ROOT)
    if comp.returncode != 0:
        return {
            "n": num_points, "k": k, "dim": dim, "mode": mode, "seed": seed,
            "es": early_stop, "status": "FAIL", "cycles": "-", "iters": "-",
            "cpi": "-", "lbl_err": "-", "cent_err": "-", "max_err": "-",
            "sse_err": "-", "sse_dec": "-", "sse_q24": None,
            "golden_sse_history": info["sse_history"],
            "detail": f"Compile error:\n{comp.stderr}",
        }

    sim = subprocess.run(["vvp", vvp_path], capture_output=True, text=True, cwd=ROOT)
    out = sim.stdout

    m = METRICS_RE.search(out)
    passed = ("PASS" in out and "FAIL" not in out)

    if m:
        cycles = int(m.group(6))
        iters = int(m.group(7))
        cpi = f"{(cycles / iters):.1f}" if iters else "-"
        sse_err = int(m.group(11)) if m.group(11) is not None else "-"
        if m.group(12) is not None:
            sse_q24 = int(m.group(12), 16)
            sse_dec = f"{sse_q24 / (1 << 24):.2f}"
        else:
            sse_q24 = None
            sse_dec = "-"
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
            "sse_err": sse_err,
            "sse_dec": sse_dec,
            "sse_q24": sse_q24,
            "golden_sse_history": info["sse_history"],
            "detail": out if not passed else "",
        }
    return {
        "n": num_points, "k": k, "dim": dim, "mode": mode, "seed": seed,
        "es": early_stop, "status": "FAIL", "cycles": "-", "iters": "-",
        "cpi": "-", "lbl_err": "-", "cent_err": "-", "max_err": "-",
        "sse_err": "-", "sse_dec": "-", "sse_q24": None,
        "golden_sse_history": info["sse_history"],
        "detail": out + "\n" + sim.stderr,
    }


def run_default():
    """Run the 5 baseline configs x 3 seeds (mode='separated', EARLY_STOP=0)."""
    results = []
    for (n, k, dim) in CONFIGS:
        for seed in SEEDS:
            res = run_one(n, k, dim, seed, mode="separated", early_stop=0, sse_en=0)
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
                res = run_one(n, k, dim, seed, mode=mode, early_stop=es, sse_en=0)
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


def run_sse():
    """Run original 5 configs + HARD_CONFIGS x 3 seeds x EARLY_STOP={0,1} with SSE_EN=1."""
    all_configs = [(n, k, dim, "separated") for (n, k, dim) in CONFIGS] + list(HARD_CONFIGS)
    results = []
    for (n, k, dim, mode) in all_configs:
        for seed in SEEDS:
            for es in (0, 1):
                res = run_one(n, k, dim, seed, mode=mode, early_stop=es, sse_en=1)
                results.append(res)
                if res["status"] != "PASS":
                    print(f"\n[FAILURE DETAIL] N={n}, K={k}, DIM={dim}, mode={mode}, seed={seed}, ES={es}:")
                    print(res["detail"])

    print("\n" + "=" * 124)
    print(
        f"{'Config':<14} {'Mode':<13} {'Seed':<6} {'ES':<4} {'Cycles':<8} "
        f"{'ItersUsed':<11} {'Cycles/Iter':<13} {'LblErr':<8} {'CentErr':<9} {'MaxDiff':<9} {'SSE':<12} {'SSEErr':<8} {'Result'}"
    )
    print("-" * 124)
    failures = 0
    for r in results:
        cfg = f"({r['n']},{r['k']},{r['dim']})"
        print(
            f"{cfg:<14} {r['mode']:<13} {r['seed']:<6} {r['es']:<4} {str(r['cycles']):<8} "
            f"{str(r['iters']):<11} {str(r['cpi']):<13} {str(r['lbl_err']):<8} "
            f"{str(r['cent_err']):<9} {str(r['max_err']):<9} {str(r['sse_dec']):<12} "
            f"{str(r['sse_err']):<8} {r['status']}"
        )
        if r["status"] != "PASS":
            failures += 1
    print("=" * 124)
    print(f"Total runs: {len(results)}, Passed: {len(results) - failures}, Failed: {failures}")
    if failures > 0:
        sys.exit(1)


def run_sse_monotonic():
    """Run ITERATIONS=1..5 for baseline configs + (64,4,2,'overlapping') x 3 seeds."""
    cases = [(n, k, dim, "separated") for (n, k, dim) in CONFIGS] + [
        (64, 4, 2, "overlapping"),
    ]
    rows = []
    failures = 0

    for (n, k, dim, mode) in cases:
        for seed in SEEDS:
            sse_q24_vals = []
            sse_dec_vals = []
            exact_ok = True
            for n_it in range(1, 6):
                res = run_one(
                    n, k, dim, seed,
                    mode=mode, early_stop=0, sse_en=1, iterations=n_it
                )
                hw_q24 = res["sse_q24"]
                gold_q24 = res["golden_sse_history"][n_it - 1]
                if res["status"] != "PASS" or hw_q24 != gold_q24:
                    exact_ok = False
                    print(
                        f"\n[SSE MISMATCH] N={n} K={k} DIM={dim} mode={mode} seed={seed} ITER={n_it}: "
                        f"hw_q24={hw_q24} golden_q24={gold_q24} status={res['status']}"
                    )
                    if res["detail"]:
                        print(res["detail"])
                sse_q24_vals.append(hw_q24)
                sse_dec_vals.append(res["sse_dec"])

            non_increasing = all(
                sse_q24_vals[i] is not None
                and sse_q24_vals[i - 1] is not None
                and sse_q24_vals[i] <= sse_q24_vals[i - 1]
                for i in range(1, 5)
            )
            if not exact_ok or not non_increasing:
                failures += 1

            if not non_increasing:
                verdict = "INCREASED"
            elif not exact_ok:
                verdict = "MISMATCH"
            else:
                verdict = "OK"

            rows.append({
                "n": n, "k": k, "dim": dim, "mode": mode, "seed": seed,
                "vals": sse_dec_vals, "q24": sse_q24_vals, "verdict": verdict,
            })

    print("\n" + "=" * 108)
    print(
        f"{'Config':<12} {'Mode':<13} {'Seed':<6} "
        f"{'SSE(1)':<11} {'SSE(2)':<11} {'SSE(3)':<11} {'SSE(4)':<11} {'SSE(5)':<11} {'Status'}"
    )
    print("-" * 108)
    for r in rows:
        cfg = f"({r['n']},{r['k']},{r['dim']})"
        v = r["vals"]
        print(
            f"{cfg:<12} {r['mode']:<13} {r['seed']:<6} "
            f"{v[0]:<11} {v[1]:<11} {v[2]:<11} {v[3]:<11} {v[4]:<11} {r['verdict']}"
        )
    print("=" * 108)
    print(f"Total sequences: {len(rows)}, Passed: {len(rows) - failures}, Failed: {failures}")
    if failures > 0:
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="K-Means FP16 Scaling Regression Runner")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--hard",
        action="store_true",
        help="Run only the hard configurations (overlapping, mixed_sign, outliers, 256x6x4)",
    )
    group.add_argument(
        "--sse",
        action="store_true",
        help="Run all baseline and hard configs with SSE_EN=1 and EARLY_STOP={0,1}",
    )
    group.add_argument(
        "--sse-monotonic",
        action="store_true",
        help="Check exact SSE and non-increasing SSE across ITERATIONS=1..5",
    )
    args = parser.parse_args()

    if args.hard:
        run_hard()
    elif args.sse:
        run_sse()
    elif args.sse_monotonic:
        run_sse_monotonic()
    else:
        run_default()


if __name__ == "__main__":
    main()
