"""
benchmark_results.py – Part C Scaling & EARLY_STOP Comparison Table + VCD Generator.

Runs every regress.py configuration (with 3 seeds each) under both EARLY_STOP=0
and EARLY_STOP=1, verifies all outputs against the Python golden model, and prints:
  1. Per-run table showing cycles, iterations_used, cycles/iteration, and PASS/FAIL.
  2. Side-by-side summary comparing EARLY_STOP=0 vs EARLY_STOP=1 per configuration.

Also dumps VCD waveforms for (N=64, K=4, DIM=2, seed=101) with both
EARLY_STOP=0 and EARLY_STOP=1, containing the clear signals:
  state, point_index, d0, d1, d2, label, centroids_out, done, iterations_used.
"""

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
SEEDS = [101, 202, 303]
ITERATIONS = 5

# Configuration selected for VCD waveform dumps
VCD_CFG = (64, 4, 2)
VCD_SEED = 101


def run_case(n, k, dim, seed, early_stop, dump_vcd=False, vcd_name=""):
    """Run one hardware simulation and return parsed metrics."""
    write_dataset(
        REG_DIR,
        num_points=n,
        k=k,
        dim=dim,
        iterations=ITERATIONS,
        seed=seed,
        early_stop=bool(early_stop),
    )

    vvp_path = os.path.join(ROOT, "tb_regress.vvp")
    cmd = [
        "iverilog",
        "-o", vvp_path,
        f"-Ptb_regress.NUM_POINTS={n}",
        f"-Ptb_regress.K={k}",
        f"-Ptb_regress.DIM={dim}",
        f"-Ptb_regress.ITERATIONS={ITERATIONS}",
        f"-Ptb_regress.EARLY_STOP={early_stop}",
        f"-Ptb_regress.DUMP_VCD={1 if dump_vcd else 0}",
    ]
    if dump_vcd and vcd_name:
        cmd.append(f'-Ptb_regress.VCD_FILE="{vcd_name}"')
    cmd += RTL_FILES + [TB_FILE]

    comp = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if comp.returncode != 0:
        return {"status": "FAIL", "detail": comp.stderr}

    sim = subprocess.run(["vvp", vvp_path], capture_output=True, text=True, cwd=ROOT)
    out = sim.stdout
    m = re.search(
        r"METRICS:\s+N=(\d+)\s+K=(\d+)\s+DIM=(\d+)\s+ITER=(\d+)\s+ES=(\d+)\s+"
        r"CYCLES=(\d+)\s+ITERS=(\d+)\s+LABEL_ERR=(\d+)\s+CENT_ERR=(\d+)\s+MAX_ERR_PCT=([0-9.]+)",
        out,
    )
    passed = ("PASS" in out and "FAIL" not in out)
    if not m:
        return {"status": "FAIL", "detail": out + "\n" + sim.stderr}

    cycles = int(m.group(6))
    iters = int(m.group(7))
    return {
        "n": n, "k": k, "dim": dim, "seed": seed, "es": early_stop,
        "cycles": cycles,
        "iters": iters,
        "cpi": cycles / iters if iters else 0.0,
        "lbl_err": int(m.group(8)),
        "cent_err": int(m.group(9)),
        "max_err": float(m.group(10)),
        "status": "PASS" if passed else "FAIL",
        "detail": out if not passed else "",
    }


def main():
    all_rows = []
    failures = 0

    for (n, k, dim) in CONFIGS:
        for seed in SEEDS:
            for es in (0, 1):
                dump = ((n, k, dim) == VCD_CFG and seed == VCD_SEED)
                vcd_file = f"tb_scale_{n}x{k}x{dim}_es{es}.vcd" if dump else ""
                r = run_case(n, k, dim, seed, es, dump_vcd=dump, vcd_name=vcd_file)
                all_rows.append(r)
                if r["status"] != "PASS":
                    failures += 1
                    print(f"[FAIL] N={n} K={k} DIM={dim} seed={seed} ES={es}:\n{r.get('detail','')}")

    print("\n" + "=" * 88)
    print("FULL SCALING RESULTS (EARLY_STOP=0 vs EARLY_STOP=1)")
    print("=" * 88)
    print(f"{'Config (N,K,DIM)':<17} {'Seed':<6} {'ES':<4} {'Cycles':<8} {'Iters':<7} {'Cyc/Iter':<10} {'MaxDiff':<9} {'Status'}")
    print("-" * 88)
    for r in all_rows:
        cfg = f"({r['n']},{r['k']},{r['dim']})"
        diff_s = f"{r['max_err']:.4f}%"
        print(
            f"{cfg:<17} {r['seed']:<6} {r['es']:<4} {r['cycles']:<8} "
            f"{r['iters']:<7} {r['cpi']:<10.1f} {diff_s:<9} {r['status']}"
        )

    print("\n" + "=" * 88)
    print("PER-CONFIGURATION SUMMARY (Averaged Over 3 Seeds)")
    print("=" * 88)
    print(f"{'Config (N,K,DIM)':<17} {'ES=0 Cyc(It)':<14} {'ES=1 Cyc(It)':<14} {'Cyc/Iter':<10} {'Speedup':<9} {'AllPass'}")
    print("-" * 88)
    for (n, k, dim) in CONFIGS:
        r0 = [r for r in all_rows if (r["n"], r["k"], r["dim"]) == (n, k, dim) and r["es"] == 0]
        r1 = [r for r in all_rows if (r["n"], r["k"], r["dim"]) == (n, k, dim) and r["es"] == 1]
        c0 = sum(x["cycles"] for x in r0) / len(r0)
        i0 = sum(x["iters"] for x in r0) / len(r0)
        c1 = sum(x["cycles"] for x in r1) / len(r1)
        i1 = sum(x["iters"] for x in r1) / len(r1)
        cpi = r0[0]["cpi"]
        sp = f"{(c0 / c1 if c1 else 1.0):.2f}x"
        ok = all(x["status"] == "PASS" for x in r0 + r1)
        cfg = f"({n},{k},{dim})"
        es0_s = f"{c0:.0f} ({i0:.0f})"
        es1_s = f"{c1:.0f} ({i1:.1f})"
        print(f"{cfg:<17} {es0_s:<14} {es1_s:<14} {cpi:<10.1f} {sp:<9} {'PASS' if ok else 'FAIL'}")

    print("=" * 88)
    print(f"VCDs dumped for (N={VCD_CFG[0]}, K={VCD_CFG[1]}, DIM={VCD_CFG[2]}, seed={VCD_SEED}):")
    print(f"  - tb_scale_{VCD_CFG[0]}x{VCD_CFG[1]}x{VCD_CFG[2]}_es0.vcd")
    print(f"  - tb_scale_{VCD_CFG[0]}x{VCD_CFG[1]}x{VCD_CFG[2]}_es1.vcd")
    print(f"Total runs: {len(all_rows)}, Passed: {len(all_rows) - failures}, Failed: {failures}")

    if failures > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
