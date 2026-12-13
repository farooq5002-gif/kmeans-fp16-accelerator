"""
run_tests.py – Compile and run all Verilog testbenches with iverilog and vvp.

Usage:
    python run_tests.py              # run all tests
    python run_tests.py tb_fp16_units  # run one test
    python run_tests.py tb_dist_argmin
    python run_tests.py tb_kmeans_top

This replaces `make test` for Windows environments without make.
"""

import shutil
import subprocess
import sys
import os

# Project root is where this script lives
ROOT = os.path.dirname(os.path.abspath(__file__))
RTL_DIR = os.path.join(ROOT, "rtl")
TB_DIR = os.path.join(ROOT, "tb")
DATA_DIR = os.path.join(ROOT, "data")

# ── Test definitions ──────────────────────────────────────────────────
# Each entry: (testbench_name, tb_file, list_of_rtl_files)

TESTS = {
    "tb_fp16_units": {
        "tb": "tb_fp16_units.v",
        "rtl": ["fp16_addsub.v", "fp16_mul.v", "fp16_cmp.v"],
    },
    "tb_dist_argmin": {
        "tb": "tb_dist_argmin.v",
        "rtl": ["fp16_addsub.v", "fp16_mul.v", "fp16_cmp.v",
                "dist_unit.v", "argmin_unit.v"],
    },
    "tb_kmeans_top": {
        "tb": "tb_kmeans_top.v",
        "rtl": ["fp16_addsub.v", "fp16_mul.v", "fp16_cmp.v",
                "dist_unit.v", "argmin_unit.v", "accum_update.v",
                "kmeans_top.v"],
    },
    "tb_edge_cases": {
        "tb": "tb_edge_cases.v",
        "rtl": ["fp16_addsub.v", "fp16_mul.v", "fp16_cmp.v",
                "dist_unit.v", "argmin_unit.v", "accum_update.v",
                "kmeans_top.v"],
    },
    "tb_early_stop": {
        "tb": "tb_early_stop.v",
        "rtl": ["fp16_addsub.v", "fp16_mul.v", "fp16_cmp.v",
                "dist_unit.v", "argmin_unit.v", "accum_update.v",
                "kmeans_top.v"],
    },
}


def run_test(name):
    """Compile and run one testbench. Returns True if PASS found in output."""
    if name not in TESTS:
        print(f"ERROR: Unknown test '{name}'. Available: {list(TESTS.keys())}")
        return False

    info = TESTS[name]
    tb_file = os.path.join(TB_DIR, info["tb"])
    rtl_files = [os.path.join(RTL_DIR, f) for f in info["rtl"]]
    out_file = os.path.join(ROOT, f"{name}.vvp")

    # Check all files exist
    all_files = rtl_files + [tb_file]
    for f in all_files:
        if not os.path.isfile(f):
            print(f"  FAIL {name}: missing {f}")
            return False

    for tool in ("iverilog", "vvp"):
        if not shutil.which(tool):
            print(f"  FAIL: {tool} missing from PATH. Install Icarus Verilog.")
            return False

    # Compile with iverilog
    cmd_compile = ["iverilog", "-o", out_file, "-I", RTL_DIR, "-I", DATA_DIR] + all_files
    print(f"  Compiling: {' '.join(cmd_compile)}")
    result = subprocess.run(cmd_compile, capture_output=True, text=True, cwd=ROOT)
    if result.returncode != 0:
        print(f"  COMPILE FAILED for {name}:")
        print(result.stderr)
        return False

    # Run with vvp
    cmd_run = ["vvp", out_file]
    print(f"  Running:   {' '.join(cmd_run)}")
    result = subprocess.run(cmd_run, capture_output=True, text=True, cwd=ROOT)
    print(result.stdout)
    if result.stderr:
        print(result.stderr)

    # Require the final standalone verdict, even if an earlier scenario passed.
    output = result.stdout + "\n" + result.stderr
    if result.returncode or "FAIL" in output or "ERROR:" in output:
        return False
    return "PASS" in result.stdout.splitlines()


def main():
    if len(sys.argv) > 1:
        # Run specific test(s)
        targets = sys.argv[1:]
    else:
        # Run all available tests
        targets = list(TESTS.keys())

    results = {}
    for name in targets:
        print(f"\n{'='*60}")
        print(f"TEST: {name}")
        print(f"{'='*60}")
        results[name] = run_test(name)

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    all_pass = True
    for name, result in results.items():
        if result:
            status = "PASS"
        else:
            status = "FAIL"
            all_pass = False
        print(f"  {name}: {status}")

    if all_pass:
        print("\nAll tests PASSED!")
    else:
        print("\nSome tests FAILED!")
        sys.exit(1)


if __name__ == "__main__":
    main()
