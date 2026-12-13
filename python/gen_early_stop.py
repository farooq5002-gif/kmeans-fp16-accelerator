"""
gen_early_stop.py – Generate 3 test datasets for Part B (EARLY_STOP convergence).

Outputs go into data/early_stop/ (leaving existing data/ files untouched):
  1. one_iter:  N=12, K=3, DIM=2, max ITER=5 -> converges in 1 iteration
  2. several:   N=16, K=3, DIM=2, max ITER=8 -> converges in 3..5 iterations (< max)
  3. max_iter:  N=16, K=3, DIM=2, max ITER=2 -> hits maximum iterations (2)

Pure Python standard library only.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
from golden_model import fp16, fp16_hex, kmeans


def write_case(subdir, points, k, iterations, early_stop):
    out_dir = os.path.join(ROOT, "data", "early_stop", subdir)
    os.makedirs(out_dir, exist_ok=True)
    pts = [tuple(fp16(v) for v in p) for p in points]
    labels, centroids, iters_used = kmeans(
        pts, K=k, iterations=iterations, early_stop=early_stop, verbose=False
    )

    with open(os.path.join(out_dir, "points.mem"), "w") as f:
        for p in pts:
            f.write(" ".join(fp16_hex(v) for v in p) + "\n")
    with open(os.path.join(out_dir, "init_centroids.mem"), "w") as f:
        for i in range(k):
            f.write(" ".join(fp16_hex(v) for v in pts[i]) + "\n")
    with open(os.path.join(out_dir, "expected_labels.mem"), "w") as f:
        for lbl in labels:
            f.write(f"{lbl:x}\n")
    with open(os.path.join(out_dir, "expected_centroids.mem"), "w") as f:
        for c in centroids:
            f.write(" ".join(fp16_hex(v) for v in c) + "\n")

    print(f"[{subdir}] N={len(pts)} K={k} max_iter={iterations} early_stop={early_stop} -> iterations_used={iters_used}")
    return iters_used


def main():
    # Case 1: Converges in 1 iteration (mean of each cluster == its initial seed)
    pts_one = [
        # Seeds (0, 1, 2)
        (2.0,  2.0),
        (20.0, 20.0),
        (2.0,  20.0),
        # Cluster 0 symmetric around (2,2) -> mean = (2,2)
        (1.0,  2.0),
        (3.0,  2.0),
        (2.0,  2.0),
        # Cluster 1 symmetric around (20,20) -> mean = (20,20)
        (19.0, 20.0),
        (21.0, 20.0),
        (20.0, 20.0),
        # Cluster 2 symmetric around (2,20) -> mean = (2,20)
        (1.0,  20.0),
        (3.0,  20.0),
        (2.0,  20.0),
    ]
    u1 = write_case("one_iter", pts_one, k=3, iterations=5, early_stop=True)
    assert u1 == 1, f"Expected 1 iteration, got {u1}"

    # Case 2: Needs several iterations (>2, <8) before stabilizing
    # A chain of points along x with closely spaced initial seeds on the left
    # pulls centroids rightward step by step across multiple iterations.
    pts_chain = [
        # Seeds (0, 1, 2) all initially near the left side
        (0.0,  0.0),
        (2.0,  0.0),
        (4.0,  0.0),
        # Points gradually pulling cluster 2 -> cluster 1 -> cluster 0 rightward
        (1.0,  0.0),
        (3.0,  0.0),
        (6.0,  0.0),
        (8.0,  0.0),
        (10.0, 0.0),
        (12.0, 0.0),
        (15.0, 0.0),
        (18.0, 0.0),
        (22.0, 0.0),
        (26.0, 0.0),
        (30.0, 0.0),
        (35.0, 0.0),
        (40.0, 0.0),
    ]
    u2 = write_case("several", pts_chain, k=3, iterations=8, early_stop=True)
    assert 2 < u2 < 8, f"Expected 2 < iters < 8, got {u2}"

    # Case 3: Same chain with max ITERATIONS=2 -> hits maximum before converging
    u3 = write_case("max_iter", pts_chain, k=3, iterations=2, early_stop=True)
    assert u3 == 2, f"Expected 2 (max), got {u3}"


if __name__ == "__main__":
    main()
