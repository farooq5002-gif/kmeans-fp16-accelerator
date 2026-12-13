"""
gen_dataset.py – Pure-Python parameterized K-Means dataset & golden-output generator.

Generates NUM_POINTS points in DIM dimensions arranged into K well-separated
random clusters for a given random seed, runs the hardware-matched Q39.24 FP16
golden model, and writes:
  - points.mem             (NUM_POINTS x DIM FP16 hex words)
  - init_centroids.mem     (K x DIM FP16 hex words; first K points)
  - expected_labels.mem    (NUM_POINTS hex labels)
  - expected_centroids.mem (K x DIM FP16 hex words)

No numpy (standard library only).
"""

import os
import random
import math
from golden_model import fp16, fp16_hex, kmeans


def generate_clustered_points(num_points=32, k=3, dim=2, seed=42, spread=1.5, min_sep=14.0):
    """
    Generate `num_points` FP16 points in `dim` dimensions grouped into `k`
    well-separated clusters. Indices 0..k-1 are one seed point from each
    cluster so initial centroids (first K points) seed every cluster cleanly.
    """
    rng = random.Random(seed)

    # Pick k well-separated cluster centers inside [-40, 40]^dim
    centers = []
    attempts = 0
    while len(centers) < k:
        cand = [rng.uniform(-40.0, 40.0) for _ in range(dim)]
        ok = True
        for prev in centers:
            dist = math.sqrt(sum((cand[d] - prev[d]) ** 2 for d in range(dim)))
            if dist < min_sep:
                ok = False
                break
        if ok:
            centers.append(cand)
        attempts += 1
        if attempts > 5000:
            # Fallback: grid-like separation if random placement gets crowded
            centers.append([(len(centers) * min_sep) % 80 - 40.0 for _ in range(dim)])

    # Distribute num_points roughly evenly across k clusters (at least 1 each)
    clusters = [[] for _ in range(k)]
    for i in range(num_points):
        c_idx = i % k
        pt = tuple(
            fp16(centers[c_idx][d] + rng.uniform(-spread, spread))
            for d in range(dim)
        )
        clusters[c_idx].append(pt)

    # First K points = 1 seed per cluster, followed by remaining points
    points = [clusters[c][0] for c in range(k)]
    for c in range(k):
        points.extend(clusters[c][1:])

    return points


def write_dataset(out_dir, num_points=32, k=3, dim=2, iterations=5, seed=42, early_stop=False):
    """Generate dataset, run golden model, write .mem files, return summary dict."""
    os.makedirs(out_dir, exist_ok=True)
    points = generate_clustered_points(num_points=num_points, k=k, dim=dim, seed=seed)
    labels, centroids, iters_used = kmeans(
        points, K=k, iterations=iterations, early_stop=early_stop, verbose=False
    )

    with open(os.path.join(out_dir, "points.mem"), "w") as f:
        for pt in points:
            f.write(" ".join(fp16_hex(v) for v in pt) + "\n")

    with open(os.path.join(out_dir, "init_centroids.mem"), "w") as f:
        for i in range(k):
            f.write(" ".join(fp16_hex(v) for v in points[i]) + "\n")

    with open(os.path.join(out_dir, "expected_labels.mem"), "w") as f:
        for lbl in labels:
            f.write(f"{lbl:x}\n")

    with open(os.path.join(out_dir, "expected_centroids.mem"), "w") as f:
        for c in centroids:
            f.write(" ".join(fp16_hex(v) for v in c) + "\n")

    return {
        "num_points": num_points,
        "k": k,
        "dim": dim,
        "iterations": iterations,
        "seed": seed,
        "labels": labels,
        "centroids": centroids,
        "iterations_used": iters_used,
    }


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Generate parameterized K-Means FP16 dataset")
    p.add_argument("--num-points", type=int, default=32)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--dim", type=int, default=2)
    p.add_argument("--iterations", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default="data/regress")
    args = p.parse_args()

    info = write_dataset(
        args.out_dir, args.num_points, args.k, args.dim, args.iterations, args.seed
    )
    print(f"Generated N={info['num_points']}, K={info['k']}, DIM={info['dim']}, seed={info['seed']} -> {args.out_dir}")
