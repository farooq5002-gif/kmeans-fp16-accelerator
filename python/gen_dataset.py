"""
gen_dataset.py – Pure-Python parameterized K-Means dataset & golden-output generator.

Generates NUM_POINTS points in DIM dimensions arranged into K clusters for a
given random seed and dataset mode (separated, overlapping, mixed_sign, outliers),
runs the hardware-matched Q39.24 FP16 golden model, and writes:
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


VALID_MODES = ("separated", "overlapping", "mixed_sign", "outliers")


def _clip_fp16(val):
    """Clip coordinate to [-60, 60] and round to FP16 so d2 never saturates."""
    clipped = max(-60.0, min(60.0, float(val)))
    return fp16(clipped)


def generate_clustered_points(
    num_points=32,
    k=3,
    dim=2,
    seed=42,
    spread=None,
    min_sep=None,
    mode="separated",
):
    """
    Generate `num_points` FP16 points in `dim` dimensions grouped into `k`
    clusters. Indices 0..k-1 are one seed point from each cluster so initial
    centroids (first K points) seed every cluster cleanly.

    Modes:
      - separated:   well-separated clusters (min_sep=14.0, spread=1.5)
      - overlapping: closer centers (min_sep=6.0) and wider spread (4.0)
      - mixed_sign:  centers alternate positive/negative across cluster & dim
      - outliers:    separated clusters plus ~3/64 far points (25..30 away),
                     never placed in the first K seed points
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode '{mode}'. Choose from {VALID_MODES}")

    if mode == "overlapping":
        eff_spread = 4.0 if spread is None else spread
        eff_min_sep = 6.0 if min_sep is None else min_sep
    else:
        eff_spread = 1.5 if spread is None else spread
        eff_min_sep = 14.0 if min_sep is None else min_sep

    rng = random.Random(seed)

    # Pick k cluster centers inside [-40, 40]^dim
    centers = []
    attempts = 0
    while len(centers) < k:
        if mode == "mixed_sign":
            c_idx = len(centers)
            cand = [
                (1.0 if ((c_idx + d) % 2 == 0) else -1.0) * rng.uniform(5.0, 40.0)
                for d in range(dim)
            ]
        else:
            cand = [rng.uniform(-40.0, 40.0) for _ in range(dim)]

        ok = True
        for prev in centers:
            dist = math.sqrt(sum((cand[d] - prev[d]) ** 2 for d in range(dim)))
            if dist < eff_min_sep:
                ok = False
                break
        if ok:
            centers.append(cand)
        attempts += 1
        if attempts > 5000:
            # Fallback: deterministic separation if random placement gets crowded
            if mode == "mixed_sign":
                c_idx = len(centers)
                centers.append([
                    (1.0 if ((c_idx + d) % 2 == 0) else -1.0) * (10.0 + ((c_idx * 7) % 30))
                    for d in range(dim)
                ])
            else:
                centers.append([(len(centers) * eff_min_sep) % 80 - 40.0 for _ in range(dim)])

    # Distribute num_points roughly evenly across k clusters (at least 1 each)
    clusters = [[] for _ in range(k)]
    for i in range(num_points):
        c_idx = i % k
        pt = tuple(
            _clip_fp16(centers[c_idx][d] + rng.uniform(-eff_spread, eff_spread))
            for d in range(dim)
        )
        clusters[c_idx].append(pt)

    # First K points = 1 seed per cluster, followed by remaining points
    points = [clusters[c][0] for c in range(k)]
    point_clusters = list(range(k))
    for c in range(k):
        points.extend(clusters[c][1:])
        point_clusters.extend([c] * (len(clusters[c]) - 1))

    # In outliers mode, perturb ~3 points per 64 (never in 0..k-1) by distance 25..30
    if mode == "outliers" and num_points > k:
        num_outliers = max(1, round(num_points * 3 / 64))
        num_outliers = min(num_outliers, num_points - k)
        outlier_indices = rng.sample(range(k, num_points), num_outliers)
        for idx in outlier_indices:
            c_idx = point_clusters[idx]
            center = centers[c_idx]
            # Aim away from [-60, 60] boundaries so the full 25..30 offset fits
            raw_dir = []
            for d in range(dim):
                if center[d] > 20.0:
                    s = -1.0
                elif center[d] < -20.0:
                    s = 1.0
                else:
                    s = rng.choice([-1.0, 1.0])
                raw_dir.append(s * rng.uniform(0.3, 1.0))
            norm = math.sqrt(sum(v * v for v in raw_dir))
            far_dist = rng.uniform(25.0, 30.0)
            points[idx] = tuple(
                _clip_fp16(center[d] + (raw_dir[d] / norm) * far_dist)
                for d in range(dim)
            )

    return points


def write_dataset(
    out_dir,
    num_points=32,
    k=3,
    dim=2,
    iterations=5,
    seed=42,
    early_stop=False,
    mode="separated",
):
    """Generate dataset, run golden model, write .mem files, return summary dict."""
    os.makedirs(out_dir, exist_ok=True)
    points = generate_clustered_points(
        num_points=num_points, k=k, dim=dim, seed=seed, mode=mode
    )
    labels, centroids, iters_used, sse_final, sse_history = kmeans(
        points, K=k, iterations=iterations, early_stop=early_stop, verbose=False, return_sse=True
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

    with open(os.path.join(out_dir, "expected_sse.mem"), "w") as f:
        f.write(f"{sse_final & 0xFFFFFFFFFFFFFFFF:016x}\n")

    return {
        "num_points": num_points,
        "k": k,
        "dim": dim,
        "iterations": iterations,
        "seed": seed,
        "mode": mode,
        "labels": labels,
        "centroids": centroids,
        "iterations_used": iters_used,
        "sse": sse_final,
        "sse_history": sse_history,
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
    p.add_argument(
        "--mode",
        type=str,
        choices=list(VALID_MODES),
        default="separated",
        help="Cluster geometry mode",
    )
    args = p.parse_args()

    info = write_dataset(
        args.out_dir,
        args.num_points,
        args.k,
        args.dim,
        args.iterations,
        args.seed,
        mode=args.mode,
    )
    print(
        f"Generated N={info['num_points']}, K={info['k']}, DIM={info['dim']}, "
        f"seed={info['seed']}, mode={info['mode']} -> {args.out_dir}"
    )
