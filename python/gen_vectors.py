"""
gen_vectors.py – Generate dataset + test vectors for the K-Means FP16 accelerator.

Outputs (all in /data as hex .mem files):
  - points.mem          : 32 x 2 FP16 values (x y per line)
  - init_centroids.mem  : 3 x 2 FP16 values (first K points)
  - expected_labels.mem : 32 x 1 hex label (0, 1, or 2)
  - expected_centroids.mem : 3 x 2 FP16 hex (final centroids after 5 iters)
  - fp16_add_vectors.mem   : test vectors for FP16 adder
  - fp16_mul_vectors.mem   : test vectors for FP16 multiplier
  - fp16_cmp_vectors.mem   : test vectors for FP16 comparator

The 32 points form 3 clearly separated clusters.
The FIRST point of each cluster is placed first in the array,
so that initial centroids (first K=3 points) seed each cluster.

  Point 0 seeds cluster 0 (around  2,  2)
  Point 1 seeds cluster 1 (around 20, 20)
  Point 2 seeds cluster 2 (around  2, 20)

All values are rounded to FP16 on creation using struct.pack/unpack.
"""

import struct
import os
import random

# ── FP16 helpers ──────────────────────────────────────────────────────

def fp16(x):
    """Round a float to FP16."""
    return struct.unpack('<e', struct.pack('<e', float(x)))[0]

def fp16_hex(x):
    """Return 4-char hex string of FP16 encoding."""
    b = struct.pack('<e', float(x))
    val = int.from_bytes(b, 'little')
    return f"{val:04x}"

def fp16_add(a, b):
    return fp16(fp16(a) + fp16(b))

def fp16_sub(a, b):
    return fp16(fp16(a) - fp16(b))

def fp16_mul(a, b):
    return fp16(fp16(a) * fp16(b))

def fp16_lt(a, b):
    return fp16(a) < fp16(b)


# ── Dataset generation ────────────────────────────────────────────────

def generate_points():
    """
    Create 32 FP16 2D points in 3 well-separated clusters.
    The first 3 points are the seeds (one per cluster).
    Uses a fixed seed so the dataset is deterministic.
    """
    random.seed(42)
    points = []

    # Generate clusters with one seed point first from each
    cluster0 = []  # around (2, 2)
    cluster1 = []  # around (20, 20)
    cluster2 = []  # around (2, 20)

    # 11 points for cluster 0
    for _ in range(11):
        x = fp16(2.0 + random.uniform(-1.0, 1.0))
        y = fp16(2.0 + random.uniform(-1.0, 1.0))
        cluster0.append((x, y))

    # 11 points for cluster 1
    for _ in range(11):
        x = fp16(20.0 + random.uniform(-1.5, 1.5))
        y = fp16(20.0 + random.uniform(-1.5, 1.5))
        cluster1.append((x, y))

    # 10 points for cluster 2
    for _ in range(10):
        x = fp16(2.0 + random.uniform(-1.0, 1.0))
        y = fp16(20.0 + random.uniform(-1.0, 1.0))
        cluster2.append((x, y))

    # Arrange: seed0, seed1, seed2, then rest of cluster0, cluster1, cluster2
    points.append(cluster0[0])   # index 0 -> seed for cluster 0
    points.append(cluster1[0])   # index 1 -> seed for cluster 1
    points.append(cluster2[0])   # index 2 -> seed for cluster 2

    # Rest of cluster 0 (indices 3-12)
    for p in cluster0[1:]:
        points.append(p)

    # Rest of cluster 1 (indices 13-22)
    for p in cluster1[1:]:
        points.append(p)

    # Rest of cluster 2 (indices 23-31)
    for p in cluster2[1:]:
        points.append(p)

    return points


# ── Test vector generation ────────────────────────────────────────────

def gen_add_vectors():
    """
    Generate FP16 add/subtract test vectors.
    Format per line: a_hex b_hex expected_add_hex expected_sub_hex
    Covers: positives, negatives, zeros, large values.
    """
    pairs = [
        (1.0, 2.0),          # simple positive
        (0.0, 0.0),          # zero + zero
        (0.0, 5.5),          # zero + positive
        (5.5, 0.0),          # positive + zero
        (-3.0, 3.0),         # cancel to zero
        (-1.5, -2.5),        # two negatives
        (100.0, 200.0),      # larger values
        (0.5, 0.25),         # small values
        (65504.0, 0.0),      # max FP16
        (1000.0, -500.0),    # positive + negative
        (0.001, 0.001),      # very small
        (-0.5, 1.0),         # negative + positive
        (30000.0, 30000.0),  # large sum (may overflow to inf, but we clip)
        (1.0, -1.0),         # cancel to zero
        (10.5, 3.25),        # fractional
        (256.0, 128.0),      # powers of 2
    ]
    vectors = []
    for a, b in pairs:
        a16 = fp16(a)
        b16 = fp16(b)
        # For the overflow case, we need to handle inf
        try:
            s = fp16(a16 + b16)
        except (OverflowError, ValueError):
            s = fp16(65504.0)
        try:
            d = fp16(a16 - b16)
        except (OverflowError, ValueError):
            d = fp16(0.0)
        vectors.append((fp16_hex(a16), fp16_hex(b16), fp16_hex(s), fp16_hex(d)))
    return vectors


def gen_mul_vectors():
    """
    Generate FP16 multiply test vectors.
    Format per line: a_hex b_hex expected_product_hex
    """
    pairs = [
        (1.0, 1.0),
        (2.0, 3.0),
        (0.0, 100.0),
        (100.0, 0.0),
        (-2.0, 3.0),
        (-2.0, -3.0),
        (0.5, 0.5),
        (256.0, 2.0),
        (100.0, 100.0),
        (0.1, 10.0),          # ~1.0
        (1.5, 1.5),
        (65504.0, 1.0),       # max * 1
        (4.0, -0.25),         # = -1
        (10.0, 10.0),
        (0.001, 1000.0),      # ~1.0
        (7.5, 8.0),
    ]
    vectors = []
    for a, b in pairs:
        a16 = fp16(a)
        b16 = fp16(b)
        p = fp16(a16 * b16)
        vectors.append((fp16_hex(a16), fp16_hex(b16), fp16_hex(p)))
    return vectors


def gen_cmp_vectors():
    """
    Generate FP16 compare test vectors.
    Format per line: a_hex b_hex is_lt is_eq is_gt  (each 0 or 1)
    """
    pairs = [
        (0.0, 0.0),
        (1.0, 2.0),
        (2.0, 1.0),
        (-1.0, 1.0),
        (1.0, -1.0),
        (-2.0, -1.0),
        (-1.0, -2.0),
        (0.0, 1.0),
        (1.0, 0.0),
        (65504.0, 65504.0),
        (100.0, 65504.0),
        (65504.0, 100.0),
        (-0.0, 0.0),          # negative zero == positive zero
        (0.5, 0.5),
        (10.0, 10.5),
        (10.5, 10.0),
    ]
    vectors = []
    for a, b in pairs:
        a16 = fp16(a)
        b16 = fp16(b)
        lt = 1 if a16 < b16 else 0
        eq = 1 if a16 == b16 else 0
        gt = 1 if a16 > b16 else 0
        vectors.append((fp16_hex(a16), fp16_hex(b16), lt, eq, gt))
    return vectors


def baseline_fp16(points, k, iterations):
    """Independent paper baseline. Round every operation, including summation."""
    centers = points[:k]

    def distance(point, center):
        dx, dy = (fp16_sub(a, b) for a, b in zip(point, center))
        return fp16_add(fp16_mul(dx, dx), fp16_mul(dy, dy))

    for _ in range(iterations):
        labels = [min(range(k), key=lambda j: distance(p, centers[j])) for p in points]
        for j in range(k):
            sx = sy = 0.0
            count = 0
            for (x, y), label in zip(points, labels):
                if label == j:
                    sx = fp16_add(sx, x)
                    sy = fp16_add(sy, y)
                    count += 1
            if count:
                centers[j] = (fp16(sx / count), fp16(sy / count))
    return labels, centers


# ── Write .mem files ──────────────────────────────────────────────────

def write_mem_files():
    """Generate all .mem files in the data/ directory."""
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
    os.makedirs(data_dir, exist_ok=True)

    # 1. Generate points
    points = generate_points()
    print(f"Generated {len(points)} points")
    for i, (x, y) in enumerate(points):
        print(f"  Point {i:2d}: ({x:10.4f}, {y:10.4f})  hex=({fp16_hex(x)}, {fp16_hex(y)})")

    # 2. Run the accelerator model for comparison with the paper baseline.
    from golden_model import kmeans
    labels, centroids, _ = kmeans(points, K=3, iterations=5)

    # 3. Write points.mem  (one line per point: x_hex y_hex)
    with open(os.path.join(data_dir, 'points.mem'), 'w') as f:
        for x, y in points:
            f.write(f"{fp16_hex(x)} {fp16_hex(y)}\n")
    print(f"Wrote points.mem")

    # 4. Write init_centroids.mem (first K=3 points)
    with open(os.path.join(data_dir, 'init_centroids.mem'), 'w') as f:
        for i in range(3):
            x, y = points[i]
            f.write(f"{fp16_hex(x)} {fp16_hex(y)}\n")
    print(f"Wrote init_centroids.mem")

    # 5. Keep the paper's pure FP16 reference independent of the RTL model.
    # In particular, a Q39.24 update must never overwrite the reference means.
    ref_labels, ref_centroids = baseline_fp16(points, k=3, iterations=5)
    if labels != ref_labels:
        raise ValueError("Model labels differ from the FP16 paper baseline")
    print(f"Accelerator model centroids: {centroids}")
    labels, centroids = ref_labels, ref_centroids
    with open(os.path.join(data_dir, 'expected_labels.mem'), 'w') as f:
        for lbl in labels:
            f.write(f"{lbl:01x}\n")
    print(f"Wrote expected_labels.mem  labels={labels}")

    # 6. Write expected_centroids.mem
    with open(os.path.join(data_dir, 'expected_centroids.mem'), 'w') as f:
        for cx, cy in centroids:
            f.write(f"{fp16_hex(cx)} {fp16_hex(cy)}\n")
    print(f"Wrote expected_centroids.mem")
    for k, (cx, cy) in enumerate(centroids):
        print(f"  Centroid {k}: ({cx}, {cy})  hex=({fp16_hex(cx)}, {fp16_hex(cy)})")

    # 7. Write FP16 add test vectors
    add_vecs = gen_add_vectors()
    with open(os.path.join(data_dir, 'fp16_add_vectors.mem'), 'w') as f:
        for a, b, s, d in add_vecs:
            f.write(f"{a} {b} {s} {d}\n")
    print(f"Wrote fp16_add_vectors.mem  ({len(add_vecs)} vectors)")

    # 8. Write FP16 mul test vectors
    mul_vecs = gen_mul_vectors()
    with open(os.path.join(data_dir, 'fp16_mul_vectors.mem'), 'w') as f:
        for a, b, p in mul_vecs:
            f.write(f"{a} {b} {p}\n")
    print(f"Wrote fp16_mul_vectors.mem  ({len(mul_vecs)} vectors)")

    # 9. Write FP16 cmp test vectors
    cmp_vecs = gen_cmp_vectors()
    with open(os.path.join(data_dir, 'fp16_cmp_vectors.mem'), 'w') as f:
        for a, b, lt, eq, gt in cmp_vecs:
            f.write(f"{a} {b} {lt} {eq} {gt}\n")
    print(f"Wrote fp16_cmp_vectors.mem  ({len(cmp_vecs)} vectors)")


if __name__ == "__main__":
    write_mem_files()
