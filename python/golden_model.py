"""
golden_model.py – Pure-Python FP16 K-Means clustering golden model.

This is the reference implementation for the Verilog accelerator.
It performs K-Means clustering using IEEE 754 half-precision (FP16)
arithmetic, emulated via struct.pack/unpack after every operation.

Algorithm:
  1. Load 32 2D points and pick the first K=3 as initial centroids.
  2. For 5 iterations:
     a. ASSIGN – for each point, compute squared Euclidean distance
        to every centroid: d2 = (x-cx)^2 + (y-cy)^2 (no sqrt).
        Assign point to the nearest centroid (smallest d2).
     b. UPDATE – for each cluster, compute the mean of its assigned
        points.  If a cluster is empty, keep its old centroid.
  3. Output final labels (one per point) and final centroids.

No numpy.  FP16 rounding is done with struct after every arithmetic op.
"""

import struct


# ── FP16 helpers ──────────────────────────────────────────────────────

def fp16(x):
    """Round a Python float to the nearest FP16 value (round-to-nearest-even)."""
    return struct.unpack('<e', struct.pack('<e', float(x)))[0]

def fp16_add(a, b):
    """FP16 addition with rounding."""
    return fp16(fp16(a) + fp16(b))

def fp16_sub(a, b):
    """FP16 subtraction with rounding."""
    return fp16(fp16(a) - fp16(b))

def fp16_mul(a, b):
    """FP16 multiplication with rounding."""
    return fp16(fp16(a) * fp16(b))

def fp16_div(a, b):
    """FP16 division with rounding."""
    if fp16(b) == 0.0:
        return fp16(a)  # Safety: shouldn't happen with non-empty clusters
    return fp16(fp16(a) / fp16(b))

def fp16_lt(a, b):
    """Return True if fp16(a) < fp16(b)."""
    return fp16(a) < fp16(b)

def float_to_hex(x):
    """Convert a Python float to a 4-digit FP16 hex string."""
    return struct.pack('<e', float(x)).hex()


# ── K-Means ───────────────────────────────────────────────────────────

def squared_euclidean_distance(px, py, cx, cy):
    """Compute d2 = (px-cx)^2 + (py-cy)^2 in FP16."""
    dx = fp16_sub(px, cx)
    dy = fp16_sub(py, cy)
    dx2 = fp16_mul(dx, dx)
    dy2 = fp16_mul(dy, dy)
    return fp16_add(dx2, dy2)


def kmeans(points, K=3, iterations=5):
    """
    Run K-Means clustering in FP16.

    Args:
        points: list of (x, y) tuples (already in FP16).
        K: number of clusters.
        iterations: fixed iteration count.

    Returns:
        labels: list of int (cluster index per point).
        centroids: list of (cx, cy) tuples (FP16 values).
    """
    N = len(points)

    # Initial centroids = first K points
    centroids = [(fp16(points[i][0]), fp16(points[i][1])) for i in range(K)]
    labels = [0] * N

    for it in range(iterations):
        # ── ASSIGN ──
        for i in range(N):
            px, py = fp16(points[i][0]), fp16(points[i][1])
            best_k = 0
            best_d = squared_euclidean_distance(px, py, centroids[0][0], centroids[0][1])
            for k in range(1, K):
                d = squared_euclidean_distance(px, py, centroids[k][0], centroids[k][1])
                if fp16_lt(d, best_d):
                    best_d = d
                    best_k = k
            labels[i] = best_k

        # ── UPDATE ──
        new_centroids = []
        for k in range(K):
            sum_x = fp16(0.0)
            sum_y = fp16(0.0)
            count = 0
            for i in range(N):
                if labels[i] == k:
                    sum_x = fp16_add(sum_x, fp16(points[i][0]))
                    sum_y = fp16_add(sum_y, fp16(points[i][1]))
                    count += 1
            if count == 0:
                # Empty cluster keeps its centroid
                new_centroids.append(centroids[k])
            else:
                cx = fp16_div(sum_x, fp16(float(count)))
                cy = fp16_div(sum_y, fp16(float(count)))
                new_centroids.append((cx, cy))
        centroids = new_centroids

        print(f"  Iteration {it}: labels = {labels}")
        for k in range(K):
            print(f"    Centroid {k}: ({centroids[k][0]}, {centroids[k][1]})")

    return labels, centroids


# ── Main: run with dataset from gen_vectors.py ────────────────────────

if __name__ == "__main__":
    from gen_vectors import generate_points
    points = generate_points()
    print(f"Running K-Means on {len(points)} points, K=3, 5 iterations (FP16)")
    labels, centroids = kmeans(points, K=3, iterations=5)
    print(f"\nFinal labels:    {labels}")
    print(f"Final centroids: {centroids}")
