"""
golden_model.py – Pure-Python FP16 K-Means clustering golden model.

Matches the Verilog hardware accelerator bit-for-bit:
  - ASSIGN: Squared Euclidean distance d2 = sum_{d=0..DIM-1} (p[d] - c[d])^2
    computed in FP16 using struct.pack('<e', ...) after every op.
  - UPDATE: Accumulates point coordinates per cluster in signed 64-bit
    Q39.24 fixed-point, multiplies by precomputed Q1.24 reciprocal
    recip_lut[count] = ((1 << 24) + (count >> 1)) // count, shifts right
    by 24, and rounds once back to FP16 (round-to-nearest-even).
    Empty clusters keep their previous centroid.

Supports arbitrary NUM_POINTS, K, DIM, ITERATIONS, and optional early_stop.
Pure Python standard library only (no numpy).
"""

import struct


# ── FP16 helpers ──────────────────────────────────────────────────────

def fp16(x):
    """Round a Python float to IEEE 754 binary16 (round-to-nearest-even)."""
    try:
        packed = struct.pack('<e', float(x))
    except OverflowError:
        # Saturate to max normal FP16 (+/-65504.0), matching RTL saturation
        return -65504.0 if float(x) < 0.0 else 65504.0
    val = struct.unpack('<e', packed)[0]
    # Flush infinities to max normal FP16 (65504.0), flush subnormals to 0.0
    bits = int.from_bytes(packed, 'little')
    exp = (bits >> 10) & 0x1F
    sign = (bits >> 15) & 1
    if exp == 31:
        return -65504.0 if sign else 65504.0
    if exp == 0:
        return 0.0
    return val

def fp16_bits(x):
    """Return 16-bit integer encoding of fp16(x)."""
    packed = struct.pack('<e', float(fp16(x)))
    return int.from_bytes(packed, 'little')

def fp16_hex(x):
    """Return 4-char hex string of FP16 encoding."""
    return f"{fp16_bits(x):04x}"

def fp16_from_bits(bits):
    """Convert 16-bit integer encoding to Python float."""
    return struct.unpack('<e', (bits & 0xFFFF).to_bytes(2, 'little'))[0]

def fp16_add(a, b):
    """FP16 addition with rounding."""
    return fp16(fp16(a) + fp16(b))

def fp16_sub(a, b):
    """FP16 subtraction with rounding."""
    return fp16(fp16(a) - fp16(b))

def fp16_mul(a, b):
    """FP16 multiplication with rounding."""
    return fp16(fp16(a) * fp16(b))

def fp16_lt(a, b):
    """Return True if fp16(a) < fp16(b)."""
    return fp16(a) < fp16(b)


# ── Hardware-matching Q39.24 + Reciprocal LUT helpers ─────────────────

def fp16_to_q24(val):
    """Convert FP16 float to signed 64-bit Q39.24 integer (matches accum_update.v)."""
    bits = fp16_bits(val)
    sign = (bits >> 15) & 1
    exp  = (bits >> 10) & 0x1F
    man  = bits & 0x3FF
    if exp == 0:
        return 0
    full_man = (1 << 10) | man
    mag = full_man << (exp - 1)
    return -mag if sign else mag


def q24_to_fp16(q_val):
    """Convert signed 64-bit Q39.24 integer to FP16 float (matches accum_update.v)."""
    if q_val == 0:
        return 0.0
    sign = 1 if q_val < 0 else 0
    mag  = -q_val if q_val < 0 else q_val

    msb = mag.bit_length() - 1
    exp_val = msb - 9

    # Align leading 1 to bit 62
    if msb <= 62:
        mag_norm = mag << (62 - msb)
    else:
        mag_norm = mag >> (msb - 62)

    man_rounded = (mag_norm >> 52) & 0x7FF
    round_bit   = (mag_norm >> 51) & 1
    sticky      = 1 if (mag_norm & ((1 << 51) - 1)) != 0 else 0

    if round_bit and (sticky or (man_rounded & 1)):
        man_rounded += 1
        if man_rounded == 0x800:
            man_rounded >>= 1
            exp_val += 1

    if exp_val <= 0:
        return 0.0
    if exp_val >= 31:
        bits = (sign << 15) | (30 << 10) | 0x3FF
    else:
        bits = (sign << 15) | (exp_val << 10) | (man_rounded & 0x3FF)
    return fp16_from_bits(bits)


def make_recip_lut(max_count):
    """Precompute Q1.24 reciprocal table matching accum_update.v."""
    return {c: ((1 << 24) + (c >> 1)) // c for c in range(1, max_count + 1)}


# ── K-Means (Arbitrary DIM, K, NUM_POINTS) ────────────────────────────

def squared_euclidean_distance(point, centroid):
    """Compute d2 = sum_{d} (point[d] - centroid[d])^2 in FP16."""
    acc = fp16(0.0)
    for d in range(len(point)):
        diff = fp16_sub(point[d], centroid[d])
        sq   = fp16_mul(diff, diff)
        acc  = sq if d == 0 else fp16_add(acc, sq)
    return acc


def kmeans(points, K=3, iterations=5, early_stop=False, verbose=False, return_sse=False):
    """
    Run K-Means clustering matching RTL hardware exactly.

    Args:
        points:     list of D-tuples (already or converted to FP16).
        K:          number of clusters.
        iterations: maximum number of iterations.
        early_stop: if True, stop when updated centroids == previous centroids.
        verbose:    print per-iteration progress if True.
        return_sse: if True, also return (sse_final, sse_history) in Q39.24.

    Returns:
        When return_sse=False: (labels, centroids, iterations_used)
        When return_sse=True:  (labels, centroids, iterations_used, sse_final, sse_history)
    """
    N = len(points)
    DIM = len(points[0])
    recip_lut = make_recip_lut(N)

    # Initial centroids = first K points
    centroids = [tuple(fp16(points[i][d]) for d in range(DIM)) for i in range(K)]
    labels = [0] * N
    iterations_used = 0
    sse_history = []

    for it in range(iterations):
        iterations_used = it + 1

        # ── ASSIGN + Q39.24 ACCUMULATE ──
        sums = [[0] * DIM for _ in range(K)]
        counts = [0] * K
        sse_iter = 0

        for i in range(N):
            pt = tuple(fp16(points[i][d]) for d in range(DIM))
            best_k = 0
            best_d = squared_euclidean_distance(pt, centroids[0])
            for k in range(1, K):
                d = squared_euclidean_distance(pt, centroids[k])
                if fp16_lt(d, best_d):
                    best_d = d
                    best_k = k
            labels[i] = best_k
            counts[best_k] += 1
            sse_iter += fp16_to_q24(best_d)
            for d in range(DIM):
                sums[best_k][d] += fp16_to_q24(pt[d])

        sse_history.append(sse_iter)

        # ── UPDATE (Q39.24 * recip_lut[count] >> 24 -> FP16) ──
        new_centroids = []
        for k in range(K):
            if counts[k] == 0:
                new_centroids.append(centroids[k])
            else:
                r = recip_lut[counts[k]]
                new_c = tuple(
                    q24_to_fp16((sums[k][d] * r) >> 24)
                    for d in range(DIM)
                )
                new_centroids.append(new_c)

        converged = (new_centroids == centroids)
        centroids = new_centroids

        if verbose:
            print(f"  Iteration {it}: labels = {labels}, sse_q24 = {sse_iter}")
            for k in range(K):
                print(f"    Centroid {k}: {centroids[k]}")

        if early_stop and converged:
            break

    if return_sse:
        sse_final = sse_history[-1] if sse_history else 0
        return labels, centroids, iterations_used, sse_final, sse_history
    return labels, centroids, iterations_used


# ── Main: verify with dataset from gen_vectors.py ─────────────────────

if __name__ == "__main__":
    from gen_vectors import generate_points
    points = generate_points()
    print(f"Running hardware-matched K-Means on {len(points)} points, K=3, 5 iterations")
    labels, centroids, iters = kmeans(points, K=3, iterations=5, verbose=True)
    print(f"\nIterations used: {iters}")
    print(f"Final labels:    {labels}")
    print(f"Final centroids: {[(c, tuple(fp16_hex(v) for v in c)) for c in centroids]}")
