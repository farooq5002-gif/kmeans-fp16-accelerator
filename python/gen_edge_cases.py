"""
gen_edge_cases.py – Generate .mem files for three edge-case scenarios.

Scenario 1 – Empty cluster:
  8 points, K=3.  Seeds: (1,1), (10,10), (50,50).
  All 8 points are near (1,1) or (10,10).  Cluster 2 is always empty,
  so its centroid must stay at its initial value (50,50).

Scenario 2 – Identical points:
  8 points, all exactly (5.0, 5.0).  K=3.
  Initial centroids are all the same point.
  All points should go to cluster 0 (lowest-index tie-break).

Scenario 3 – Large values near 65504:
  8 points with coordinates near the FP16 max (65504).
  Squared distances may saturate, but the design must not hang
  and final centroids must be valid FP16 values.
"""

import struct, os

def fp16(x):
    return struct.unpack('<e', struct.pack('<e', float(x)))[0]

def fp16_hex(x):
    b = struct.pack('<e', float(x))
    val = int.from_bytes(b, 'little')
    return f"{val:04x}"

data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')

# ── Scenario 1: Empty Cluster ─────────────────────────────────
# 8 points, K=3.  First 3 are seeds.
# Seed 0 = (1,1), Seed 1 = (10,10), Seed 2 = (50,50)
# Remaining 5 points are near cluster 0 or cluster 1.
# No point is anywhere near (50,50) so cluster 2 is always empty.
empty_pts = [
    (1.0,  1.0),    # 0 – seed for cluster 0
    (10.0, 10.0),   # 1 – seed for cluster 1
    (50.0, 50.0),   # 2 – seed for cluster 2 (will stay empty)
    (1.5,  1.5),    # 3 – cluster 0
    (2.0,  1.0),    # 4 – cluster 0
    (1.0,  2.0),    # 5 – cluster 0
    (9.5,  10.5),   # 6 – cluster 1
    (10.5, 9.5),    # 7 – cluster 1
]
empty_pts = [(fp16(x), fp16(y)) for x, y in empty_pts]

with open(os.path.join(data_dir, 'edge_empty_points.mem'), 'w') as f:
    for x, y in empty_pts:
        f.write(f"{fp16_hex(x)} {fp16_hex(y)}\n")

with open(os.path.join(data_dir, 'edge_empty_centroids.mem'), 'w') as f:
    for i in range(3):
        f.write(f"{fp16_hex(empty_pts[i][0])} {fp16_hex(empty_pts[i][1])}\n")

print("Empty cluster scenario:")
for i, (x, y) in enumerate(empty_pts):
    print(f"  pt[{i}] = ({x}, {y})  [{fp16_hex(x)}, {fp16_hex(y)}]")
print(f"  Cluster 2 centroid must stay at ({empty_pts[2][0]}, {empty_pts[2][1]})")
print(f"  Cluster 2 centroid hex: [{fp16_hex(empty_pts[2][0])}, {fp16_hex(empty_pts[2][1])}]")

# ── Scenario 2: Identical Points ──────────────────────────────
ident_pts = [(5.0, 5.0)] * 8
ident_pts = [(fp16(x), fp16(y)) for x, y in ident_pts]

with open(os.path.join(data_dir, 'edge_identical_points.mem'), 'w') as f:
    for x, y in ident_pts:
        f.write(f"{fp16_hex(x)} {fp16_hex(y)}\n")

with open(os.path.join(data_dir, 'edge_identical_centroids.mem'), 'w') as f:
    for i in range(3):
        f.write(f"{fp16_hex(ident_pts[i][0])} {fp16_hex(ident_pts[i][1])}\n")

print("\nIdentical points scenario:")
print(f"  All 8 points = ({ident_pts[0][0]}, {ident_pts[0][1]}) [{fp16_hex(ident_pts[0][0])}, {fp16_hex(ident_pts[0][1])}]")
print(f"  All centroids start at same point; cluster 0 wins all tie-breaks")

# ── Scenario 3: Large Values Near 65504 ──────────────────────
large_pts = [
    (65504.0, 65504.0),    # 0 – seed cluster 0 (max FP16)
    (60000.0, 60000.0),    # 1 – seed cluster 1
    (65504.0, 60000.0),    # 2 – seed cluster 2
    (65504.0, 65000.0),    # 3
    (65000.0, 65504.0),    # 4
    (60000.0, 65504.0),    # 5
    (65000.0, 65000.0),    # 6
    (60000.0, 60000.0),    # 7 – same as seed 1
]
large_pts = [(fp16(x), fp16(y)) for x, y in large_pts]

with open(os.path.join(data_dir, 'edge_large_points.mem'), 'w') as f:
    for x, y in large_pts:
        f.write(f"{fp16_hex(x)} {fp16_hex(y)}\n")

with open(os.path.join(data_dir, 'edge_large_centroids.mem'), 'w') as f:
    for i in range(3):
        f.write(f"{fp16_hex(large_pts[i][0])} {fp16_hex(large_pts[i][1])}\n")

print("\nLarge values scenario:")
for i, (x, y) in enumerate(large_pts):
    print(f"  pt[{i}] = ({x}, {y})  [{fp16_hex(x)}, {fp16_hex(y)}]")

print("\nAll edge-case .mem files written.")
