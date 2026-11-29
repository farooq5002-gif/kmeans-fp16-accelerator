# TRACE.md — Tracing Point 5 Through the Design

This document traces **point 5** through one complete iteration of the K-Means accelerator, cycle by cycle, in simple words you can explain in a viva.

## The Point

Point 5 has coordinates **(2.7852, 1.1738)** in decimal.

In FP16 hex: `x = 0x4192`, `y = 0x3CB2`.

This point sits in the bottom-right area of the dataset, clearly belonging to cluster 0 (the group near (2, 2)).

## The Three Initial Centroids

The initial centroids are the first 3 points of the dataset:

| Cluster | Decimal | FP16 Hex |
|:---:|---|---|
| 0 | (2.2793, 1.0498) | `408F, 3C33` |
| 1 | (19.5156, 18.9688) | `4CE1, 4CBE` |
| 2 | (1.1592, 19.4688) | `3CA3, 4CDE` |

## Cycle 0–1: Reset

The FSM is in state **LOAD** (`state = 3'd0`). On reset, `centroid_mem` is loaded from `init_centroids.mem` and all labels are cleared to 0.

## Cycle 2: Start

The testbench asserts `start = 1`. On the next rising clock edge the FSM transitions to **ASSIGN** (`state = 3'd1`) and sets `point_index = 0`.

## Cycles 3–7: Points 0–4 Are Assigned

The FSM walks through points 0, 1, 2, 3, 4 (one per clock cycle). Each clock cycle, the combinational datapath computes all three distances and the argmin in zero-latency combinational logic, and the label is stored on the clock edge.

## Cycle 8: Point 5 Enters the Datapath

Now `point_index = 5`. The FSM reads point 5 from `point_mem`.

### Step 1: Three Distances Are Computed in Parallel

All three `dist_unit` instances compute simultaneously (combinational, same cycle):

**Distance to centroid 0** — `d0`:

| Step | Operation | Result (decimal) | Result (hex) |
|---|---|---|---|
| Subtract x | 2.7852 − 2.2793 | 0.5059 | `380C` |
| Subtract y | 1.1738 − 1.0498 | 0.1240 | `2FF0` |
| Square dx | 0.5059² | 0.2559 | `3418` |
| Square dy | 0.1240² | 0.0154 | `23E0` |
| **Add** | 0.2559 + 0.0154 | **0.2712** | **`3457`** |

**Distance to centroid 1** — `d1`:

| Step | Operation | Result (decimal) | Result (hex) |
|---|---|---|---|
| Subtract x | 2.7852 − 19.5156 | −16.7344 | `CC2F` |
| Subtract y | 1.1738 − 18.9688 | −17.7969 | `CC73` |
| Square dx | (−16.7344)² | 280.0 | `5C60` |
| Square dy | (−17.7969)² | 316.75 | `5CF3` |
| **Add** | 280.0 + 316.75 | **597.0** | **`60AA`** |

**Distance to centroid 2** — `d2`:

| Step | Operation | Result (decimal) | Result (hex) |
|---|---|---|---|
| Subtract x | 2.7852 − 1.1592 | 1.6260 | `3E81` |
| Subtract y | 1.1738 − 19.4688 | −18.2969 | `CC93` |
| Square dx | 1.6260² | 2.6445 | `414A` |
| Square dy | (−18.2969)² | 334.75 | `5D3B` |
| **Add** | 2.6445 + 334.75 | **337.5** | **`5D46`** |

### Step 2: Argmin Picks the Nearest Centroid

The `argmin_unit` compares: `d0=0x3457`, `d1=0x60AA`, `d2=0x5D46`.

- Compare d1 < d0? `0x60AA < 0x3457`? No (597 > 0.27).
- Compare d2 < d0? `0x5D46 < 0x3457`? No (337 > 0.27).

**Winner: cluster 0** with distance 0.2712 (`0x3457`). This is stored: `label_mem[5] <= 2'd0`.

### Step 3: Accumulate Into Cluster 0

Simultaneously, `accum_update` converts point 5's coordinates to Q39.24 fixed-point and adds them to cluster 0's running sums:

| Coordinate | FP16 value | Q39.24 value | Operation |
|---|---|---|---|
| x = 2.7852 | `0x4192` | 46,727,168 | `sum_x[0] += 46,727,168` |
| y = 1.1738 | `0x3CB2` | 19,693,568 | `sum_y[0] += 19,693,568` |

The count for cluster 0 is incremented: `count[0] += 1`.

## Cycles 9–34: Points 6–31 Are Assigned

The remaining points (indices 6–12 in cluster 0, 13–22 in cluster 1, and 23–31 in cluster 2) are processed one per clock cycle. After point 31 (the last of the 32 points), `point_index == 31` and the FSM transitions to **UPDATE**.

## The UPDATE State (Cycle 35)

The FSM enters state **UPDATE** (`state = 3'd2`). The accumulators now hold the final sums for iteration 0.

**Cluster 0** has 11 points. Its totals are:

| | Q39.24 sum | Meaning |
|---|---|---|
| sum_x | 375,652,352 | Total of all 11 x-coordinates |
| sum_y | 304,791,552 | Total of all 11 y-coordinates |
| count | 11 | |

### Division by Reciprocal Multiply

Instead of dividing, the hardware multiplies by `recip_lut[11]`:

```
recip_lut[11] = round(2²⁴ / 11) = 1,525,201  (0x1745D1)
```

Multiply and shift right by 24:

```
avg_x = (375,652,352 × 1,525,201) >> 24 = 34,150,203
avg_y = (304,791,552 × 1,525,201) >> 24 = 27,708,314
```

### Convert Q39.24 Back to FP16

```
avg_x / 2²⁴ = 2.0355  →  FP16 = 2.0352  (0x4012)
avg_y / 2²⁴ = 1.6515  →  FP16 = 1.6514  (0x3E9B)
```

The new centroid for cluster 0 is **(2.0352, 1.6514)**. This is latched into `centroid_mem` on the clock edge.

> **Note:** The golden model (pure FP16 accumulation) gives `0x3E9C` (1.6523) for the y-coordinate — a 1-ULP difference caused by the wider Q39.24 accumulator rounding slightly differently than 11 sequential FP16 additions. Both are correct within FP16 precision.

## The CHECK State (Cycle 36)

The FSM enters **CHECK** (`state = 3'd3`). It increments `iter_count` from 0 to 1. Since `1 < 5`, the accumulators are cleared and the FSM loops back to **ASSIGN** for iteration 1 with the updated centroids.

## Iterations 1–4

With the updated centroids, point 5 is re-evaluated each iteration. The clusters in this dataset are well-separated, so point 5 stays in cluster 0 every time. The labels and centroids converge after iteration 0 and don't change in iterations 1–4.

## The DONE State (Cycle 170)

After iteration 4 (the fifth pass), `iter_count` reaches 4 (which equals `ITERATIONS - 1 = 4`). The FSM transitions to **DONE** (`state = 3'd4`) and asserts `done = 1`.

Point 5's final label is **0** (cluster 0), and its centroid is **(2.0352, 1.6514)**.

## Summary for Point 5

```
Point 5: (2.7852, 1.1738)

   d0 = 0.2712   (nearest — cluster 0)
   d1 = 597.0     (far — cluster 1)
   d2 = 337.5     (far — cluster 2)

   → label = 0
   → contributes to cluster 0's sum and count
   → cluster 0 new centroid = (2.0352, 1.6514)
```
