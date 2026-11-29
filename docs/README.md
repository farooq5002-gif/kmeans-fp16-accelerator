# K-Means FP16 Hardware Accelerator

A Verilog simulation-only K-Means clustering accelerator using IEEE 754 half-precision (FP16) arithmetic. Built for course 1BEC302, verified with Icarus Verilog and GTKWave.

## Block Diagram

```mermaid
graph TD
    subgraph kmeans_top
        FSM["Control FSM<br/>(LOAD → ASSIGN → UPDATE → CHECK → DONE)"]

        PM["Point Memory<br/>32 × 2 × FP16<br/>(loaded via readmemh)"]
        CM["Centroid Memory<br/>3 × 2 × FP16"]
        LM["Label Memory<br/>32 × 2-bit"]

        subgraph Datapath
            DP["dist_parallel<br/>(K=3 copies of dist_unit)"]
            AM["argmin_unit<br/>(3-way comparator chain)"]
            AU["accum_update<br/>(Q39.24 sums + reciprocal LUT)"]
        end
    end

    PM -->|"point[i]"| DP
    CM -->|"centroids[0..2]"| DP
    DP -->|"d0, d1, d2"| AM
    AM -->|"label"| LM
    AM -->|"label"| AU
    PM -->|"point[i]"| AU
    CM -->|"old centroids"| AU
    AU -->|"new centroids"| CM
    FSM -->|"point_index,<br/>accum_en, clear"| Datapath
```

Each `dist_unit` computes one squared Euclidean distance:

```mermaid
graph LR
    PX["p.x"] --> SUB1["fp16_addsub<br/>(subtract)"]
    CX["c.x"] --> SUB1
    SUB1 -->|"dx"| MUL1["fp16_mul<br/>(square)"]
    MUL1 -->|"dx²"| ADD["fp16_addsub<br/>(add)"]

    PY["p.y"] --> SUB2["fp16_addsub<br/>(subtract)"]
    CY["c.y"] --> SUB2
    SUB2 -->|"dy"| MUL2["fp16_mul<br/>(square)"]
    MUL2 -->|"dy²"| ADD
    ADD -->|"d²"| OUT["distance"]
```

## FSM Diagram

```mermaid
stateDiagram-v2
    [*] --> LOAD
    LOAD --> ASSIGN : start=1
    ASSIGN --> UPDATE : point_index == 31
    ASSIGN --> ASSIGN : point_index < 31
    UPDATE --> CHECK : latch new centroids
    CHECK --> ASSIGN : iter_count < 4
    CHECK --> DONE : iter_count == 4
    DONE --> [*]
```

### FSM State Encoding

| State | Encoding (`state[2:0]`) | What Happens |
|---|:---:|---|
| **LOAD** | `3'd0` | Load initial centroids from `init_centroid_mem` into `centroid_mem`. Wait for `start`. |
| **ASSIGN** | `3'd1` | For each point (index 0–31): compute K=3 distances in parallel, find nearest centroid via `argmin`, store label, accumulate point into cluster sum. |
| **UPDATE** | `3'd2` | Latch new centroids from `accum_update` (sum × reciprocal of count). Empty clusters keep old centroid. |
| **CHECK** | `3'd3` | Increment iteration counter. If < 5, clear accumulators and go back to ASSIGN. Otherwise go to DONE. |
| **DONE** | `3'd4` | Assert `done` flag. Final labels and centroids are available. |

## Results

### FP16 Unit Tests (`tb_fp16_units`)

| Test | Vectors | Tolerance | Errors |
|---|:---:|:---:|:---:|
| ADD | 16 | ≤ 1 ULP | 0 |
| SUB | 16 | ≤ 1 ULP | 0 |
| MUL | 16 | ≤ 1 ULP | 0 |
| CMP | 16 | exact | 0 |
| **Total** | **64** | | **0** |

Covers: zero, negative zero, negative numbers, cancellation to zero, large values near 65504, and mixed-sign operands.

### Distance & Argmin Tests (`tb_dist_argmin`)

10 hand-picked 2D points against 3 centroids. All 10 labels and 30 distances correct (0 ULP).

### Full System Test (`tb_kmeans_top`)

32 points, K=3, 5 iterations, **170 clock cycles**.

**Labels:** All 32 labels match the golden model exactly (0 errors).

**Final Centroids (HW vs Golden Model):**

| Cluster | Hardware (hex) | Golden Model (hex) | HW (decimal) | Golden (decimal) | % Diff |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 0 | `4012, 3e9b` | `4012, 3e9c` | (2.0352, 1.6514) | (2.0352, 1.6523) | (0.00%, 0.06%) |
| 1 | `4d13, 4cf7` | `4d13, 4cf7` | (20.2969, 19.8594) | (20.2969, 19.8594) | (0.00%, 0.00%) |
| 2 | `3f30, 4d01` | `3f30, 4d01` | (1.7969, 20.0156) | (1.7969, 20.0156) | (0.00%, 0.00%) |

All within 1% tolerance. Maximum error is 0.06% (1 ULP) on cluster 0's y-coordinate.

### Edge-Case Tests (`tb_edge_cases`)

| Scenario | Points | Result | Key Check |
|---|:---:|:---:|---|
| Empty cluster | 8 | PASS | Cluster 2 (0 points) kept centroid `(50.0, 50.0)` unchanged |
| Identical points | 8 | PASS | All points → cluster 0 (tie-break), centroids all valid `(5.0, 5.0)` |
| Large values ≈ 65504 | 8 | PASS | No hang, all centroids valid FP16 (e.g. `64192, 65312`) |

## Module Summary

| Module | File | Description |
|---|---|---|
| `fp16_addsub` | `rtl/fp16_addsub.v` | FP16 adder/subtractor (mode=0 add, mode=1 subtract), round-to-nearest-even |
| `fp16_mul` | `rtl/fp16_mul.v` | FP16 multiplier, round-to-nearest-even |
| `fp16_cmp` | `rtl/fp16_cmp.v` | FP16 comparator (lt, eq, gt flags), handles ±0 |
| `dist_unit` | `rtl/dist_unit.v` | Squared Euclidean distance for one point–centroid pair (DIM-parameterized) |
| `dist_parallel` | `rtl/dist_unit.v` | K parallel `dist_unit` instances via `generate` |
| `argmin_unit` | `rtl/argmin_unit.v` | K-way minimum selector via `generate` comparator chain |
| `accum_update` | `rtl/accum_update.v` | Per-cluster Q39.24 coordinate sums, counts, and reciprocal-multiply mean |
| `kmeans_top` | `rtl/kmeans_top.v` | Top module: memories, FSM, datapath wiring |

## How to Run

```
# Generate dataset and test vectors
python python/gen_vectors.py

# Run all testbenches
python run_tests.py

# Run one testbench
python run_tests.py tb_fp16_units
python run_tests.py tb_dist_argmin
python run_tests.py tb_kmeans_top
python run_tests.py tb_edge_cases
```

Requires: Python 3 (standard library only), Icarus Verilog (`iverilog`, `vvp`), GTKWave (for `.vcd` viewing).

## Limitations

1. **2D only.** The `DIM` parameter exists but only tested and verified with DIM=2.

2. **Fixed 5 iterations.** No convergence detection; the FSM always runs `ITERATIONS` passes. The dataset converges in 1 iteration, so iterations 2–5 repeat the same assignments.

3. **No subnormals, NaN, or Inf.** FP16 units flush subnormal results to zero and saturate overflow to ±65504 (`0x7BFF`). No NaN or infinity encoding is generated or handled.

4. **Reciprocal LUT instead of a true FP16 divider.** The centroid update divides sum-by-count using `sum × recip_lut[count]` where `recip_lut[c] = round(2²⁴ / c)`. This avoids building a full FP16 divider but limits `NUM_POINTS` to the LUT size (32 entries). A true divider would generalize to larger datasets.

5. **Q39.24 fixed-point accumulator.** Coordinate sums are accumulated in 64-bit signed fixed-point (Q39.24) instead of FP16 to avoid catastrophic precision loss when summing many small values. The final conversion back to FP16 introduces at most 1 ULP of rounding error.

6. **1 ULP centroid difference.** Cluster 0's y-coordinate is `0x3e9b` (1.6514) in hardware vs `0x3e9c` (1.6523) in the golden model — a 1-ULP difference (0.06%) caused by the Q39.24-to-FP16 rounding path differing from the golden model's pure FP16 accumulation path.

7. **Golden model uses `struct.pack('<e')` FP16 emulation** because `numpy` was unavailable on the build machine. The `struct` module performs IEEE 754 round-to-nearest-even identically to `numpy.float16` for normal numbers.

8. **Distance saturation near 65504.** When point coordinates are near the FP16 maximum, squared differences can exceed 65504 and saturate. If multiple centroids produce the same saturated distance, `argmin` picks the lowest-index cluster (tie-break), which may not be the geometrically nearest. This edge case is documented and tested; it does not cause hangs or invalid outputs.

9. **Simulation only.** No FPGA synthesis, no DDR/external memory, no real-time streaming. All memories are on-chip register arrays loaded with `$readmemh`.
