# Project Report: K-Means Clustering Hardware Accelerator (FP16)

**Course:** 1BEC302  
**Language & Tools:** Verilog-2001, Icarus Verilog (`iverilog` / `vvp`), GTKWave, Python 3 (standard library)  
**Target:** Simulation-verified parallel hardware accelerator for 2D K-Means clustering in IEEE 754 Half-Precision (FP16)

---

## 1. Abstract & Motivation

K-Means is a foundational unsupervised clustering algorithm used in machine learning, image segmentation, and pattern recognition. Its inner loop computes distances from every data point to all `K` cluster centroids and selects the nearest cluster (`argmin`). Because the distance to each of the `K` centroids is independent, the workload maps naturally to parallel hardware.

This project implements a parameterized K-Means clustering accelerator in Verilog using **IEEE 754 half-precision floating-point (FP16)** arithmetic. Using FP16 instead of FP32 halves register, memory, and datapath widths while keeping sufficient dynamic range (`~6.1e-5` to `65504`) for clustering workloads — the same trade-off used in modern AI/ML accelerators.

---

## 2. System Specifications

| Parameter / Feature | Value / Choice | Notes |
|---|---|---|
| **Data Format** | IEEE 754 FP16 (1 sign, 5 exp, 10 mantissa) | Bias = 15, round-to-nearest-even |
| **Dimensions (`DIM`)** | `2` (`x`, `y`) | Parameterized across RTL |
| **Clusters (`K`)** | `3` | Parameterized via `generate` |
| **Dataset Size (`NUM_POINTS`)** | `32` points | Parameterized (`POINTS_FILE` via `$readmemh`) |
| **Iterations (`ITERATIONS`)** | `5` fixed passes | Parameterized |
| **Distance Metric** | Squared Euclidean: $d^2 = (x - c_x)^2 + (y - c_y)^2$ | Avoids expensive `sqrt`; preserves ordering |
| **Initial Centroids** | First `K` points of dataset | Loaded from `init_centroids.mem` |
| **Empty Cluster Rule** | Keeps previous centroid | Prevents divide-by-zero |
| **Golden Reference** | Pure Python 3 (`struct.pack('<e', ...)`) | Rounds after every arithmetic operation |

---

## 3. IEEE 754 FP16 Arithmetic Design

Each 16-bit number is formatted as `{sign[15], exp[14:10], mantissa[9:0]}`:
- **Zero:** `exp == 0` (subnormals are flushed to zero).
- **Normal values:** $(-1)^{\text{sign}} \times (1 + \text{mantissa}/1024) \times 2^{\text{exp}-15}$ for `exp` $\in [1, 30]$.
- **Max representable value:** `0x7BFF` ($65504.0$). Overflow saturates to $\pm 65504.0$.
- **NaN / Inf:** Excluded by specification to keep the datapath compact and predictable.

### Custom FP16 Arithmetic Modules

1. **`fp16_addsub.v`** (combinational, `mode=0` add, `mode=1` subtract)
   - Flips `b[15]` when `mode=1`.
   - Extracts implicit leading `1` into 13-bit mantissas (`{1, man, 2'b00}` with 2 guard bits).
   - Aligns the smaller-exponent mantissa by right-shifting by `exp_big - exp_small`.
   - Adds or subtracts magnitudes, normalizes the leading `1` to bit 12, applies **round-to-nearest-even**, and saturates if `result_exp >= 31` (using a 6-bit `result_exp` to prevent wrap-around).

2. **`fp16_mul.v`** (combinational)
   - Computes `result_sign = sign_a ^ sign_b` and `exp_sum = exp_a + exp_b - 15`.
   - Multiplies two 11-bit mantissas (`{1, man}`) to obtain a 22-bit product.
   - Normalizes (checks bit 21 for $[2, 4)$ vs $[1, 2)$ range) and rounds to nearest-even using 12-bit `man_rounded` (so `11'h7FF + 1` carry-out triggers renormalization and exponent increment cleanly).

3. **`fp16_cmp.v`** (combinational, outputs `lt`, `eq`, `gt`)
   - Treats `+0` (`0x0000`) and `-0` (`0x8000`) as equal.
   - Compares signs first; for equal signs compares exponent then mantissa (reversed when both operands are negative).

---

## 4. Hardware Architecture

### 4.1 Top-Level Block Diagram (`kmeans_top.v`)

```mermaid
graph TD
    subgraph kmeans_top
        FSM["Control FSM<br/>(LOAD -> ASSIGN -> UPDATE -> CHECK -> DONE)"]

        PM["point_mem<br/>32 x 2 x FP16<br/>(loaded via readmemh)"]
        IM["init_centroid_mem<br/>3 x 2 x FP16<br/>(loaded via readmemh)"]
        CM["centroid_mem<br/>3 x 2 x FP16"]
        LM["label_mem<br/>32 x 2-bit"]

        subgraph Datapath
            DP["dist_parallel<br/>(K=3 parallel dist_unit copies)"]
            AM["argmin_unit<br/>(K-1 fp16_cmp chain)"]
            AU["accum_update<br/>(Q39.24 sums + recip_lut)"]
        end
    end

    IM -->|"on LOAD/rst"| CM
    PM -->|"current_point[point_index]"| DP
    CM -->|"centroid[0..K-1]"| DP
    DP -->|"distance (d0, d1, d2)"| AM
    AM -->|"label"| LM
    AM -->|"label"| AU
    PM -->|"current_point"| AU
    CM -->|"old_centroids"| AU
    AU -->|"updated_centroids"| CM
    FSM -->|"point_index, accum_en, accum_clear"| Datapath
```

### 4.2 Distance Unit (`dist_unit.v`) & Parallel Bank (`dist_parallel`)

`dist_unit` is parameterized by `DIM` using a `generate` loop over `d = 0 .. DIM-1`:
- Subtracts `point[d] - centroid[d]` (`fp16_addsub`, `mode=1`)
- Squares the difference (`fp16_mul`)
- Sums squared differences across all dimensions (`fp16_addsub`, `mode=0`)

`dist_parallel` instantiates `K` independent `dist_unit` modules via `generate`, computing `d0`, `d1`, and `d2` simultaneously in the same clock cycle window.

```mermaid
graph LR
    PX["p.x"] --> SUB1["fp16_addsub (sub)"]
    CX["c.x"] --> SUB1
    SUB1 -->|"dx"| MUL1["fp16_mul (sq)"]
    MUL1 -->|"dx^2"| ADD["fp16_addsub (add)"]

    PY["p.y"] --> SUB2["fp16_addsub (sub)"]
    CY["c.y"] --> SUB2
    SUB2 -->|"dy"| MUL2["fp16_mul (sq)"]
    MUL2 -->|"dy^2"| ADD
    ADD -->|"d^2"| OUT["distance"]
```

### 4.3 Nearest-Centroid Selector (`argmin_unit.v`)

`argmin_unit` uses a `generate` chain of `K - 1` `fp16_cmp` units (`LABEL_W = $clog2(K)`):
- Initializes `best_dist[0] = d0`, `best_idx[0] = 0`.
- For `k = 1 .. K-1`, updates `best_dist[k]` and `best_idx[k]` only when `d[k] < best_dist[k-1]`.
- On an exact distance tie (`eq == 1`), the lower cluster index is preserved, matching the Python golden model.

### 4.4 Accumulator & Centroid Update (`accum_update.v`)

Accumulating 32 FP16 coordinates sequentially in FP16 can suffer precision drift. To avoid this and avoid building a complex iterative FP16 divider:
1. **FP16 $\rightarrow$ Q39.24 Fixed-Point:** Each coordinate is converted to a 64-bit signed fixed-point integer scaled by $2^{24}$ (`mag = {1, man} << (exp - 1)`), preserving exact precision for normal FP16 numbers from $2^{-14}$ up to $32 \times 65504$ without overflow.
2. **Accumulation during `ASSIGN`:** When `accum_en == 1`, `point_in` is added to `sum_mem[label_in * DIM + d]` and `count_mem[label_in]` increments.
3. **Division via Reciprocal Multiply:** During `UPDATE`, for each cluster `k`:
   - If `count_mem[k] == 0`, `new_centroids` outputs `old_centroids` (empty cluster unchanged).
   - Otherwise, `sum_mem` is multiplied by a precomputed Q1.24 reciprocal ROM entry `recip_lut[count] = ((1 << 24) + (count >> 1)) / count` and arithmetically shifted right by 24 (`(sum * recip) >>> 24`), then converted back to FP16 with round-to-nearest-even (`q24_to_fp16`).

### 4.5 Control FSM (`kmeans_top.v`)

```mermaid
stateDiagram-v2
    [*] --> LOAD
    LOAD --> ASSIGN : start == 1
    ASSIGN --> ASSIGN : point_index < NUM_POINTS - 1
    ASSIGN --> UPDATE : point_index == NUM_POINTS - 1
    UPDATE --> CHECK : latch updated_centroids
    CHECK --> ASSIGN : iter_count < ITERATIONS - 1
    CHECK --> DONE : iter_count == ITERATIONS - 1
    DONE --> DONE : done == 1
```

| State | Encoding (`state[2:0]`) | Action |
|---|---|---|
| `LOAD` | `3'd0` | Copies `init_centroid_mem` to `centroid_mem`, clears counters, asserts `accum_clear`, waits for `start=1`. |
| `ASSIGN` | `3'd1` | Steps `point_index` from `0` to `NUM_POINTS-1`; latches `label_mem[point_index] <= label`; asserts `accum_en=1`. |
| `UPDATE` | `3'd2` | Latches `updated_centroids` from `accum_update` into `centroid_mem`. |
| `CHECK` | `3'd3` | Asserts `accum_clear=1`; increments `iter_count` or asserts `done=1` and enters `DONE`. |
| `DONE` | `3'd4` | Holds `done=1` with final `labels_out` and `centroids_out` stable. |

**Latency per iteration:** `32` (`ASSIGN`) + `1` (`UPDATE`) + `1` (`CHECK`) = `34` clock cycles.  
**Total simulation latency (5 iterations):** $5 \times 34 = \mathbf{170\text{ clock cycles}}$.

---

## 5. Golden Model & Dataset

Because `numpy` was unavailable in the target Python environment, `python/golden_model.py` implements IEEE 754 FP16 arithmetic using Python's built-in `struct.pack('<e', x)` / `struct.unpack('<e', ...)` after every individual operation (`+`, `-`, `*`, `/`).

`python/gen_vectors.py` creates a deterministic 32-point, 3-cluster 2D dataset (`seed=42`) where points 0, 1, and 2 seed the three clusters:
- **Cluster 0:** around $(2, 2)$ — 11 points
- **Cluster 1:** around $(20, 20)$ — 11 points
- **Cluster 2:** around $(2, 20)$ — 10 points

All inputs and expected outputs are stored as hex `.mem` files in `data/`.

---

## 6. Verification & Results

All verification is automated via `python run_tests.py`, compiling with `iverilog` and running self-checking testbenches under `vvp`.

### 6.1 Summary Table

| Testbench | Scope | Pass Criteria | Result |
|---|---|---|---|
| `tb_fp16_units.v` | 64 vectors (16 add, 16 sub, 16 mul, 16 cmp) | $\le 1$ ULP (add/sub/mul), exact (cmp) | **PASS** (64/64, all `ulp_diff=0`) |
| `tb_dist_argmin.v` | 10 hand-picked 2D points vs 3 centroids | Distances $\le 1$ ULP, exact label | **PASS** (10/10, 0 errors) |
| `tb_kmeans_top.v` | Full 32-point, 5-iteration run (170 cycles) | 32/32 exact labels, centroids $\le 1\%$ | **PASS** (0 errors, max diff 0.0591%) |
| `tb_edge_cases.v` | Empty cluster, identical points, near-65504 | No hang, valid FP16, empty kept | **PASS** (3/3 scenarios, 50 cycles each) |

### 6.2 Full-System Centroid Comparison (`tb_kmeans_top`)

| Cluster | Hardware Centroid (Dec) | Hardware (Hex) | Golden Centroid (Dec) | Golden (Hex) | Relative Diff |
|---|---|---|---|---|---|
| **0** | `(2.035156, 1.651367)` | `[4012, 3e9b]` | `(2.035156, 1.652344)` | `[4012, 3e9c]` | `(0.0000%, 0.0591%)` |
| **1** | `(20.296875, 19.859375)` | `[4d13, 4cf7]` | `(20.296875, 19.859375)` | `[4d13, 4cf7]` | `(0.0000%, 0.0000%)` |
| **2** | `(1.796875, 20.015625)` | `[3f30, 4d01]` | `(1.796875, 20.015625)` | `[3f30, 4d01]` | `(0.0000%, 0.0000%)` |

### 6.3 Edge-Case Verification (`tb_edge_cases`)

1. **Empty Cluster (8 pts, K=3):** Cluster 2 initialized at `(50.0, 50.0)` [`5240, 5240`] receives 0 points in updates and preserves `(50.0, 50.0)` across all 5 iterations.
2. **Identical Points (8 pts all at `(5.0, 5.0)`):** All distances evaluate to `0`; lowest-index tie-break assigns all 8 points to cluster 0; clusters 1 & 2 preserve `(5.0, 5.0)`.
3. **Large Values Near 65504:** Points in `[60000, 65504]` complete in 50 cycles without hang or `X`/`Inf`/`NaN`; final centroids are `(64192, 65312)`, `(60000, 60000)`, `(65504, 60000)`.

### 6.4 GTKWave Waveform Guide (for Demo Screenshots)

Open `tb_kmeans_top.vcd` in GTKWave and add these top-level signals from `tb_kmeans_top`:
- `clk`, `rst`, `start`, `done`
- `state[2:0]` (`0=LOAD`, `1=ASSIGN`, `2=UPDATE`, `3=CHECK`, `4=DONE`)
- `point_index[4:0]` (`0..31`)
- `d0[15:0]`, `d1[15:0]`, `d2[15:0]` (shows all 3 distances changing simultaneously on every `point_index`)
- `label[1:0]` (winning cluster index)
- `centroids_out[95:0]` (visible transition at every `UPDATE` cycle, e.g., Cycle 35)

---

## 7. Limitations & Future Work

### Current Limitations
1. **2D verified only:** `DIM` is parameterized in RTL, but testbenches and `.mem` loaders focus on `DIM=2`.
2. **Fixed iteration count:** Always executes `ITERATIONS=5` passes without early convergence stopping.
3. **No subnormals, NaN, or Inf:** Subnormals flush to zero and overflows saturate to $\pm 65504$ (`0x7BFF`).
4. **Reciprocal LUT size dependency:** `accum_update` uses `recip_lut[1:NUM_POINTS]` initialized at elaboration instead of a general FP16 divider.
5. **1-ULP difference on Cluster 0 Y (`3e9b` vs `3e9c`):** Due to exact Q39.24 accumulation in hardware vs sequential FP16 rounding in the Python reference.
6. **Pure-Python `struct` golden model:** Emulates `numpy.float16` because `numpy` was blocked in the host environment.
7. **Distance saturation near `65504`:** Differences larger than $\sim 255$ square to $>65504$ and saturate to `0x7BFF`, which can cause tie-breaks to favor lower cluster indices.
8. **Simulation only:** Not yet synthesized/implemented on an FPGA.

### Future Work
- Add convergence detection (stop early when `new_centroids == old_centroids` or no labels change).
- Replace `recip_lut` with a pipelined restoring/Newton-Raphson divider to support arbitrary dataset sizes without LUT scaling.
- Pipeline `dist_parallel` and `fp16_mul`/`fp16_addsub` for higher clock frequency on FPGA synthesis (e.g. Xilinx Artix-7 via Vivado).
