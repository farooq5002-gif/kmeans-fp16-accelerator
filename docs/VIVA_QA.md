# Viva Preparation Guide: Questions & Answers (1BEC302)

Concise, direct answers tailored to your exact implementation in `c:\kmeans_fp16`.

---

## Section 1: Project Overview & Algorithm

**Q1. What does your project do in one sentence?**  
It is a simulation-verified Verilog hardware accelerator that clusters 32 2D points into `K=3` groups over 5 iterations of K-Means using IEEE 754 FP16 arithmetic, computing all `K` centroid distances in parallel.

**Q2. Why did you choose squared Euclidean distance instead of standard Euclidean distance?**  
Because $\sqrt{\cdot}$ is strictly increasing for non-negative numbers, $\arg\min_k \sqrt{d_k^2} = \arg\min_k d_k^2$. Skipping `sqrt` saves significant combinational logic/latency while producing identical cluster assignments.

**Q3. Why use FP16 instead of FP32 or fixed-point everywhere?**  
FP16 halves memory bandwidth, register storage, and multiplier area compared to FP32 (16-bit vs 32-bit, $11\times11$ vs $24\times24$ mantissa multiplier) while still providing a wide dynamic range ($\sim 6.1\times 10^{-5}$ to $65504$), which is why AI accelerators favor FP16.

**Q4. How are initial centroids chosen?**  
The first `K=3` points of `data/points.mem` are stored in `data/init_centroids.mem` and loaded into `init_centroid_mem` via `$readmemh`. During `LOAD` (and `rst`), they are copied into `centroid_mem`.

**Q5. How many clock cycles does one complete run take?**  
**170 cycles** for 32 points and 5 iterations: each iteration spends 32 cycles in `ASSIGN` (1 point/cycle), 1 cycle in `UPDATE`, and 1 cycle in `CHECK` ($34 \times 5 = 170$ cycles).

---

## Section 2: IEEE 754 FP16 & Arithmetic Units

**Q6. Explain the bit layout of FP16.**  
16 bits total:
- Bit `[15]`: Sign (`0` = positive, `1` = negative)
- Bits `[14:10]`: 5-bit Exponent with bias **15** (`exp=1..30` are normal numbers; `exp=0` is treated as zero)
- Bits `[9:0]`: 10-bit fractional Mantissa (with an implicit leading `1.` for normal numbers)
$$\text{Value} = (-1)^{\text{sign}} \times \left(1 + \frac{\text{man}}{1024}\right) \times 2^{\text{exp}-15}$$

**Q7. Walk through `fp16_addsub.v` step by step.**  
1. If `mode=1` (subtract), invert `b[15]`.
2. Unpack sign, exponent, and append implicit `1` plus 2 guard bits (`13`-bit mantissa).
3. Compare exponents; right-shift the smaller operand's mantissa by `exp_a - exp_b`.
4. Add or subtract mantissas depending on effective signs.
5. Normalize leading `1` back to bit 12 (right-shift on carry out at bit 13, or left-shift loop on cancellation).
6. Apply round-to-nearest-even using the 2 guard bits, and saturate exponent overflow (`>= 31`) to `0x7BFF` ($65504$) or flush underflow to `0`.

**Q8. Why does `fp16_addsub.v` use a 6-bit `result_exp` register (`reg [5:0]`) when FP16 exponents are 5 bits?**  
If `exp_big` is `30` (`5'd30`) and both carry-out normalization and rounding overflow increment the exponent, a 5-bit register could wrap `31 + 1 -> 0` (falsely turning overflow into zero). A 6-bit `result_exp` cleanly catches `>= 31` and saturates to `65504`.

**Q9. Walk through `fp16_mul.v`.**  
1. `result_sign = sign_a ^ sign_b`.
2. If either exponent is `0`, return signed zero.
3. Add exponents and subtract the bias once: `exp_sum = exp_a + exp_b - 15` (7-bit signed).
4. Multiply the 11-bit mantissas (`full_man_a * full_man_b`) to get a 22-bit product.
5. If `man_product[21] == 1`, product is in $[2, 4)$ so increment `exp_sum`; else shift left by 1 so the leading `1` aligns to bit 21.
6. Round to nearest-even with a 12-bit `man_rounded` (if rounding carries into bit 11, shift right and increment `exp_sum`), then saturate/underflow check.

**Q10. Why can't you just compare two FP16 numbers as signed 16-bit integers?**  
Because IEEE 754 uses **sign-magnitude**, not two's complement! For two negative numbers, a larger bit pattern means a *more negative* (smaller) value. Also `+0` (`0x0000`) and `-0` (`0x8000`) have different bits but must compare equal (`eq=1`). `fp16_cmp.v` handles ±0, sign mismatch, and reverses magnitude comparison when both inputs are negative.

**Q11. What rounding mode did you implement, and what does it mean?**  
**Round-to-nearest, ties to even** (IEEE 754 default). If the fraction below the LSB is `> 0.5`, round up; `< 0.5`, truncate; `== 0.5` (tie), round only if the LSB is `1` (odd) so the rounded result's LSB becomes `0` (even). This prevents statistical bias over many operations.

---

## Section 3: Parallelism, Datapath & FSM

**Q12. How do you prove the `K` distances are computed in parallel?**  
In `rtl/dist_unit.v`, `dist_parallel` uses a Verilog `generate for (k = 0; k < K; k = k + 1)` loop to instantiate `K` separate copies of `dist_unit` (`u_dist`). All `K` units are combinational and receive the same `current_point` simultaneously, producing `d0`, `d1`, and `d2` in the exact same clock cycle in GTKWave (`tb_kmeans_top.vcd`).

**Q13. How does `argmin_unit.v` handle ties?**  
It scans `k = 1 .. K-1` using `fp16_cmp` and updates `best_idx` only when `d[k] < best_dist[k-1]` (`lt == 1`). If two distances are equal (`eq == 1`), `lt == 0`, so it keeps the **lowest cluster index** — identical to Python's `if d < best_d:`.

**Q14. List the FSM states and their binary encodings.**  
- `LOAD = 3'd0`: Load initial centroids, clear counters, wait for `start`.
- `ASSIGN = 3'd1`: Sweep `point_index` `0..NUM_POINTS-1`, store labels, accumulate points.
- `UPDATE = 3'd2`: Latch new centroids from `accum_update`.
- `CHECK = 3'd3`: Increment `iter_count`; clear accumulators and loop to `ASSIGN`, or move to `DONE`.
- `DONE = 3'd4`: Hold `done = 1`.

**Q15. Is the datapath combinational or pipelined? What is the critical path?**  
The distance + argmin datapath (`dist_parallel` $\rightarrow$ `argmin_unit`) is **purely combinational** inside the 1-cycle `ASSIGN` step. Its critical path goes through: `point_mem` read $\rightarrow$ `fp16_addsub` (sub) $\rightarrow$ `fp16_mul` (square) $\rightarrow$ `fp16_addsub` (sum) $\rightarrow$ `K-1` chained `fp16_cmp` stages $\rightarrow$ `label_mem` + `accum_update` setup.

---

## Section 4: Accumulator, Fixed-Point & Division

**Q16. Why does `accum_update.v` convert FP16 to Q39.24 fixed-point instead of accumulating directly in FP16?**  
Sequential FP16 addition loses precision when a running sum grows much larger than the next incoming point (mantissa alignment shifts away lower bits). Q39.24 (64-bit signed fixed-point scaled by $2^{24}$) represents every normal FP16 value from $2^{-14}$ up to $65504$ with **zero summation rounding loss**, and its 39 integer bits safely hold the sum of 32 points even at `65504` ($32 \times 65504 \approx 2.1 \times 10^6 < 2^{38}$).

**Q17. How do you convert FP16 to Q39.24 in hardware?**  
Since $\text{value} = (1 + \text{man}/2^{10}) \times 2^{\text{exp}-15} = \{1, \text{man}\} \times 2^{\text{exp}-25}$, multiplying by $2^{24}$ simply equals `{1'b1, man} << (exp - 1)` (then negating if `sign == 1`). It's just a barrel shift!

**Q18. How did you avoid writing an FP16 divider in `UPDATE`?**  
By multiplying each cluster's Q39.24 sum by a precomputed reciprocal in `recip_lut[count]` (where `recip_lut[c] = round(2^24 / c)` in Q1.24 fixed-point) and arithmetic-right-shifting by 24 (`(sum * recip) >>> 24`), followed by `q24_to_fp16` round-to-nearest-even conversion.

**Q19. Why is there a 1-ULP difference (`0x3e9b` vs `0x3e9c`, 0.0591%) on Cluster 0's Y centroid?**  
In `golden_model.py`, Cluster 0's 11 y-coordinates are summed sequentially in FP16 (rounding after every addition) and divided in FP16, giving `1.652344` (`0x3e9c`). In hardware, `accum_update.v` sums all 11 values losslessly in Q39.24 (`1.651544` mean) and rounds once to FP16 `1.651367` (`0x3e9b`). In fact, the hardware mean is slightly closer to the true mathematical mean (`1.65154`)!

**Q20. What happens if a cluster gets 0 points?**  
In `accum_update.v`, `if (count_mem[k_u] == 0)` selects `old_centroids` instead of multiplying by `recip_lut[0]`. This prevents division by zero and preserves the cluster's existing centroid, verified by Scenario 1 in `tb_edge_cases.v`.

---

## Section 5: Verification, Edge Cases & "What-If" Questions

**Q21. Why did you write the golden model with `struct.pack('<e', x)` instead of `numpy.float16`?**  
`numpy` was blocked/unavailable on the build machine. Python's standard-library `struct.pack('<e', float(x))` / `struct.unpack('<e', ...)` converts to and from IEEE 754 binary16 using the same round-to-nearest-even rule as `numpy.float16`. Rounding after every single `+`, `-`, `*`, `/` matches hardware behavior.

**Q22. What happens in your design when coordinates are near `65504`?**  
Squared differences larger than `65504` saturate to `0x7BFF` (`65504`) in `fp16_mul`/`fp16_addsub`. No `Inf` or `NaN` is generated and the FSM never hangs. However, if two centroids both saturate to `0x7BFF`, `argmin_unit` sees a tie and picks the lower cluster index.

**Q23. Are `NUM_POINTS`, `K`, `DIM`, and `ITERATIONS` really parameterized, or did you hardcode `32` and `3` anywhere?**  
They are parameterized across every RTL module (`kmeans_top`, `dist_unit`, `dist_parallel`, `argmin_unit`, `accum_update`), with bit widths derived via `$clog2(...)`. We already proved this in `tb_edge_cases.v` by instantiating `kmeans_top` with `NUM_POINTS=8` (instead of `32`) without editing a single line of RTL.

**Q24. What happens if you increase `K` to 4 or `NUM_POINTS` to 64?**  
- Changing `K=4` automatically generates 4 `dist_unit` blocks, 3 `fp16_cmp` blocks in `argmin_unit` (`LABEL_W=2`), and 4 accumulator channels (just provide a 4-centroid `.mem` file; note `d0/d1/d2` debug taps only display the first 3 distances while `distance` holds all `K`).
- Changing `NUM_POINTS=64` automatically scales `IDX_W`, `CNT_W`, `label_mem`, `point_mem`, and `recip_lut[1:64]` at elaboration.

**Q25. If you had to synthesize this onto an FPGA tomorrow, what changes would you make first?**  
1. Add pipeline registers between `dist_parallel` and `argmin_unit` (and inside `fp16_mul`/`fp16_addsub`) to raise maximum clock frequency ($F_{\max}$).
2. Add a small sequential state or BRAM-backed ROM for `recip_lut` and `point_mem`/`sum_mem` so Vivado infers Block RAM instead of large register muxes.
3. Add a convergence check in `CHECK` (`if (centroid_mem == updated_centroids) state <= DONE;`) so iterations stop early once centroids stabilize.
