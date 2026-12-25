# Parallel FP16 K-means accelerator

A Verilog simulation of K-means clustering with three parallel distance units and a 64-bit fixed-point accumulator. The project asks how much the final centroids change when the hardware accumulates coordinates at higher precision than a software model that rounds after every FP16 addition.

On the supplied 32-point dataset, the project report records **32 matching labels out of 32**, **170 clock cycles** and **0.0591% maximum coordinate error**. Only one of the six centroid coordinates differs, by one FP16 step. These measurements describe a single simulation workload.

[Architecture and FSM](docs/README.md) · [Point 5 walkthrough](docs/TRACE.md) · [Project report](docs/REPORT.md) · [Testbenches](tb/)

## Reproduce the baseline

Run these commands from the repository root with Python 3.9+ and Icarus Verilog (`iverilog` and `vvp` on PATH). The Python code uses only the standard library. The original report used Icarus Verilog 12.

```sh
python verify_baseline.py
python run_tests.py
```

The first command regenerates the 13 baseline memory files in a temporary directory and checks them against [data/](data/). It then models the fixed-point update with the reference labels held constant. This isolates rounding effects. The second command compiles and simulates the RTL and returns a nonzero exit code on failure.

To inspect the full run, execute `python run_tests.py tb_kmeans_top` and open `tb_kmeans_top.vcd` in GTKWave. Follow `state`, `point_index`, `d0`, `d1`, `d2`, `label`, `centroids_out` and `done`.

## Numerical reproduction

[Study and replay instructions](research/README.md) · [Policy comparisons](research/policies.csv) · [Experimental logs](research/execution.log) · [File checks](research/baseline_diff.csv)

Two clean software runs reproduced all 17 archived result tables byte for byte. The study measures how coordinate scaling, accumulation order and selective FP32 distance recomputation affect assignments after five passes.

| Historical workload | Two-step selections / point-passes | Final labels differing from matched FP32 |
| --- | ---: | ---: |
| 1,000 mixtures with 2–13 features | 1,366 / 960,000 | 0 / 192,000 |
| 200 stress mixtures with 64 features | 1,764 / 192,000 | 245 / 38,400 |

The two-step rule recomputes all center distances for a point when the two smallest FP16 distance codes differ by at most two. The reference uses FP32 distances on every point with the same FP16 storage and fixed-point update. The stress generator also reduces the spread of the centers, so the effect of dimension alone remains unresolved. Scaling and retries are software experiments. The RTL below is unchanged.

## How the accelerator works

The [dataset generator](python/gen_vectors.py) uses seed 42 and places one point from each of three separated groups first. Those three points initialize the centroids. For each point, the hardware computes all three squared distances in the same assignment cycle. Comparing squared distances avoids a square root.

```mermaid
flowchart TD
    P["Current point"] --> D["Three parallel FP16 distance units"]
    C["Centroid memory"] --> D
    D --> A["Select the smallest squared distance"]
    A --> L["Label memory"]
    A --> S["Cluster sums and counts"]
    P --> S
    S --> U["Multiply by reciprocal and round to FP16"]
    U --> C
```

The [controller](rtl/kmeans_top.v) waits in LOAD for a start pulse. ASSIGN consumes one point per clock and resolves ties in favor of the lowest cluster index. UPDATE writes the new means, retaining the previous centroid for an empty cluster. CHECK starts another pass or enters DONE. Labels come from the final ASSIGN phase, before its centroid update.

| Quantity | Baseline |
| --- | ---: |
| Points × dimensions | 32 × 2 |
| Clusters × iterations | 3 × 5 |
| Point–centroid distance evaluations | 32 × 3 × 5 = 480 |
| Assignment cycles | 32 × 5 = 160 |
| UPDATE and CHECK cycles | 2 × 5 = 10 |
| Total cycles after accepting start | **170** |

## Where the one-step difference comes from

The [paper reference in `baseline_fp16`](python/gen_vectors.py) rounds every operation to binary16. The [RTL update](rtl/accum_update.v) accumulates each coordinate in signed Q39.24, multiplies the sum by a lookup-table reciprocal with 24 fractional bits, shifts the product and rounds the result to FP16. Both paths use the same point order.

| Cluster | Members | Reported RTL (x, y) | Python reference (x, y) | Largest relative error |
| --- | ---: | --- | --- | ---: |
| 0 | 11 | (2.03515625, 1.6513671875) | (2.03515625, 1.65234375) | 0.0591% |
| 1 | 11 | (20.296875, 19.859375) | (20.296875, 19.859375) | 0% |
| 2 | 10 | (1.796875, 20.015625) | (1.796875, 20.015625) | 0% |

Cluster 0's y-coordinate is `0x3e9b` in the reported RTL run and `0x3e9c` in the reference. The absolute difference is 0.0009765625. Dividing by the reference value of 1.65234375 gives 0.0591% after rounding. This measures agreement with the FP16 model. It does not establish which result is closer to a high-precision solution.

## Verification coverage

| Testbench | What it checks |
| --- | --- |
| [FP16 units](tb/tb_fp16_units.v) | 16 cases each for add, subtract, multiply and compare. Arithmetic allows one unit in the last place (ULP). Comparisons must match exactly. |
| [Distance and argmin](tb/tb_dist_argmin.v) | 10 points, 30 distances within one ULP and 10 exact labels, including a tie. |
| [Full system](tb/tb_kmeans_top.v) | 32 exact labels, six centroid coordinates within 1% of the nonzero reference values and the expected cycle count. |
| [Edge cases](tb/tb_edge_cases.v) | Three 8-point runs of 50 cycles each. Check empty-cluster retention, identical-point ties and finite outputs near the FP16 limit. |

**Correction to the original empty-cluster test.** The earlier input included (50, 50) as both a point and the third seed. That cluster could retain its centroid with one member. The [revised fixture](python/gen_edge_cases.py) keeps (50, 50) only as a seed. The test now checks that the cluster count is zero at every UPDATE and that the final centroid is unchanged. Use the revised run when citing this case.

## Experiments beyond the paper baseline

The scaling experiments use a different [Python model](python/golden_model.py). It reproduces the fixed-point sum and reciprocal used in hardware. Use it for hardware agreement tests. Keep the independent FP16 reference above for studying rounding differences. Regenerating the original files with `python python/gen_vectors.py` preserves that distinction.

With the same tools installed, run [regress.py](regress.py) from the repository root.

| Command | Experiment |
| --- | --- |
| `python regress.py` | Five point-count, dimension and cluster configurations across three seeds |
| `python regress.py --hard` | Overlapping groups, mixed signs, outliers and a larger separated case, with early stopping on and off |
| `python regress.py --sse` | Compare the sum of winning squared distances with the fixed-point reference |
| `python regress.py --sse-monotonic` | Check the error trajectory across one to five passes |

The default baseline disables both `EARLY_STOP` and `SSE_EN`. When enabled, early stopping compares successive centroid encodings. The optional sum of squared errors (SSE) uses distances from the assignment pass before the update. Report those experiments separately from the fixed five-pass result.

## Interpreting the results

- The datapath implements a subset of binary16. Subnormals, NaN and infinity are unsupported. Overflow saturates at magnitude 65504. Two different distances can saturate to the same value and change the winning label.
- The initial groups are well separated. The reference centroids stabilize after the first update, but the controller still runs all five passes. The label agreement on this dataset cannot establish accuracy on overlapping groups.
- This is a simulation study. Clock cycles alone provide no measured FPGA frequency, speedup, area, power or energy figures.

For a follow-up experiment, vary dimension and cluster overlap independently. Keep the input order, initial centers and pass count identical across implementations. Record label disagreements, saturated distances and centroid errors against a higher-precision reference for each seed. Save the Git commit, simulator version and complete regression log with every result.

## Project team

Farooque Abdullah, Divyansh Raj and Arnav Pal

Department of Electronics and Communication Engineering, Sir M. Visvesvaraya Institute of Technology, Bengaluru

Course 1BEC302, *AI Hardware Accelerator (GPU Unit)*, 2026–27. Guided by Dr. Sheetal Belaldavar.
