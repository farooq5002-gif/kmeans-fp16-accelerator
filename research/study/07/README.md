# Task 07 • physical measurements pending

There is no Vivado installation available in the execution environment. The standard Linux simulation job has Icarus only. No synthesis, placement or routing was attempted. No configuration has a measured fit, failure, slack, frequency, board throughput, power or energy result. The older isolated accumulator script does not cover the system.

## Reproducible design matrix

Run these commands from 07 with Python 3.14.11 and NumPy 2.5.0, then a licensed Vivado installation supporting xc7z020clg400-1. Use a new directory each time.

```sh
python -B prepare.py fresh
vivado -mode batch -source route.tcl -tclargs fresh
```

Preparation passed (exit 0, [host timing](host.log)). The Tcl is structurally complete but unexecuted. The six out-of-context core runs use one period (10 ns), 1 ns interface delays, 192 points, K=3, five passes, 37-bit Q24, SSE and early stopping off. Compare 0 serial without retry, 1 tree2 and 2 all FP32 with identical stored inputs, memories and interfaces within D13 and D64. A maximum-frequency comparison must check the complete path and all unconstrained endpoints. Report each failed configuration. The wide debug interface is not a board pinout. No narrower accumulator cost claim is made.

## Full-system simulations on 26 December

All six systems passed [Icarus 12.0 on GitHub Actions](https://github.com/farooq5002-gif/kmeans-fp16-accelerator/actions/runs/51913031243/job/160502472462) at commit 992025754fa745f0ba762cd4d8c2fd85e648ae39. The same run repeated the 26 inherited benches, 192 FP32 checks and 18 D2 cases. [Filtered log](wide.log) includes the fixture counts, tool versions and pass lines. These results extend the earlier two-dimensional checks in the [draft](../08/paper.pdf).

| Features | Distance mode | FP32 requests / 960 | Clocks | Final differences vs all FP32 / 192 |
| --- | --- | ---: | ---: | ---: |
| 13 | Serial without retry | 0 | 970 | 6 |
| 13 | Balanced two-step | 6 | 985 | 0 |
| 13 | All FP32 | 960 | 3843 | 0 |
| 64 | Serial without retry | 0 | 970 | 10 |
| 64 | Balanced two-step | 5 | 983 | 0 |
| 64 | All FP32 | 960 | 3843 | 0 |

Each dimension uses one development draw at spread 0.125, repeat 0. The seed, stored points and initial centers match the route inputs. All modes completed five passes with disabled SSE and early stopping. Mode 0 differs from the serial two-step comparator in the numerical study. The 37-bit bench checks every label, count, prefix sum, update and requested wide response against the model.

Under the fixed response gate the selected design needed 15 and 13 additional clocks over mode 0. At the observed retry rates (0.625% and 0.521%), the selective design beats mode 2 in core elapsed time only if its routed frequency exceeds 985/3843 or 983/3843 of the corresponding mode 2 frequency, respectively, assuming the same cycle traces. Neither frequency has been measured. With the gate opening every fourth clock, each request adds one to four clocks. Five passes therefore take at most 970 + 4r clocks for r requests under this gate. Even nine requests (below 1% of 960) can add up to 36 clocks. This bound excludes setup and transfer and does not apply to arbitrary stalls.

### Reproduce the comparison

From 07 use new output directories and the [simulation prerequisites](../06/README.md).

```sh
python -B ../06/bench.py matrix simulate
python -B prepare.py matched
python -B cycles.py matrix matched > replay.csv
```

[cycles.py](cycles.py) verifies the memory contents, reads each golden request bit and label, reconstructs the clock schedule and checks all six totals against wide.log. The [per-pass table](cycles.csv) is that replay. Only the run totals are direct simulator clock measurements. Use generate in place of simulate to check just the recorded data locally.

## Measurement boundaries

The peak scan, half encoding and conversion to packed half storage took median 92.4 and 131.25 microseconds for the D13 and D64 development batches on this host (20 warmups, 1,000 repetitions). This includes Python overhead and excludes file loading, initialization, memory transfer and device execution. Record those costs separately. Raw plus half arrays require 24,960 and 122,880 bytes before temporaries. Report real transfer times and peak memory for any deployed interface.

[Simulator log](../06/simulation.log) and [case order](../06/cases.csv) show that on the same five-point mixed case over three passes, modes 0, 1 and 2 consumed 21, 29 and 63 testbench clocks. The 3/15 selective requests incurred eight extra clocks with the deterministic every-fourth-clock response gate. On the all-zero 256-row case modes 0, 1 and 2 used 774, 3075 and 3075 clocks. These are two-dimensional synthetic stalls, excluding setup. Unbounded response stalls give no finite worst-case latency.

For a matched workload with M assignments let B be no-retry cycles, H additional fixed cycles, C additional cycles per selected row, P all-FP32 cycles and f_s, f_p the routed selective and all-FP32 clock rates. Ignoring equal host costs, selective wins in elapsed time when p < (P f_s/f_p - B - H)/(MC), provided C is positive and the cost model holds. In the mixed trace at equal clock periods, H=0 and observed C=8/3 give an illustrative crossover of 1.05. It lies outside [0,1] because stall costs depend on request timing. The zero trace has a crossover of 1. Neither value predicts a workload break-even point. The 1% gate in Task 05 is an algorithmic budget. It has no calibrated physical meaning.

**Still required.** Collect six utilization and timing reports with post-route DRC, resource counts, slack and route status. Measure host transfers, physical service bounds and sustained batches per second on the same interface. Validate the implemented top on hardware at both dimensions. Any power estimate needs representative switching activity and named measurement boundaries. Until then restrict the paper to numerical results and the stated RTL checks.
