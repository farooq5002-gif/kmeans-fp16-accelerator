# Task 07 • physical measurements pending

There is no Vivado installation available in the execution environment. The standard Linux simulation job has Icarus only. No synthesis, placement or routing was attempted. No configuration has a measured fit, failure, slack, frequency, board throughput, power or energy result. The older isolated accumulator script does not cover the system.

## Reproducible design matrix

Run these commands from 07 with Python 3.14.11 and NumPy 2.5.0, then a licensed Vivado installation supporting xc7z020clg400-1. Use a new directory each time.

```sh
python -B prepare.py fresh
vivado -mode batch -source route.tcl -tclargs fresh
```

Preparation passed (exit 0, [host timing](host.log)). The Tcl is structurally complete but unexecuted. The six out-of-context core runs use one period (10 ns), 1 ns interface delays, 192 points, K=3, five passes, 37-bit Q24, SSE and early stopping off. Compare 0 serial without retry, 1 tree2 and 2 all FP32 with identical stored inputs, memories and interfaces within D13 and D64. A maximum-frequency comparison must check the complete path and all unconstrained endpoints. Report each failed configuration. The wide debug interface is not a board pinout. No narrower accumulator cost claim is made.

## Measurement boundaries

The peak scan, half encoding and conversion to packed half storage took median 92.4 and 131.25 microseconds for the D13 and D64 development batches on this host (20 warmups, 1,000 repetitions). This includes Python overhead and excludes file loading, initialization, memory transfer and device execution. Record those costs separately. Raw plus half arrays require 24,960 and 122,880 bytes before temporaries. Report real transfer times and peak memory for any deployed interface.

[Simulator log](../06/simulation.log) and [case order](../06/cases.csv) show that on the same five-point mixed case over three passes, modes 0, 1 and 2 consumed 21, 29 and 63 testbench clocks. The 3/15 selective requests incurred eight extra clocks with the deterministic every-fourth-clock response gate. On the all-zero 256-row case modes 0, 1 and 2 used 774, 3075 and 3075 clocks. These are two-dimensional synthetic stalls, excluding setup. Unbounded response stalls give no finite worst-case latency.

For a matched workload with M assignments let B be no-retry cycles, H additional fixed cycles, C additional cycles per selected row, P all-FP32 cycles and f_s, f_p the routed selective and all-FP32 clock rates. Ignoring equal host costs, selective wins in elapsed time when p < (P f_s/f_p - B - H)/(MC), provided C is positive and the cost model holds. In the mixed trace at equal clock periods, H=0 and observed C=8/3 give an illustrative crossover of 1.05. It lies outside [0,1] because stall costs depend on request timing. The zero trace has a crossover of 1. Neither value predicts a workload break-even point. The 1% gate in Task 05 is an algorithmic budget. It has no calibrated physical meaning.

**Still required.** Collect six utilization and timing reports with post-route DRC, resource counts, slack and route status. Measure D13 and D64 cycle traces including stalls, actual retry activity, host transfers, worst-case service bounds and sustained batches per second on the same interface. Validate the complete top at both dimensions. Any power estimate needs representative switching activity and named measurement boundaries. Until then restrict the paper to numerical results and the stated RTL checks.
