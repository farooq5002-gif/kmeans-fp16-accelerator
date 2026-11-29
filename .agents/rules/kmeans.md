# K-Means FP16 Accelerator (Verilog, course 1BEC302)

Spec: docs/PRD.pdf. Simulation only (Icarus Verilog + GTKWave).

## Commands
- Run all tests: `make test`
- Single testbench: `make tb_fp16_units`, `make tb_dist_argmin`, `make tb_kmeans_top`
- Golden model + vectors: `python3 python/gen_vectors.py`

## Rules
- All sizes are parameters: NUM_POINTS=32, K=3, DIM=2, ITERATIONS=5. Never hardcode them.
- FP16 only (1/5/10), round-to-nearest-even. No subnormals, NaN, or Inf.
- The Python numpy float16 model is the source of truth. Labels must match exactly; centroids within ~1%.
- Every module has a comment header (I must explain it in a viva). Prefer readable over clever.
- Every testbench is self-checking and prints PASS or FAIL, and dumps a VCD.
- Never move to the next build step until the current step's tests pass.
- Do not edit expected outputs to make a test pass. Fix the RTL.
- Commit to git after each passing step.
