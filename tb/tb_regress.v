/*
 * tb_regress.v – Parameterized Scaling Regression Testbench for kmeans_top
 *
 * What it does:
 *   Instantiates `kmeans_top` with arbitrary NUM_POINTS, K, DIM, ITERATIONS,
 *   EARLY_STOP, and SSE_EN, using memory files specified by parameters.
 *   Verifies:
 *     1. All NUM_POINTS labels match EXP_LABELS_FILE exactly.
 *     2. All K * DIM final centroid coordinates match EXP_CENTROIDS_FILE within 1%.
 *     3. When SSE_EN=1, final `sse` output matches EXP_SSE_FILE bit-exactly.
 *   Prints machine-readable metrics (CYCLES=..., ITERS=..., and SSE_ERR=...
 *   when SSE_EN=1) and PASS or FAIL.
 */

`timescale 1ns / 1ps

module tb_regress;

    parameter NUM_POINTS         = 32;
    parameter K                  = 3;
    parameter DIM                = 2;
    parameter ITERATIONS         = 5;
    parameter EARLY_STOP         = 0;
    parameter SSE_EN             = 0;
    parameter POINTS_FILE        = "data/regress/points.mem";
    parameter CENTROIDS_FILE     = "data/regress/init_centroids.mem";
    parameter EXP_LABELS_FILE    = "data/regress/expected_labels.mem";
    parameter EXP_CENTROIDS_FILE = "data/regress/expected_centroids.mem";
    parameter EXP_SSE_FILE       = "data/regress/expected_sse.mem";
    parameter DUMP_VCD           = 0;
    parameter VCD_FILE           = "tb_regress.vcd";

    localparam LABEL_W    = (K > 1) ? $clog2(K) : 1;
    localparam IDX_W      = (NUM_POINTS > 1) ? $clog2(NUM_POINTS) : 1;
    localparam ITER_CNT_W = $clog2(ITERATIONS + 1);

    // ── Signals (exact VCD signal names) ─────────────────────
    reg                              clk;
    reg                              rst;
    reg                              start;
    wire                             done;
    wire [2:0]                       state;
    wire [IDX_W-1:0]                 point_index;
    wire [15:0]                      d0;
    wire [15:0]                      d1;
    wire [15:0]                      d2;
    wire [LABEL_W-1:0]               label;
    wire [NUM_POINTS*LABEL_W-1:0]    labels_out;
    wire [K*DIM*16-1:0]              centroids_out;
    wire [ITER_CNT_W-1:0]            iterations_used;
    wire signed [63:0]               sse;

    // ── DUT ──────────────────────────────────────────────────
    kmeans_top #(
        .NUM_POINTS     (NUM_POINTS),
        .K              (K),
        .DIM            (DIM),
        .ITERATIONS     (ITERATIONS),
        .EARLY_STOP     (EARLY_STOP),
        .SSE_EN         (SSE_EN),
        .POINTS_FILE    (POINTS_FILE),
        .CENTROIDS_FILE (CENTROIDS_FILE)
    ) dut (
        .clk             (clk),
        .rst             (rst),
        .start           (start),
        .done            (done),
        .state           (state),
        .point_index     (point_index),
        .d0              (d0),
        .d1              (d1),
        .d2              (d2),
        .label           (label),
        .labels_out      (labels_out),
        .centroids_out   (centroids_out),
        .iterations_used (iterations_used),
        .sse             (sse)
    );

    reg [LABEL_W-1:0] expected_labels    [0:NUM_POINTS-1];
    reg [15:0]        expected_centroids [0:K*DIM-1];
    reg signed [63:0] expected_sse_mem   [0:0];

    integer i, k_i, d_i, label_errors, cent_errors, sse_errors, cycles;
    reg [LABEL_W-1:0] got_lbl;
    reg [15:0]        hw_val, exp_val;
    real              r_hw, r_exp, pct_err, max_pct_err;

    function real fp16_to_real;
        input [15:0] fp;
        reg        sign;
        integer    exp_u;
        real       frac, val;
        integer    s;
        begin
            sign  = fp[15];
            exp_u = fp[14:10];
            if (exp_u == 0) begin
                fp16_to_real = 0.0;
            end else begin
                frac = 1.0 + (fp[9:0] / 1024.0);
                val  = frac;
                if (exp_u > 15) begin
                    for (s = 15; s < exp_u; s = s + 1)
                        val = val * 2.0;
                end else if (exp_u < 15) begin
                    for (s = exp_u; s < 15; s = s + 1)
                        val = val / 2.0;
                end
                fp16_to_real = sign ? -val : val;
            end
        end
    endfunction

    function real abs_real;
        input real x;
        begin
            abs_real = (x < 0.0) ? -x : x;
        end
    endfunction

    initial clk = 1'b0;
    always #5 clk = ~clk;

    initial begin
        if (DUMP_VCD) begin
            $dumpfile(VCD_FILE);
            $dumpvars(0, tb_regress);
        end

        $readmemh(EXP_LABELS_FILE, expected_labels);
        $readmemh(EXP_CENTROIDS_FILE, expected_centroids);
        if (SSE_EN) begin
            $readmemh(EXP_SSE_FILE, expected_sse_mem);
        end

        rst   = 1'b1;
        start = 1'b0;
        @(posedge clk);
        @(posedge clk);
        rst = 1'b0;

        @(posedge clk);
        start = 1'b1;
        @(posedge clk);
        start = 1'b0;

        cycles = 0;
        while (!done && cycles < 50000) begin
            @(posedge clk);
            cycles = cycles + 1;
        end

        if (!done) begin
            $display("FAIL: Timeout after %0d cycles", cycles);
            $finish;
        end

        label_errors = 0;
        for (i = 0; i < NUM_POINTS; i = i + 1) begin
            got_lbl = labels_out[i*LABEL_W +: LABEL_W];
            if (got_lbl !== expected_labels[i]) begin
                $display("MISMATCH_LABEL pt[%0d]: hw=%0d golden=%0d",
                         i, got_lbl, expected_labels[i]);
                label_errors = label_errors + 1;
            end
        end

        cent_errors = 0;
        max_pct_err = 0.0;
        for (k_i = 0; k_i < K; k_i = k_i + 1) begin
            for (d_i = 0; d_i < DIM; d_i = d_i + 1) begin
                hw_val  = centroids_out[(k_i*DIM + d_i)*16 +: 16];
                exp_val = expected_centroids[k_i*DIM + d_i];
                r_hw    = fp16_to_real(hw_val);
                r_exp   = fp16_to_real(exp_val);

                if (abs_real(r_exp) > 1e-6)
                    pct_err = abs_real(r_hw - r_exp) / abs_real(r_exp) * 100.0;
                else
                    pct_err = abs_real(r_hw - r_exp) * 100.0;

                if (pct_err > max_pct_err)
                    max_pct_err = pct_err;

                if (pct_err > 1.0) begin
                    $display("MISMATCH_CENTROID c[%0d][%0d]: hw=%0.6f(%h) golden=%0.6f(%h) err=%0.4f%%",
                             k_i, d_i, r_hw, hw_val, r_exp, exp_val, pct_err);
                    cent_errors = cent_errors + 1;
                end
            end
        end

        sse_errors = 0;
        if (SSE_EN) begin
            if (sse !== expected_sse_mem[0]) begin
                $display("MISMATCH_SSE: hw=%016h golden=%016h", sse, expected_sse_mem[0]);
                sse_errors = 1;
            end
            $display("METRICS: N=%0d K=%0d DIM=%0d ITER=%0d ES=%0d CYCLES=%0d ITERS=%0d LABEL_ERR=%0d CENT_ERR=%0d MAX_ERR_PCT=%0.4f SSE_ERR=%0d SSE_HEX=%016h",
                     NUM_POINTS, K, DIM, ITERATIONS, EARLY_STOP, cycles, iterations_used,
                     label_errors, cent_errors, max_pct_err, sse_errors, sse);
        end else begin
            $display("METRICS: N=%0d K=%0d DIM=%0d ITER=%0d ES=%0d CYCLES=%0d ITERS=%0d LABEL_ERR=%0d CENT_ERR=%0d MAX_ERR_PCT=%0.4f",
                     NUM_POINTS, K, DIM, ITERATIONS, EARLY_STOP, cycles, iterations_used,
                     label_errors, cent_errors, max_pct_err);
        end

        if (label_errors == 0 && cent_errors == 0 && sse_errors == 0)
            $display("PASS");
        else
            $display("FAIL");

        #20;
        $finish;
    end

endmodule
