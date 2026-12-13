/*
 * tb_kmeans_top.v – Self-checking testbench for kmeans_top (5 full iterations)
 *
 * What it does:
 *   Instantiates `kmeans_top` with NUM_POINTS=32, K=3, DIM=2, ITERATIONS=5.
 *   Pulses reset and start, waits for `done`, and verifies:
 *     1. All 32 stored labels match `data/expected_labels.mem` exactly.
 *     2. All K=3 final centroids match `data/expected_centroids.mem` within 1%.
 *   Prints PASS or FAIL and dumps `tb_kmeans_top.vcd` with clear signals:
 *   state, point_index, d0, d1, d2, label, centroid, distance.
 */

`timescale 1ns / 1ps

module tb_kmeans_top;

    parameter NUM_POINTS = 32;
    parameter K          = 3;
    parameter DIM        = 2;
    parameter ITERATIONS = 5;
    parameter LABEL_W    = (K > 1) ? $clog2(K) : 1;
    parameter IDX_W      = (NUM_POINTS > 1) ? $clog2(NUM_POINTS) : 1;

    // ── Signals ──────────────────────────────────────────────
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

    // ── Instantiate DUT ──────────────────────────────────────
    kmeans_top #(
        .NUM_POINTS     (NUM_POINTS),
        .K              (K),
        .DIM            (DIM),
        .ITERATIONS     (ITERATIONS),
        .POINTS_FILE    ("data/points.mem"),
        .CENTROIDS_FILE ("data/init_centroids.mem")
    ) dut (
        .clk           (clk),
        .rst           (rst),
        .start         (start),
        .done          (done),
        .state         (state),
        .point_index   (point_index),
        .d0            (d0),
        .d1            (d1),
        .d2            (d2),
        .label         (label),
        .labels_out    (labels_out),
        .centroids_out (centroids_out)
    );

    // Expected memories
    reg [LABEL_W-1:0] expected_labels    [0:NUM_POINTS-1];
    reg [15:0]        expected_centroids [0:K*DIM-1];

    integer i, k, errors, cycles;
    reg [LABEL_W-1:0] got_lbl;
    reg [15:0]        hw_cx, hw_cy, exp_cx, exp_cy;
    real              r_hw_x, r_hw_y, r_exp_x, r_exp_y;
    real              pct_err_x, pct_err_y;

    // Helper: convert normal FP16 hex to real for % error comparison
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

    // 10 ns clock (100 MHz)
    initial clk = 1'b0;
    always #5 clk = ~clk;

    initial begin
        $dumpfile("tb_kmeans_top.vcd");
        $dumpvars(0, tb_kmeans_top);

        $readmemh("data/expected_labels.mem", expected_labels);
        $readmemh("data/expected_centroids.mem", expected_centroids);

        // Drive and sample between rising edges to avoid a race with the DUT.
        rst   = 1'b1;
        start = 1'b0;
        @(negedge clk);
        @(negedge clk);
        rst = 1'b0;

        // Start accelerator
        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        // Wait for done with timeout guard
        cycles = 0;
        while (!done && cycles < 5000) begin
            @(negedge clk);
            cycles = cycles + 1;
        end

        if (done !== 1'b1) begin
            $display("FAIL: Timed out waiting for done after %0d cycles!", cycles);
            $finish;
        end

        $display("=== K-Means Top Simulation Completed in %0d cycles ===", cycles);

        if (cycles != ITERATIONS * (NUM_POINTS + 2)) begin
            $display("FAIL: unexpected number of assignment/update/check cycles");
            $finish;
        end
        if ((^centroids_out === 1'bx) || (^labels_out === 1'bx)) begin
            $display("FAIL: unknown bits in final output");
            $finish;
        end

        // 1. Verify all NUM_POINTS labels against expected_labels.mem
        errors = 0;
        for (i = 0; i < NUM_POINTS; i = i + 1) begin
            got_lbl = labels_out[i*LABEL_W +: LABEL_W];
            if (got_lbl !== expected_labels[i]) begin
                $display("FAIL point[%2d]: got label=%0d, expected=%0d",
                         i, got_lbl, expected_labels[i]);
                errors = errors + 1;
            end else begin
                $display("ok   point[%2d]: label=%0d", i, got_lbl);
            end
        end

        // 2. Verify all K final centroids against expected_centroids.mem (within 1%)
        $display("\n=== Final Centroids Comparison (HW vs Golden Model) ===");
        for (k = 0; k < K; k = k + 1) begin
            hw_cx  = centroids_out[(k*DIM + 0)*16 +: 16];
            hw_cy  = centroids_out[(k*DIM + 1)*16 +: 16];
            exp_cx = expected_centroids[k*DIM + 0];
            exp_cy = expected_centroids[k*DIM + 1];

            r_hw_x  = fp16_to_real(hw_cx);
            r_hw_y  = fp16_to_real(hw_cy);
            r_exp_x = fp16_to_real(exp_cx);
            r_exp_y = fp16_to_real(exp_cy);

            pct_err_x = (r_exp_x != 0.0) ? (abs_real(r_hw_x - r_exp_x) / abs_real(r_exp_x) * 100.0) : (abs_real(r_hw_x) * 100.0);
            pct_err_y = (r_exp_y != 0.0) ? (abs_real(r_hw_y - r_exp_y) / abs_real(r_exp_y) * 100.0) : (abs_real(r_hw_y) * 100.0);

            $display("  Cluster %0d: HW=(%0.6f, %0.6f) [%h, %h] | Golden=(%0.6f, %0.6f) [%h, %h] | Diff=(%0.4f%%, %0.4f%%)",
                     k, r_hw_x, r_hw_y, hw_cx, hw_cy,
                     r_exp_x, r_exp_y, exp_cx, exp_cy,
                     pct_err_x, pct_err_y);

            if (pct_err_x > 1.0 || pct_err_y > 1.0) begin
                $display("FAIL Cluster %0d centroid exceeds 1%% tolerance!", k);
                errors = errors + 1;
            end
        end

        $display("\n=== SUMMARY ===");
        $display("Total points: %0d, Clusters: %0d, Errors: %0d", NUM_POINTS, K, errors);
        if (errors == 0)
            $display("PASS");
        else
            $display("FAIL");

        #20;
        $finish;
    end

endmodule
