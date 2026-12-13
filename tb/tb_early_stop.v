/*
 * tb_early_stop.v – Self-checking testbench for EARLY_STOP convergence detection
 *
 * What it does:
 *   Tests four configurations of `kmeans_top`:
 *     1. Default v1 regression check (N=32, K=3, ITER=5, EARLY_STOP=0):
 *        Must take exactly 170 cycles and report iterations_used == 5.
 *     2. 1-iteration convergence (N=12, K=3, ITER=5, EARLY_STOP=1):
 *        Centroids already equal cluster means, so it must stop at
 *        iterations_used == 1 (14 cycles).
 *     3. Multi-iteration convergence (N=16, K=3, ITER=8, EARLY_STOP=1):
 *        Centroids shift across iterations and converge at iterations_used == 6
 *        (108 cycles, stopping early before max=8).
 *     4. Hits maximum iterations (N=16, K=3, ITER=2, EARLY_STOP=1):
 *        Does not converge within 2 iterations, so it must hit the cap
 *        iterations_used == 2 (36 cycles).
 *
 *   For every case, checks labels (exact) and centroids (<= 1%) against the
 *   golden model outputs, prints PASS or FAIL, and dumps tb_early_stop.vcd.
 */

`timescale 1ns / 1ps

module tb_early_stop;

    reg clk;
    initial clk = 1'b0;
    always #5 clk = ~clk;

    // ── Instance 1: Default v1 mode (EARLY_STOP=0, N=32, K=3, ITER=5) ──
    reg  rst1, start1;
    wire done1;
    wire [2:0] state1;
    wire [4:0] pi1;
    wire [15:0] d0_1, d1_1, d2_1;
    wire [1:0] lbl1;
    wire [32*2-1:0] labels1;
    wire [3*2*16-1:0] cents1;
    wire [2:0] iters1;

    kmeans_top #(
        .NUM_POINTS(32), .K(3), .DIM(2), .ITERATIONS(5), .EARLY_STOP(0),
        .POINTS_FILE("data/points.mem"),
        .CENTROIDS_FILE("data/init_centroids.mem")
    ) dut_default (
        .clk(clk), .rst(rst1), .start(start1), .done(done1),
        .state(state1), .point_index(pi1),
        .d0(d0_1), .d1(d1_1), .d2(d2_1), .label(lbl1),
        .labels_out(labels1), .centroids_out(cents1),
        .iterations_used(iters1)
    );

    // ── Instance 2: 1-iteration convergence (EARLY_STOP=1, N=12, K=3, ITER=5) ──
    reg  rst2, start2;
    wire done2;
    wire [2:0] state2;
    wire [3:0] pi2;
    wire [15:0] d0_2, d1_2, d2_2;
    wire [1:0] lbl2;
    wire [12*2-1:0] labels2;
    wire [3*2*16-1:0] cents2;
    wire [2:0] iters2;

    kmeans_top #(
        .NUM_POINTS(12), .K(3), .DIM(2), .ITERATIONS(5), .EARLY_STOP(1),
        .POINTS_FILE("data/early_stop/one_iter/points.mem"),
        .CENTROIDS_FILE("data/early_stop/one_iter/init_centroids.mem")
    ) dut_one (
        .clk(clk), .rst(rst2), .start(start2), .done(done2),
        .state(state2), .point_index(pi2),
        .d0(d0_2), .d1(d1_2), .d2(d2_2), .label(lbl2),
        .labels_out(labels2), .centroids_out(cents2),
        .iterations_used(iters2)
    );

    // ── Instance 3: Several iterations (< max) (EARLY_STOP=1, N=16, K=3, ITER=8) ──
    reg  rst3, start3;
    wire done3;
    wire [2:0] state3;
    wire [3:0] pi3;
    wire [15:0] d0_3, d1_3, d2_3;
    wire [1:0] lbl3;
    wire [16*2-1:0] labels3;
    wire [3*2*16-1:0] cents3;
    wire [3:0] iters3;

    kmeans_top #(
        .NUM_POINTS(16), .K(3), .DIM(2), .ITERATIONS(8), .EARLY_STOP(1),
        .POINTS_FILE("data/early_stop/several/points.mem"),
        .CENTROIDS_FILE("data/early_stop/several/init_centroids.mem")
    ) dut_several (
        .clk(clk), .rst(rst3), .start(start3), .done(done3),
        .state(state3), .point_index(pi3),
        .d0(d0_3), .d1(d1_3), .d2(d2_3), .label(lbl3),
        .labels_out(labels3), .centroids_out(cents3),
        .iterations_used(iters3)
    );

    // ── Instance 4: Hits maximum iterations (EARLY_STOP=1, N=16, K=3, ITER=2) ──
    reg  rst4, start4;
    wire done4;
    wire [2:0] state4;
    wire [3:0] pi4;
    wire [15:0] d0_4, d1_4, d2_4;
    wire [1:0] lbl4;
    wire [16*2-1:0] labels4;
    wire [3*2*16-1:0] cents4;
    wire [1:0] iters4;

    kmeans_top #(
        .NUM_POINTS(16), .K(3), .DIM(2), .ITERATIONS(2), .EARLY_STOP(1),
        .POINTS_FILE("data/early_stop/max_iter/points.mem"),
        .CENTROIDS_FILE("data/early_stop/max_iter/init_centroids.mem")
    ) dut_max (
        .clk(clk), .rst(rst4), .start(start4), .done(done4),
        .state(state4), .point_index(pi4),
        .d0(d0_4), .d1(d1_4), .d2(d2_4), .label(lbl4),
        .labels_out(labels4), .centroids_out(cents4),
        .iterations_used(iters4)
    );

    // ── Expected data arrays ─────────────────────────────────
    reg [1:0]  exp_lbl1 [0:31];
    reg [15:0] exp_c1   [0:5];
    reg [1:0]  exp_lbl2 [0:11];
    reg [15:0] exp_c2   [0:5];
    reg [1:0]  exp_lbl3 [0:15];
    reg [15:0] exp_c3   [0:5];
    reg [1:0]  exp_lbl4 [0:15];
    reg [15:0] exp_c4   [0:5];

    integer cyc, i, errors;
    reg [15:0] hw_c, g_c;
    real r_hw, r_g, pct;

    function real fp16_to_real;
        input [15:0] fp;
        reg sign; integer exp_u; real frac, val; integer s;
        begin
            sign  = fp[15];
            exp_u = fp[14:10];
            if (exp_u == 0) fp16_to_real = 0.0;
            else begin
                frac = 1.0 + (fp[9:0] / 1024.0);
                val  = frac;
                if (exp_u > 15)
                    for (s = 15; s < exp_u; s = s + 1) val = val * 2.0;
                else
                    for (s = exp_u; s < 15; s = s + 1) val = val / 2.0;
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

    initial begin
        $dumpfile("tb_early_stop.vcd");
        $dumpvars(0, tb_early_stop);

        $readmemh("data/expected_labels.mem", exp_lbl1);
        $readmemh("data/expected_centroids.mem", exp_c1);
        $readmemh("data/early_stop/one_iter/expected_labels.mem", exp_lbl2);
        $readmemh("data/early_stop/one_iter/expected_centroids.mem", exp_c2);
        $readmemh("data/early_stop/several/expected_labels.mem", exp_lbl3);
        $readmemh("data/early_stop/several/expected_centroids.mem", exp_c3);
        $readmemh("data/early_stop/max_iter/expected_labels.mem", exp_lbl4);
        $readmemh("data/early_stop/max_iter/expected_centroids.mem", exp_c4);

        errors = 0;

        // Hold all resets initially
        rst1 = 1; start1 = 0;
        rst2 = 1; start2 = 0;
        rst3 = 1; start3 = 0;
        rst4 = 1; start4 = 0;
        @(posedge clk);
        @(posedge clk);

        // ── Case 1: Default EARLY_STOP=0 (must be 170 cycles, iters=5) ──
        rst1 = 0;
        @(posedge clk); start1 = 1;
        @(posedge clk); start1 = 0;
        cyc = 0;
        while (!done1 && cyc < 1000) begin @(posedge clk); cyc = cyc + 1; end
        $display("[Case 1: Default EARLY_STOP=0] cycles=%0d (exp 170), iterations_used=%0d (exp 5)", cyc, iters1);
        if (!done1 || cyc != 170 || iters1 != 5) begin
            $display("FAIL Case 1: cycle/iteration mismatch");
            errors = errors + 1;
        end
        for (i = 0; i < 32; i = i + 1) begin
            if (labels1[i*2 +: 2] !== exp_lbl1[i]) begin
                $display("FAIL Case 1 label[%0d]: hw=%0d exp=%0d", i, labels1[i*2 +: 2], exp_lbl1[i]);
                errors = errors + 1;
            end
        end
        for (i = 0; i < 6; i = i + 1) begin
            hw_c = cents1[i*16 +: 16]; g_c = exp_c1[i];
            r_hw = fp16_to_real(hw_c); r_g = fp16_to_real(g_c);
            pct = (abs_real(r_g) > 1e-6) ? (abs_real(r_hw - r_g) / abs_real(r_g) * 100.0) : abs_real(r_hw - r_g) * 100.0;
            if (pct > 1.0) begin
                $display("FAIL Case 1 cent[%0d]: hw=%h exp=%h diff=%0.4f%%", i, hw_c, g_c, pct);
                errors = errors + 1;
            end
        end

        // ── Case 2: 1-iteration convergence ──────────────────
        rst2 = 0;
        @(posedge clk); start2 = 1;
        @(posedge clk); start2 = 0;
        cyc = 0;
        while (!done2 && cyc < 1000) begin @(posedge clk); cyc = cyc + 1; end
        $display("[Case 2: 1-iter convergence]   cycles=%0d (exp 14),  iterations_used=%0d (exp 1)", cyc, iters2);
        if (!done2 || cyc != 14 || iters2 != 1) begin
            $display("FAIL Case 2: cycle/iteration mismatch");
            errors = errors + 1;
        end
        for (i = 0; i < 12; i = i + 1) begin
            if (labels2[i*2 +: 2] !== exp_lbl2[i]) begin
                $display("FAIL Case 2 label[%0d]: hw=%0d exp=%0d", i, labels2[i*2 +: 2], exp_lbl2[i]);
                errors = errors + 1;
            end
        end
        for (i = 0; i < 6; i = i + 1) begin
            hw_c = cents2[i*16 +: 16]; g_c = exp_c2[i];
            r_hw = fp16_to_real(hw_c); r_g = fp16_to_real(g_c);
            pct = (abs_real(r_g) > 1e-6) ? (abs_real(r_hw - r_g) / abs_real(r_g) * 100.0) : abs_real(r_hw - r_g) * 100.0;
            if (pct > 1.0) begin
                $display("FAIL Case 2 cent[%0d]: hw=%h exp=%h diff=%0.4f%%", i, hw_c, g_c, pct);
                errors = errors + 1;
            end
        end

        // ── Case 3: Multi-iteration convergence (< max=8) ────
        rst3 = 0;
        @(posedge clk); start3 = 1;
        @(posedge clk); start3 = 0;
        cyc = 0;
        while (!done3 && cyc < 1000) begin @(posedge clk); cyc = cyc + 1; end
        $display("[Case 3: Several iters (<8)]    cycles=%0d (exp 108), iterations_used=%0d (exp 6)", cyc, iters3);
        if (!done3 || cyc != 108 || iters3 != 6) begin
            $display("FAIL Case 3: cycle/iteration mismatch");
            errors = errors + 1;
        end
        for (i = 0; i < 16; i = i + 1) begin
            if (labels3[i*2 +: 2] !== exp_lbl3[i]) begin
                $display("FAIL Case 3 label[%0d]: hw=%0d exp=%0d", i, labels3[i*2 +: 2], exp_lbl3[i]);
                errors = errors + 1;
            end
        end
        for (i = 0; i < 6; i = i + 1) begin
            hw_c = cents3[i*16 +: 16]; g_c = exp_c3[i];
            r_hw = fp16_to_real(hw_c); r_g = fp16_to_real(g_c);
            pct = (abs_real(r_g) > 1e-6) ? (abs_real(r_hw - r_g) / abs_real(r_g) * 100.0) : abs_real(r_hw - r_g) * 100.0;
            if (pct > 1.0) begin
                $display("FAIL Case 3 cent[%0d]: hw=%h exp=%h diff=%0.4f%%", i, hw_c, g_c, pct);
                errors = errors + 1;
            end
        end

        // ── Case 4: Hits maximum iterations (max=2) ──────────
        rst4 = 0;
        @(posedge clk); start4 = 1;
        @(posedge clk); start4 = 0;
        cyc = 0;
        while (!done4 && cyc < 1000) begin @(posedge clk); cyc = cyc + 1; end
        $display("[Case 4: Hits max iter (=2)]    cycles=%0d (exp 36),  iterations_used=%0d (exp 2)", cyc, iters4);
        if (!done4 || cyc != 36 || iters4 != 2) begin
            $display("FAIL Case 4: cycle/iteration mismatch");
            errors = errors + 1;
        end
        for (i = 0; i < 16; i = i + 1) begin
            if (labels4[i*2 +: 2] !== exp_lbl4[i]) begin
                $display("FAIL Case 4 label[%0d]: hw=%0d exp=%0d", i, labels4[i*2 +: 2], exp_lbl4[i]);
                errors = errors + 1;
            end
        end
        for (i = 0; i < 6; i = i + 1) begin
            hw_c = cents4[i*16 +: 16]; g_c = exp_c4[i];
            r_hw = fp16_to_real(hw_c); r_g = fp16_to_real(g_c);
            pct = (abs_real(r_g) > 1e-6) ? (abs_real(r_hw - r_g) / abs_real(r_g) * 100.0) : abs_real(r_hw - r_g) * 100.0;
            if (pct > 1.0) begin
                $display("FAIL Case 4 cent[%0d]: hw=%h exp=%h diff=%0.4f%%", i, hw_c, g_c, pct);
                errors = errors + 1;
            end
        end

        $display("\n=== SUMMARY ===");
        $display("Errors: %0d", errors);
        if (errors == 0)
            $display("PASS");
        else
            $display("FAIL");

        #20;
        $finish;
    end

endmodule
