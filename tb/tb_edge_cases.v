/*
 * tb_edge_cases.v – Edge-case testbench for kmeans_top
 *
 * What it does:
 *   Runs three edge-case scenarios through kmeans_top (8 points, K=3, 5 iters):
 *
 *   1. Empty cluster:  All points are near two of three centroids.
 *      Cluster 2 gets zero points, so its centroid must stay at (50,50).
 *
 *   2. Identical points:  All 8 points are (5,5) and all centroids start
 *      as (5,5).  All distances are zero, tie-break gives all to cluster 0.
 *      Clusters 1 and 2 are empty and keep their initial centroid.
 *
 *   3. Large values near 65504:  Coordinates near FP16 max.
 *      Squared distances may saturate.  Design must not hang and
 *      centroids must be valid FP16 values (not x/z).
 *
 *   For each scenario: check no timeout (no hang), check centroids are
 *   valid, and for scenario 1 check the empty-cluster centroid is preserved.
 *   Prints PASS or FAIL and dumps tb_edge_cases.vcd.
 */

`timescale 1ns / 1ps

module tb_edge_cases;

    parameter NP   = 8;
    parameter K    = 3;
    parameter DIM  = 2;
    parameter ITER = 5;
    parameter LW   = (K > 1) ? $clog2(K) : 1;
    parameter IW   = (NP > 1) ? $clog2(NP) : 1;

    // ── Clock ────────────────────────────────────────────────
    reg clk;
    initial clk = 0;
    always #5 clk = ~clk;

    integer total_errors;

    // ═══════════════════════════════════════════════════════════
    //  Scenario 1 – Empty Cluster
    // ═══════════════════════════════════════════════════════════
    reg                       rst1, start1;
    wire                      done1;
    wire [2:0]                state1;
    wire [IW-1:0]             pi1;
    wire [15:0]               d0_1, d1_1, d2_1;
    wire [LW-1:0]             label1;
    wire [NP*LW-1:0]          labels1;
    wire [K*DIM*16-1:0]       cents1;

    kmeans_top #(
        .NUM_POINTS(NP), .K(K), .DIM(DIM), .ITERATIONS(ITER),
        .POINTS_FILE("data/edge_empty_points.mem"),
        .CENTROIDS_FILE("data/edge_empty_centroids.mem")
    ) dut_empty (
        .clk(clk), .rst(rst1), .start(start1), .done(done1),
        .state(state1), .point_index(pi1),
        .d0(d0_1), .d1(d1_1), .d2(d2_1), .label(label1),
        .labels_out(labels1), .centroids_out(cents1)
    );

    // ═══════════════════════════════════════════════════════════
    //  Scenario 2 – Identical Points
    // ═══════════════════════════════════════════════════════════
    reg                       rst2, start2;
    wire                      done2;
    wire [2:0]                state2;
    wire [IW-1:0]             pi2;
    wire [15:0]               d0_2, d1_2, d2_2;
    wire [LW-1:0]             label2;
    wire [NP*LW-1:0]          labels2;
    wire [K*DIM*16-1:0]       cents2;

    kmeans_top #(
        .NUM_POINTS(NP), .K(K), .DIM(DIM), .ITERATIONS(ITER),
        .POINTS_FILE("data/edge_identical_points.mem"),
        .CENTROIDS_FILE("data/edge_identical_centroids.mem")
    ) dut_ident (
        .clk(clk), .rst(rst2), .start(start2), .done(done2),
        .state(state2), .point_index(pi2),
        .d0(d0_2), .d1(d1_2), .d2(d2_2), .label(label2),
        .labels_out(labels2), .centroids_out(cents2)
    );

    // ═══════════════════════════════════════════════════════════
    //  Scenario 3 – Large Values Near 65504
    // ═══════════════════════════════════════════════════════════
    reg                       rst3, start3;
    wire                      done3;
    wire [2:0]                state3;
    wire [IW-1:0]             pi3;
    wire [15:0]               d0_3, d1_3, d2_3;
    wire [LW-1:0]             label3;
    wire [NP*LW-1:0]          labels3;
    wire [K*DIM*16-1:0]       cents3;

    kmeans_top #(
        .NUM_POINTS(NP), .K(K), .DIM(DIM), .ITERATIONS(ITER),
        .POINTS_FILE("data/edge_large_points.mem"),
        .CENTROIDS_FILE("data/edge_large_centroids.mem")
    ) dut_large (
        .clk(clk), .rst(rst3), .start(start3), .done(done3),
        .state(state3), .point_index(pi3),
        .d0(d0_3), .d1(d1_3), .d2(d2_3), .label(label3),
        .labels_out(labels3), .centroids_out(cents3)
    );

    // ── Helpers ──────────────────────────────────────────────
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

    function is_valid_fp16;
        input [15:0] v;
        begin
            // Valid if no x/z bits and exponent is not all-ones (no Inf/NaN)
            is_valid_fp16 = (^v !== 1'bx) && (v[14:10] != 5'b11111);
        end
    endfunction

    // ── Run all three scenarios ──────────────────────────────
    // Drive and sample on falling edges, after the DUT's rising-edge updates.
    localparam EXPECTED_CYCLES = ITER * (NP + 2);
    integer cyc, errors, i, empty_checks;

    // UPDATE observes the completed assignments before CHECK clears the counts.
    always @(negedge clk) begin
        if (!rst1 && state1 == dut_empty.UPDATE) begin
            empty_checks = empty_checks + 1;
            if (dut_empty.u_accum_update.count_mem[2] !== 0) begin
                $display("FAIL: cluster 2 has members in pass %0d", empty_checks);
                total_errors = total_errors + 1;
            end
        end
    end
    reg [15:0] cx, cy;

    initial begin
        $dumpfile("tb_edge_cases.vcd");
        $dumpvars(0, tb_edge_cases);

        total_errors = 0;
        empty_checks = 0;

        // ──────────────────────────────────────────────────────
        //  Scenario 1: Empty Cluster
        // ──────────────────────────────────────────────────────
        $display("\n=== Scenario 1: Empty Cluster ===");
        rst1 = 1; start1 = 0;
        // also reset others to hold them quiet
        rst2 = 1; start2 = 0;
        rst3 = 1; start3 = 0;
        @(negedge clk); @(negedge clk);
        rst1 = 0;
        @(negedge clk); start1 = 1;
        @(negedge clk); start1 = 0;

        cyc = 0;
        while (!done1 && cyc < 2000) begin @(negedge clk); cyc = cyc + 1; end

        errors = 0;
        if (done1 !== 1'b1 || cyc != EXPECTED_CYCLES) begin
            $display("FAIL: scenario 1 done=%b after %0d cycles, expected %0d", done1, cyc, EXPECTED_CYCLES);
            errors = errors + 1;
        end else begin
            $display("  Completed in %0d cycles (no hang)", cyc);
        end

        if (empty_checks != ITER) begin
            $display("FAIL: expected %0d empty-cluster checks, saw %0d", ITER, empty_checks);
            errors = errors + 1;
        end

        // Check all 3 centroids are valid FP16
        for (i = 0; i < K; i = i + 1) begin
            cx = cents1[(i*DIM + 0)*16 +: 16];
            cy = cents1[(i*DIM + 1)*16 +: 16];
            if (!is_valid_fp16(cx) || !is_valid_fp16(cy)) begin
                $display("FAIL: Cluster %0d centroid contains invalid FP16 (%h, %h)", i, cx, cy);
                errors = errors + 1;
            end else begin
                $display("  Cluster %0d centroid: (%0.4f, %0.4f) [%h, %h]",
                         i, fp16_to_real(cx), fp16_to_real(cy), cx, cy);
            end
        end

        // Check cluster 2's centroid stayed at initial value (50.0, 50.0) = [5240, 5240]
        cx = cents1[(2*DIM + 0)*16 +: 16];
        cy = cents1[(2*DIM + 1)*16 +: 16];
        if (cx !== 16'h5240 || cy !== 16'h5240) begin
            $display("FAIL: Empty cluster 2 centroid changed from (50,50)! Got (%h, %h)", cx, cy);
            errors = errors + 1;
        end else begin
            $display("  OK – Empty cluster 2 preserved its centroid (50.0, 50.0)");
        end

        // Print labels
        for (i = 0; i < NP; i = i + 1)
            $display("  point[%0d]: label=%0d", i, labels1[i*LW +: LW]);

        if (errors == 0) $display("  Scenario 1: PASS");
        else             $display("  Scenario 1: FAIL (%0d errors)", errors);
        total_errors = total_errors + errors;

        // ──────────────────────────────────────────────────────
        //  Scenario 2: Identical Points
        // ──────────────────────────────────────────────────────
        $display("\n=== Scenario 2: Identical Points (all 5.0, 5.0) ===");
        rst2 = 0;
        @(negedge clk); start2 = 1;
        @(negedge clk); start2 = 0;

        cyc = 0;
        while (!done2 && cyc < 2000) begin @(negedge clk); cyc = cyc + 1; end

        errors = 0;
        if (done2 !== 1'b1 || cyc != EXPECTED_CYCLES) begin
            $display("FAIL: scenario 2 done=%b after %0d cycles, expected %0d", done2, cyc, EXPECTED_CYCLES);
            errors = errors + 1;
        end else begin
            $display("  Completed in %0d cycles (no hang)", cyc);
        end

        for (i = 0; i < K; i = i + 1) begin
            cx = cents2[(i*DIM + 0)*16 +: 16];
            cy = cents2[(i*DIM + 1)*16 +: 16];
            if (!is_valid_fp16(cx) || !is_valid_fp16(cy)) begin
                $display("FAIL: Cluster %0d centroid invalid (%h, %h)", i, cx, cy);
                errors = errors + 1;
            end else begin
                $display("  Cluster %0d centroid: (%0.4f, %0.4f) [%h, %h]",
                         i, fp16_to_real(cx), fp16_to_real(cy), cx, cy);
            end
        end

        // All points should have label 0 (tie-break keeps lowest index)
        for (i = 0; i < NP; i = i + 1) begin
            if (labels2[i*LW +: LW] !== 0) begin
                $display("FAIL: point %0d did not select cluster 0 on a tie", i);
                errors = errors + 1;
            end
        end

        for (i = 0; i < K*DIM; i = i + 1) begin
            if (cents2[i*16 +: 16] !== 16'h4500) begin
                $display("FAIL: identical-point coordinate %0d changed", i);
                errors = errors + 1;
            end
        end

        if (errors == 0) $display("  Scenario 2: PASS");
        else             $display("  Scenario 2: FAIL (%0d errors)", errors);
        total_errors = total_errors + errors;

        // ──────────────────────────────────────────────────────
        //  Scenario 3: Large Values Near 65504
        // ──────────────────────────────────────────────────────
        $display("\n=== Scenario 3: Large Values Near 65504 ===");
        rst3 = 0;
        @(negedge clk); start3 = 1;
        @(negedge clk); start3 = 0;

        cyc = 0;
        while (!done3 && cyc < 2000) begin @(negedge clk); cyc = cyc + 1; end

        errors = 0;
        if (done3 !== 1'b1 || cyc != EXPECTED_CYCLES) begin
            $display("FAIL: scenario 3 done=%b after %0d cycles, expected %0d", done3, cyc, EXPECTED_CYCLES);
            errors = errors + 1;
        end else begin
            $display("  Completed in %0d cycles (no hang)", cyc);
        end

        for (i = 0; i < K; i = i + 1) begin
            cx = cents3[(i*DIM + 0)*16 +: 16];
            cy = cents3[(i*DIM + 1)*16 +: 16];
            if (!is_valid_fp16(cx) || !is_valid_fp16(cy)) begin
                $display("FAIL: Cluster %0d centroid invalid (%h, %h)", i, cx, cy);
                errors = errors + 1;
            end else begin
                $display("  Cluster %0d centroid: (%0.4f, %0.4f) [%h, %h]",
                         i, fp16_to_real(cx), fp16_to_real(cy), cx, cy);
            end
        end

        for (i = 0; i < NP; i = i + 1)
            $display("  point[%0d]: label=%0d", i, labels3[i*LW +: LW]);

        if (errors == 0) $display("  Scenario 3: PASS");
        else             $display("  Scenario 3: FAIL (%0d errors)", errors);
        total_errors = total_errors + errors;

        // ── Final verdict ────────────────────────────────────
        $display("\n=== EDGE-CASE SUMMARY ===");
        $display("Total errors: %0d", total_errors);
        if (total_errors == 0)
            $display("PASS");
        else
            $display("FAIL");

        #20;
        $finish;
    end

endmodule
