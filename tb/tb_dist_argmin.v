/*
 * tb_dist_argmin.v – Self-checking testbench for dist_parallel + argmin_unit
 *
 * What it does:
 *   Tests 3 parallel FP16 distance units (via `dist_parallel`) feeding
 *   into `argmin_unit` on 10 hand-picked 2D points against 3 centroids:
 *     Centroid 0 = ( 2.0,  2.0)
 *     Centroid 1 = (20.0, 20.0)
 *     Centroid 2 = ( 2.0, 20.0)
 *   Checks all K=3 distances (within 1 ULP) and the nearest centroid label
 *   (exact match). Prints PASS or FAIL and dumps tb_dist_argmin.vcd.
 */

`timescale 1ns / 1ps

module tb_dist_argmin;

    parameter K   = 3;
    parameter DIM = 2;
    parameter LABEL_W = 2;

    // ── Signals (clearly named for GTKWave) ──────────────────
    reg  [DIM*16-1:0]   point;
    reg  [K*DIM*16-1:0] centroid;   // Packed K centroids
    wire [K*16-1:0]     distance;   // Packed K squared distances
    wire [LABEL_W-1:0]  label;      // Nearest cluster label
    wire [15:0]         min_dist;

    // Unpacked views for easy GTKWave viewing
    wire [15:0] point_x    = point[15:0];
    wire [15:0] point_y    = point[31:16];
    wire [15:0] distance_0 = distance[15:0];
    wire [15:0] distance_1 = distance[31:16];
    wire [15:0] distance_2 = distance[47:32];

    // ── Instantiate K parallel distance units + argmin ───────
    dist_parallel #(
        .K   (K),
        .DIM (DIM)
    ) u_dist_parallel (
        .point     (point),
        .centroids (centroid),
        .distances (distance)
    );

    argmin_unit #(
        .K       (K),
        .LABEL_W (LABEL_W)
    ) u_argmin (
        .distances (distance),
        .min_idx   (label),
        .min_dist  (min_dist)
    );

    // ── Test storage (10 hand-picked points) ─────────────────
    reg [15:0]        test_px    [0:9];
    reg [15:0]        test_py    [0:9];
    reg [15:0]        exp_d0     [0:9];
    reg [15:0]        exp_d1     [0:9];
    reg [15:0]        exp_d2     [0:9];
    reg [LABEL_W-1:0] exp_label  [0:9];

    integer i, errors;

    // ULP difference helper
    function integer ulp_diff;
        input [15:0] val_a, val_b;
        reg signed [16:0] ia, ib;
        begin
            ia = val_a[15] ? -$signed({1'b0, val_a[14:0]}) : $signed({1'b0, val_a[14:0]});
            ib = val_b[15] ? -$signed({1'b0, val_b[14:0]}) : $signed({1'b0, val_b[14:0]});
            ulp_diff = (ia > ib) ? (ia - ib) : (ib - ia);
        end
    endfunction

    initial begin
        $dumpfile("tb_dist_argmin.vcd");
        $dumpvars(0, tb_dist_argmin);

        // Set 3 centroids: {cy, cx} per centroid
        // C0=(2.0, 2.0)   = {4000, 4000}
        // C1=(20.0, 20.0) = {4d00, 4d00}
        // C2=(2.0, 20.0)  = {4d00, 4000}
        centroid[0*32 +: 32] = {16'h4000, 16'h4000};
        centroid[1*32 +: 32] = {16'h4d00, 16'h4d00};
        centroid[2*32 +: 32] = {16'h4d00, 16'h4000};

        // 10 hand-picked points and golden FP16 expected results
        // 0: (2.0, 2.0) -> exact C0
        test_px[0]=16'h4000; test_py[0]=16'h4000; exp_d0[0]=16'h0000; exp_d1[0]=16'h6110; exp_d2[0]=16'h5d10; exp_label[0]=2'd0;
        // 1: (20.0, 20.0) -> exact C1
        test_px[1]=16'h4d00; test_py[1]=16'h4d00; exp_d0[1]=16'h6110; exp_d1[1]=16'h0000; exp_d2[1]=16'h5d10; exp_label[1]=2'd1;
        // 2: (2.0, 20.0) -> exact C2
        test_px[2]=16'h4000; test_py[2]=16'h4d00; exp_d0[2]=16'h5d10; exp_d1[2]=16'h5d10; exp_d2[2]=16'h0000; exp_label[2]=2'd2;
        // 3: (3.0, 1.5) -> near C0
        test_px[3]=16'h4200; test_py[3]=16'h3e00; exp_d0[3]=16'h3d00; exp_d1[3]=16'h60ee; exp_d2[3]=16'h5d5d; exp_label[3]=2'd0;
        // 4: (18.5, 21.0) -> near C1
        test_px[4]=16'h4ca0; test_py[4]=16'h4d40; exp_d0[4]=16'h60f2; exp_d1[4]=16'h4280; exp_d2[4]=16'h5c45; exp_label[4]=2'd1;
        // 5: (1.5, 19.5) -> near C2
        test_px[5]=16'h3e00; test_py[5]=16'h4ce0; exp_d0[5]=16'h5cca; exp_d1[5]=16'h5d5a; exp_d2[5]=16'h3800; exp_label[5]=2'd2;
        // 6: (-1.0, -1.0) -> negative coords, nearest C0
        test_px[6]=16'hbc00; test_py[6]=16'hbc00; exp_d0[6]=16'h4c80; exp_d1[6]=16'h62e4; exp_d2[6]=16'h5f08; exp_label[6]=2'd0;
        // 7: (2.0, 11.0) -> equidistant between C0 and C2 (tie keeps 0)
        test_px[7]=16'h4000; test_py[7]=16'h4980; exp_d0[7]=16'h5510; exp_d1[7]=16'h5e54; exp_d2[7]=16'h5510; exp_label[7]=2'd0;
        // 8: (100.0, 100.0) -> large coords, nearest C1
        test_px[8]=16'h5640; test_py[8]=16'h5640; exp_d0[8]=16'h74b0; exp_d1[8]=16'h7240; exp_d2[8]=16'h73d0; exp_label[8]=2'd1;
        // 9: (15.0, 5.0) -> asymmetric coords, nearest C0
        test_px[9]=16'h4b80; test_py[9]=16'h4500; exp_d0[9]=16'h5990; exp_d1[9]=16'h5bd0; exp_d2[9]=16'h5e28; exp_label[9]=2'd0;

        errors = 0;
        $display("=== Distance & Argmin Tests (10 Hand-Picked Points) ===");

        for (i = 0; i < 10; i = i + 1) begin
            point = {test_py[i], test_px[i]};
            #10;

            if (ulp_diff(distance_0, exp_d0[i]) > 1 ||
                ulp_diff(distance_1, exp_d1[i]) > 1 ||
                ulp_diff(distance_2, exp_d2[i]) > 1 ||
                label !== exp_label[i]) begin
                $display("FAIL pt[%0d]: (%h,%h) d=(%h,%h,%h) exp_d=(%h,%h,%h) label=%0d exp=%0d",
                         i, test_px[i], test_py[i],
                         distance_0, distance_1, distance_2,
                         exp_d0[i], exp_d1[i], exp_d2[i],
                         label, exp_label[i]);
                errors = errors + 1;
            end else begin
                $display("ok   pt[%0d]: (%h,%h) d=(%h,%h,%h) label=%0d",
                         i, test_px[i], test_py[i],
                         distance_0, distance_1, distance_2, label);
            end
        end

        $display("\n=== SUMMARY ===");
        $display("Total points: 10, Errors: %0d", errors);
        if (errors == 0)
            $display("PASS");
        else
            $display("FAIL");

        $finish;
    end

endmodule
