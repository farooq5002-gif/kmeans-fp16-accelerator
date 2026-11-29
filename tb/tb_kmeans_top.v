/*
 * tb_kmeans_top.v – Self-checking testbench for kmeans_top
 *
 * What it does:
 *   Instantiates `kmeans_top` with NUM_POINTS=32, K=3, DIM=2, ITERATIONS=5.
 *   Pulses reset and start, waits for `done`, and compares all 32 stored
 *   labels against `data/expected_labels.mem`.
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

    // Expected labels memory
    reg [LABEL_W-1:0] expected_labels [0:NUM_POINTS-1];

    integer i, errors, cycles;
    reg [LABEL_W-1:0] got_lbl;

    // 10 ns clock (100 MHz)
    initial clk = 1'b0;
    always #5 clk = ~clk;

    initial begin
        $dumpfile("tb_kmeans_top.vcd");
        $dumpvars(0, tb_kmeans_top);

        $readmemh("data/expected_labels.mem", expected_labels);

        // Reset sequence
        rst   = 1'b1;
        start = 1'b0;
        @(posedge clk);
        @(posedge clk);
        rst = 1'b0;

        // Start accelerator
        @(posedge clk);
        start = 1'b1;
        @(posedge clk);
        start = 1'b0;

        // Wait for done with timeout guard
        cycles = 0;
        while (!done && cycles < 5000) begin
            @(posedge clk);
            cycles = cycles + 1;
        end

        if (!done) begin
            $display("FAIL: Timed out waiting for done after %0d cycles!", cycles);
            $finish;
        end

        $display("=== K-Means Top Simulation Completed in %0d cycles ===", cycles);

        // Verify all NUM_POINTS labels against expected_labels.mem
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

        $display("\n=== SUMMARY ===");
        $display("Total points: %0d, Errors: %0d", NUM_POINTS, errors);
        if (errors == 0)
            $display("PASS");
        else
            $display("FAIL");

        #20;
        $finish;
    end

endmodule
