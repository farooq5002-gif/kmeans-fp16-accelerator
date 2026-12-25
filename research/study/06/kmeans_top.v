/*
 * kmeans_top.v – Top-Level FP16 K-Means Clustering Accelerator
 *
 * What it does:
 *   Loads 2D FP16 points and initial centroids from .mem files into on-chip
 *   memories, then runs an FSM (LOAD -> ASSIGN -> UPDATE -> CHECK -> DONE)
 *   for ITERATIONS passes.
 *
 *   In ASSIGN, for each point_index (0 .. NUM_POINTS-1):
 *     - Reads the point coordinates from point_mem.
 *     - Feeds the point and all K centroids into `dist_parallel` to compute
 *       all K squared Euclidean distances (d0, d1, d2, ...) in parallel.
 *     - Feeds those distances into `argmin_unit` to find the nearest cluster
 *       label, stores it in label_mem, and accumulates the point into
 *       `accum_update`.
 *
 *   In UPDATE, latches the new centroids computed by `accum_update`
 *   (sum / count per cluster; empty clusters keep their old centroid) and
 *   checks if centroids changed compared to the previous iteration.
 *
 *   In CHECK, if EARLY_STOP=1 and centroids did not change (or if the
 *   maximum ITERATIONS limit is reached), finishes in DONE and reports
 *   `iterations_used`. When EARLY_STOP=0 (default), always runs all
 *   ITERATIONS passes.
 *   When SSE_EN=1, `accum_update` also sums each point's winning squared
 *   distance in Q39.24 fixed-point during ASSIGN and outputs the final pass's
 *   total on `sse`. When SSE_EN=0 (default), `sse` is tied to 0.
 */

module kmeans_top #(
    parameter NUM_POINTS     = 32,
    parameter K              = 3,
    parameter DIM            = 2,
    parameter ITERATIONS     = 5,
    parameter EARLY_STOP     = 0,
    parameter ACC_W = 41 + $clog2(NUM_POINTS),
    parameter SSE_EN         = 0,
    parameter POINTS_FILE    = "data/points.mem",
    parameter CENTROIDS_FILE = "data/init_centroids.mem",
    parameter LABEL_W        = (K > 1) ? $clog2(K) : 1,
    parameter IDX_W          = (NUM_POINTS > 1) ? $clog2(NUM_POINTS) : 1,
    parameter ITER_W         = (ITERATIONS > 1) ? $clog2(ITERATIONS) : 1,
    parameter ITER_CNT_W     = $clog2(ITERATIONS + 1)
)(
    input  wire                              clk,
    input  wire                              rst,
    input  wire                              start,
    output reg                               done,
    output reg  [2:0]                        state,
    output reg  [IDX_W-1:0]                  point_index,
    output wire [15:0]                       d0,
    output wire [15:0]                       d1,
    output wire [15:0]                       d2,
    output wire [LABEL_W-1:0]                label,
    output wire [NUM_POINTS*LABEL_W-1:0]     labels_out,
    output wire [K*DIM*16-1:0]               centroids_out,
    output reg  [ITER_CNT_W-1:0]             iterations_used,
    output wire signed [63:0]                sse
);

    // ── FSM State Encoding ───────────────────────────────────
    localparam [2:0]
        LOAD   = 3'd0,
        ASSIGN = 3'd1,
        UPDATE = 3'd2,
        CHECK  = 3'd3,
        DONE   = 3'd4;

    // ── On-chip Memories ─────────────────────────────────────
    // Points and centroids are stored as 16-bit FP16 words (DIM words per item)
    reg [15:0]        point_mem         [0:NUM_POINTS*DIM-1];
    reg [15:0]        init_centroid_mem [0:K*DIM-1];
    reg [15:0]        centroid_mem      [0:K*DIM-1];
    reg [LABEL_W-1:0] label_mem         [0:NUM_POINTS-1];

    initial begin
        $readmemh(POINTS_FILE, point_mem);
        $readmemh(CENTROIDS_FILE, init_centroid_mem);
    end

    // ── Datapath Wires (clearly named for VCD/GTKWave) ───────
    wire [DIM*16-1:0]   current_point;
    wire [K*DIM*16-1:0] centroid;
    wire [K*DIM*16-1:0] updated_centroids;
    wire [K*16-1:0]     distance;
    wire [15:0]         min_dist;
    wire                accum_clear;
    wire                accum_en;
    wire                will_finish;

    reg  [ITER_W-1:0]   iter_count;
    reg                 centroids_unchanged;
    integer             idx;

    // Pack current point and centroids from memories
    genvar d_idx, k_idx, p_idx;
    generate
        for (d_idx = 0; d_idx < DIM; d_idx = d_idx + 1) begin : gen_pt_pack
            assign current_point[d_idx*16 +: 16] = point_mem[point_index * DIM + d_idx];
        end

        for (k_idx = 0; k_idx < K; k_idx = k_idx + 1) begin : gen_cent_pack
            for (d_idx = 0; d_idx < DIM; d_idx = d_idx + 1) begin : gen_cent_dim
                assign centroid[(k_idx*DIM + d_idx)*16 +: 16] = centroid_mem[k_idx*DIM + d_idx];
            end
        end

        for (p_idx = 0; p_idx < NUM_POINTS; p_idx = p_idx + 1) begin : gen_lbl_out
            assign labels_out[p_idx*LABEL_W +: LABEL_W] = label_mem[p_idx];
        end
    endgenerate

    assign centroids_out = centroid;

    // Individual distance taps for easy GTKWave inspection
    assign d0 = (K > 0) ? distance[0*16 +: 16] : 16'd0;
    assign d1 = (K > 1) ? distance[1*16 +: 16] : 16'd0;
    assign d2 = (K > 2) ? distance[2*16 +: 16] : 16'd0;

    // ── K Parallel Distance Units + Argmin ───────────────────
    dist_parallel #(
        .K   (K),
        .DIM (DIM)
    ) u_dist_parallel (
        .point     (current_point),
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

    // ── Per-Cluster Accumulator & Centroid Update ────────────
    // Clear accumulators in LOAD, and in CHECK only when looping back to ASSIGN
    // (preserve final pass SSE when CHECK transitions to DONE).
    assign will_finish = (EARLY_STOP && centroids_unchanged) || (iter_count == ITERATIONS - 1);
    assign accum_clear = (state == LOAD) || ((state == CHECK) && !will_finish);
    assign accum_en    = (state == ASSIGN);

    accum_update #(
        .NUM_POINTS (NUM_POINTS),
        .K          (K),
        .DIM        (DIM),
        .SSE_EN     (SSE_EN),
        .ACC_W      (ACC_W),
        .LABEL_W    (LABEL_W)
    ) u_accum_update (
        .clk           (clk),
        .rst           (rst),
        .clear         (accum_clear),
        .accum_en      (accum_en),
        .point_in      (current_point),
        .label_in      (label),
        .min_dist_in   (min_dist),
        .old_centroids (centroid),
        .new_centroids (updated_centroids),
        .sse_out       (sse)
    );

    // ── Control FSM ──────────────────────────────────────────
    always @(posedge clk) begin
        if (rst) begin
            state               <= LOAD;
            done                <= 1'b0;
            point_index         <= {IDX_W{1'b0}};
            iter_count          <= {ITER_W{1'b0}};
            iterations_used     <= {ITER_CNT_W{1'b0}};
            centroids_unchanged <= 1'b0;
            for (idx = 0; idx < K*DIM; idx = idx + 1) begin
                centroid_mem[idx] <= init_centroid_mem[idx];
            end
            for (idx = 0; idx < NUM_POINTS; idx = idx + 1) begin
                label_mem[idx] <= {LABEL_W{1'b0}};
            end
        end else begin
            case (state)
                LOAD: begin
                    done                <= 1'b0;
                    point_index         <= {IDX_W{1'b0}};
                    iter_count          <= {ITER_W{1'b0}};
                    iterations_used     <= {ITER_CNT_W{1'b0}};
                    centroids_unchanged <= 1'b0;
                    for (idx = 0; idx < K*DIM; idx = idx + 1) begin
                        centroid_mem[idx] <= init_centroid_mem[idx];
                    end
                    if (start) begin
                        state <= ASSIGN;
                    end
                end

                ASSIGN: begin
                    // Store nearest centroid label for the current point
                    label_mem[point_index] <= label;
                    if (point_index == NUM_POINTS - 1) begin
                        point_index <= {IDX_W{1'b0}};
                        state       <= UPDATE;
                    end else begin
                        point_index <= point_index + 1'b1;
                    end
                end

                UPDATE: begin
                    // Compare new vs old centroids before latching new centroids
                    centroids_unchanged <= (updated_centroids == centroid);
                    for (idx = 0; idx < K*DIM; idx = idx + 1) begin
                        centroid_mem[idx] <= updated_centroids[idx*16 +: 16];
                    end
                    state <= CHECK;
                end

                CHECK: begin
                    // Stop if converged (when EARLY_STOP=1) or max iterations reached
                    if (will_finish) begin
                        iterations_used <= iter_count + 1'b1;
                        done            <= 1'b1;
                        state           <= DONE;
                    end else begin
                        iter_count  <= iter_count + 1'b1;
                        point_index <= {IDX_W{1'b0}};
                        state       <= ASSIGN;
                    end
                end

                DONE: begin
                    done <= 1'b1;
                end

                default: begin
                    state <= LOAD;
                end
            endcase
        end
    end

endmodule
