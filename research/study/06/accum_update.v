/*
 * accum_update.v – Per-Cluster Accumulator and Centroid Update Unit
 *
 * What it does:
 *   Accumulates point coordinates per cluster in a wide signed fixed-point
 *   format (ACC_W signed bits with 24 fractional bits) to avoid FP16
 *   summation precision loss, counts how many points belong to each cluster,
 *   and computes updated FP16 centroids by multiplying each sum by 1/count.
 *   If a cluster has zero assigned points, it keeps its previous centroid.
 *
 * How it works:
 *   1. Clear: When `clear` is high, all sums and counts reset to 0.
 *   2. Accumulate: During ASSIGN, when `accum_en` is high, each incoming
 *      FP16 coordinate of `point_in` is converted to Q39.24 and added to the
 *      sum for cluster `label_in`, and `count[label_in]` is incremented.
 *   3. Update: Combinationally divides each cluster sum by its count using
 *      a precomputed Q1.24 reciprocal lookup table (`recip_lut[count]`),
 *      then converts the Q39.24 average back to FP16 (round-to-nearest-even).
 *      If `count[k] == 0`, outputs `old_centroids` for cluster `k`.
 *   4. SSE (when SSE_EN=1): Accumulates the winning squared distance
 *      `min_dist_in` in Q39.24 into `sse_out` during ASSIGN; resets on clear.
 */

module accum_update #(
    parameter NUM_POINTS = 32,
    parameter K          = 3,
    parameter DIM        = 2,
    parameter ACC_W = 41 + $clog2(NUM_POINTS), // 24 fractional bits, sign and 16 integer bits plus growth
    parameter SSE_EN     = 0,
    parameter LABEL_W    = (K > 1) ? $clog2(K) : 1,
    parameter CNT_W      = $clog2(NUM_POINTS + 1)
)(
    input  wire                     clk,
    input  wire                     rst,
    input  wire                     clear,          // Reset sums & counts for next iteration
    input  wire                     accum_en,       // Enable accumulation for current point
    input  wire [DIM*16-1:0]        point_in,       // Current FP16 point coordinates
    input  wire [LABEL_W-1:0]       label_in,       // Assigned cluster for current point
    input  wire [15:0]              min_dist_in,    // Winning squared distance for SSE
    input  wire [K*DIM*16-1:0]      old_centroids,  // Previous centroids (kept if empty)
    output reg  [K*DIM*16-1:0]      new_centroids,  // Updated FP16 centroids
    output wire signed [63:0]       sse_out         // Q39.24 sum of squared errors (0 if SSE_EN=0)
);

    // ── Per-cluster accumulators & SSE (Q39.24 signed fixed-point) ──
    reg signed [ACC_W-1:0] sum_mem   [0:K*DIM-1];
    reg [CNT_W-1:0]   count_mem [0:K-1];
    reg signed [63:0] sse_acc;

    assign sse_out = SSE_EN ? sse_acc : 64'sd0;

    // ── Reciprocal LUT: recip_lut[c] = round(2^24 / c) in Q1.24 ──
    reg [24:0] recip_lut [1:NUM_POINTS];
    integer lut_i;
    initial begin
        for (lut_i = 1; lut_i <= NUM_POINTS; lut_i = lut_i + 1) begin
            recip_lut[lut_i] = ((32'd1 << 24) + (lut_i >> 1)) / lut_i;
        end
    end

    // ── Convert FP16 -> Q39.24 signed fixed-point ────────────
    // Value = (-1)^sign * (1 + man/2^10) * 2^(exp - 15)
    // Scaled by 2^24: full_man * 2^(exp - 1)
    function signed [63:0] fp16_to_q24;
        input [15:0] fp;
        reg        sign;
        reg [4:0]  exp;
        reg [9:0]  man;
        reg [63:0] mag;
        begin
            sign = fp[15];
            exp  = fp[14:10];
            man  = fp[9:0];
            if (exp == 5'd0) begin
                fp16_to_q24 = 64'sd0;
            end else begin
                mag = ({53'd0, 1'b1, man}) << (exp - 5'd1);
                fp16_to_q24 = sign ? -$signed(mag) : $signed(mag);
            end
        end
    endfunction

    // ── Convert Q39.24 signed fixed-point -> FP16 (round-to-nearest-even) ──
    function [15:0] q24_to_fp16;
        input signed [63:0] q_val;
        reg        sign;
        reg [63:0] mag;
        reg [62:0] mag_norm;
        integer    msb;
        integer    b;
        reg        found;
        reg signed [7:0] exp_val;
        reg [11:0] man_rounded;
        reg        round_bit;
        reg        sticky;
        begin
            if (q_val == 64'sd0) begin
                q24_to_fp16 = 16'h0000;
            end else begin
                sign = q_val[63];
                mag  = sign ? -$signed(q_val) : q_val;

                // Priority encoder: find index of highest set bit (0..62)
                msb   = 0;
                found = 1'b0;
                for (b = 62; b >= 0; b = b - 1) begin
                    if (!found && mag[b]) begin
                        msb   = b;
                        found = 1'b1;
                    end
                end

                // Unbiased exp = msb - 24; biased exp = msb - 24 + 15 = msb - 9
                exp_val = msb - 9;

                // Align leading 1 to bit 62
                mag_norm = mag[62:0] << (62 - msb);

                // Extract 11-bit mantissa (hidden + 10 frac) and round bits
                man_rounded = {1'b0, mag_norm[62:52]};
                round_bit   = mag_norm[51];
                sticky      = |mag_norm[50:0];

                if (round_bit && (sticky || man_rounded[0])) begin
                    man_rounded = man_rounded + 12'd1;
                    if (man_rounded[11]) begin
                        man_rounded = man_rounded >> 1;
                        exp_val     = exp_val + 8'sd1;
                    end
                end

                if (exp_val <= 8'sd0) begin
                    q24_to_fp16 = 16'h0000;
                end else if (exp_val >= 8'sd31) begin
                    q24_to_fp16 = {sign, 5'd30, 10'h3FF};
                end else begin
                    q24_to_fp16 = {sign, exp_val[4:0], man_rounded[9:0]};
                end
            end
        end
    endfunction

    // ── Sequential Accumulation ──────────────────────────────
    integer idx, d_i;

    always @(posedge clk) begin
        if (rst || clear) begin
            for (idx = 0; idx < K*DIM; idx = idx + 1) begin
                sum_mem[idx] <= {ACC_W{1'b0}};
            end
            for (idx = 0; idx < K; idx = idx + 1) begin
                count_mem[idx] <= {CNT_W{1'b0}};
            end
            sse_acc <= 64'sd0;
        end else if (accum_en) begin
            for (d_i = 0; d_i < DIM; d_i = d_i + 1) begin
                sum_mem[label_in * DIM + d_i] <= sum_mem[label_in * DIM + d_i] +
                                                 fp16_to_q24(point_in[d_i*16 +: 16]);
            end
            count_mem[label_in] <= count_mem[label_in] + 1'b1;
            if (SSE_EN) begin
                sse_acc <= sse_acc + fp16_to_q24(min_dist_in);
            end
        end
    end

    // ── Combinational Mean Computation (sum * 1/count) ───────
    integer k_u, d_u;
    reg signed [ACC_W+24:0] prod;
    reg signed [63:0] avg_q;

    always @(*) begin
        prod = 0;
        avg_q = 0;
        for (k_u = 0; k_u < K; k_u = k_u + 1) begin
            for (d_u = 0; d_u < DIM; d_u = d_u + 1) begin
                if (count_mem[k_u] == 0) begin
                    // Empty cluster keeps its existing centroid
                    new_centroids[(k_u*DIM + d_u)*16 +: 16] =
                        old_centroids[(k_u*DIM + d_u)*16 +: 16];
                end else begin
                    // Multiply Q39.24 sum by Q1.24 reciprocal (1/count)
                    prod  = sum_mem[k_u*DIM + d_u] * $signed({1'b0, recip_lut[count_mem[k_u]]});
                    avg_q = prod >>> 24;
                    new_centroids[(k_u*DIM + d_u)*16 +: 16] = q24_to_fp16(avg_q);
                end
            end
        end
    end

endmodule
