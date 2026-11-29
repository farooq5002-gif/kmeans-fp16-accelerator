/*
 * dist_unit.v – FP16 Squared Euclidean Distance Unit & Parallel Distance Bank
 *
 * What it does:
 *   Computes the squared Euclidean distance between one point and one centroid
 *   in FP16 (no square root):
 *       d2 = (p[0] - c[0])^2 + (p[1] - c[1])^2 + ... + (p[DIM-1] - c[DIM-1])^2
 *   For 2D points (DIM=2): d2 = (x - cx)^2 + (y - cy)^2.
 *
 *   Also provides `dist_parallel`, which instantiates K copies of `dist_unit`
 *   in parallel using a Verilog `generate` loop so all K centroid distances
 *   are computed at the same time.
 *
 * How `dist_unit` works (combinational):
 *   For each dimension d = 0 .. DIM-1:
 *     1. Subtract: diff = point[d] - centroid[d]  (using fp16_addsub, mode=1)
 *     2. Square:   sq   = diff * diff             (using fp16_mul)
 *   Then sum all squared differences with fp16_addsub (mode=0).
 */

module dist_unit #(
    parameter DIM = 2   // Number of coordinates per point (2 for 2D)
)(
    input  wire [DIM*16-1:0] point,     // Packed FP16 point coordinates {y, x}
    input  wire [DIM*16-1:0] centroid,  // Packed FP16 centroid coordinates {cy, cx}
    output wire [15:0]       distance   // FP16 squared Euclidean distance d2
);

    // Per-dimension squared differences and running sum
    wire [15:0] sq_diff [0:DIM-1];
    wire [15:0] sum_chain [0:DIM-1];

    genvar d;
    generate
        for (d = 0; d < DIM; d = d + 1) begin : gen_dim
            wire [15:0] p_coord = point[d*16 +: 16];
            wire [15:0] c_coord = centroid[d*16 +: 16];
            wire [15:0] diff;

            // Step 1: diff = p_coord - c_coord
            fp16_addsub u_sub (
                .a      (p_coord),
                .b      (c_coord),
                .mode   (1'b1),
                .result (diff)
            );

            // Step 2: sq_diff = diff * diff
            fp16_mul u_sq (
                .a      (diff),
                .b      (diff),
                .result (sq_diff[d])
            );

            // Step 3: Accumulate squared differences across dimensions
            if (d == 0) begin : gen_sum_first
                assign sum_chain[0] = sq_diff[0];
            end else begin : gen_sum_rest
                fp16_addsub u_add (
                    .a      (sum_chain[d-1]),
                    .b      (sq_diff[d]),
                    .mode   (1'b0),
                    .result (sum_chain[d])
                );
            end
        end
    endgenerate

    assign distance = sum_chain[DIM-1];

endmodule


/*
 * dist_parallel – K Parallel Distance Units
 *
 * What it does:
 *   Instantiates K copies of `dist_unit` using a `generate` block so that
 *   the squared distance from one point to all K centroids is calculated in
 *   parallel during the same clock cycle window.
 */
module dist_parallel #(
    parameter K   = 3,  // Number of clusters
    parameter DIM = 2   // Number of dimensions
)(
    input  wire [DIM*16-1:0]   point,      // One point: DIM x FP16
    input  wire [K*DIM*16-1:0] centroids,  // All K centroids packed
    output wire [K*16-1:0]     distances   // K packed FP16 squared distances
);

    genvar k;
    generate
        for (k = 0; k < K; k = k + 1) begin : gen_k_dist
            dist_unit #(
                .DIM(DIM)
            ) u_dist (
                .point    (point),
                .centroid (centroids[k*DIM*16 +: DIM*16]),
                .distance (distances[k*16 +: 16])
            );
        end
    endgenerate

endmodule
