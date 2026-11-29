/*
 * argmin_unit.v – Nearest-Centroid Selector (Argmin)
 *
 * What it does:
 *   Compares K FP16 squared distances and outputs the index (label) of the
 *   smallest distance, along with the smallest distance value itself.
 *
 * How it works (combinational):
 *   Uses a chain of (K - 1) FP16 comparators (`fp16_cmp`) generated via a
 *   `generate` loop.  Starts with cluster 0 as the running minimum, then for
 *   each cluster k = 1 .. K-1 checks if distance[k] < running_min.
 *   On a tie (equal distances), the lower cluster index is kept, matching
 *   the Python golden model.
 */

module argmin_unit #(
    parameter K       = 3,                  // Number of clusters
    parameter LABEL_W = (K > 1) ? $clog2(K) : 1  // Bits needed for cluster index
)(
    input  wire [K*16-1:0]     distances,   // K packed FP16 squared distances
    output wire [LABEL_W-1:0]  min_idx,     // Index of smallest distance (label)
    output wire [15:0]         min_dist     // Smallest distance value
);

    wire [15:0]        best_dist [0:K-1];
    wire [LABEL_W-1:0] best_idx  [0:K-1];

    // Start with cluster 0 as initial best
    assign best_dist[0] = distances[15:0];
    assign best_idx[0]  = {LABEL_W{1'b0}};

    genvar k;
    generate
        for (k = 1; k < K; k = k + 1) begin : gen_cmp
            wire [15:0] cand_dist = distances[k*16 +: 16];
            wire        is_smaller;

            fp16_cmp u_cmp (
                .a  (cand_dist),
                .b  (best_dist[k-1]),
                .lt (is_smaller),
                .eq (),
                .gt ()
            );

            assign best_dist[k] = is_smaller ? cand_dist     : best_dist[k-1];
            assign best_idx[k]  = is_smaller ? k[LABEL_W-1:0] : best_idx[k-1];
        end
    endgenerate

    assign min_idx  = best_idx[K-1];
    assign min_dist = best_dist[K-1];

endmodule
