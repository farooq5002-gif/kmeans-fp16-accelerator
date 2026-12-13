/*
 * tb_addsub_exact.v – Exact (0-ULP) 20,000-vector testbench for fp16_addsub
 *
 * What it does:
 *   Reads 20,000 vectors (a, b, mode, expected, is_subnormal) from
 *   data/fp16_addsub_exact.mem and feeds them to `fp16_addsub`.
 *   Each vector is classified as:
 *     - NORMAL:    both operands normal or zero, and exact IEEE result normal or zero.
 *                  Requires an exact 0-ULP match; any mismatch causes FAIL.
 *     - SUBNORMAL: any operand or exact IEEE result is subnormal.
 *                  Only counted and reported ("known limitation: subnormals flushed to zero");
 *                  does not cause FAIL.
 */

`timescale 1ns / 1ps

module tb_addsub_exact;

    localparam NUM_VECS = 20000;

    reg  [15:0] a, b;
    reg         mode;
    wire [15:0] result;

    fp16_addsub u_dut (
        .a      (a),
        .b      (b),
        .mode   (mode),
        .result (result)
    );

    reg [15:0] vecs [0:NUM_VECS*5-1];

    integer i, diff;
    integer norm_count, norm_errors;
    integer sub_count, sub_diff;
    reg [15:0] exp_res;
    reg        is_sub_flag, is_sub_calc;

    function integer ulp_diff;
        input [15:0] val_a, val_b;
        reg signed [16:0] ia, ib;
        begin
            // Treat +0 and -0 as 0 ULP apart
            if (val_a[14:0] == 15'd0 && val_b[14:0] == 15'd0) begin
                ulp_diff = 0;
            end else begin
                ia = val_a[15] ? -$signed({1'b0, val_a[14:0]}) : $signed({1'b0, val_a[14:0]});
                ib = val_b[15] ? -$signed({1'b0, val_b[14:0]}) : $signed({1'b0, val_b[14:0]});
                ulp_diff = (ia > ib) ? (ia - ib) : (ib - ia);
            end
        end
    endfunction

    initial begin
        $readmemh("data/fp16_addsub_exact.mem", vecs);
        norm_count  = 0;
        norm_errors = 0;
        sub_count   = 0;
        sub_diff    = 0;

        for (i = 0; i < NUM_VECS; i = i + 1) begin
            a           = vecs[i*5 + 0];
            b           = vecs[i*5 + 1];
            mode        = vecs[i*5 + 2][0];
            exp_res     = vecs[i*5 + 3];
            is_sub_flag = vecs[i*5 + 4][0];
            #1;

            is_sub_calc = (a[14:10] == 5'd0 && a[9:0] != 10'd0) ||
                          (b[14:10] == 5'd0 && b[9:0] != 10'd0) ||
                          (exp_res[14:10] == 5'd0 && exp_res[9:0] != 10'd0);

            diff = ulp_diff(result, exp_res);

            if (is_sub_flag || is_sub_calc) begin
                sub_count = sub_count + 1;
                if (diff != 0)
                    sub_diff = sub_diff + 1;
            end else begin
                norm_count = norm_count + 1;
                if (diff != 0) begin
                    if (norm_errors < 5) begin
                        $display("NORMAL MISMATCH [%0d]: a=%h b=%h mode=%b got=%h exp=%h ulp_diff=%0d",
                                 i, a, b, mode, result, exp_res, diff);
                    end
                    norm_errors = norm_errors + 1;
                end
            end
        end

        $display("Total vectors:       %0d", NUM_VECS);
        $display("NORMAL count:        %0d", norm_count);
        $display("NORMAL mismatches:   %0d", norm_errors);
        $display("SUBNORMAL count:     %0d", sub_count);
        $display("SUBNORMAL differing: %0d (known limitation: subnormals flushed to zero)", sub_diff);

        if (norm_errors == 0)
            $display("PASS");
        else
            $display("FAIL");
        $finish;
    end

endmodule
