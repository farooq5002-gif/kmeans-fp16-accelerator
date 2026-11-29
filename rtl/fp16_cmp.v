/*
 * fp16_cmp.v – FP16 Comparator
 *
 * What it does:
 *   Compares two FP16 numbers and outputs three flags: less-than, equal, greater-than.
 *
 * How it works (combinational):
 *   1. Handle zero specially: +0 and -0 are equal.
 *   2. If signs differ, the negative number is smaller (unless both are zero).
 *   3. If signs are the same and both positive, compare exponent then mantissa.
 *   4. If signs are the same and both negative, the comparison is reversed.
 *
 * No subnormals, NaN, or Inf.
 */

module fp16_cmp (
    input  wire [15:0] a,       // FP16 operand A
    input  wire [15:0] b,       // FP16 operand B
    output reg         lt,      // 1 if a < b
    output reg         eq,      // 1 if a == b
    output reg         gt       // 1 if a > b
);

    wire        sign_a = a[15];
    wire [4:0]  exp_a  = a[14:10];
    wire [9:0]  man_a  = a[9:0];

    wire        sign_b = b[15];
    wire [4:0]  exp_b  = b[14:10];
    wire [9:0]  man_b  = b[9:0];

    // Check if a value is zero (exponent and mantissa both zero)
    wire a_is_zero = (exp_a == 0) && (man_a == 0);
    wire b_is_zero = (exp_b == 0) && (man_b == 0);

    // Magnitude comparison (exponent, then mantissa)
    wire a_mag_gt_b = (exp_a > exp_b) || (exp_a == exp_b && man_a > man_b);
    wire a_mag_lt_b = (exp_b > exp_a) || (exp_a == exp_b && man_b > man_a);
    wire a_mag_eq_b = (exp_a == exp_b) && (man_a == man_b);

    always @(*) begin
        // Default
        lt = 0;
        eq = 0;
        gt = 0;

        if (a_is_zero && b_is_zero) begin
            // +0 == -0
            eq = 1;
        end else if (a_is_zero) begin
            // a is 0: a < b if b is positive, a > b if b is negative
            if (sign_b) gt = 1; else lt = 1;
        end else if (b_is_zero) begin
            // b is 0: a > 0 if a is positive, a < 0 if a is negative
            if (sign_a) lt = 1; else gt = 1;
        end else if (sign_a != sign_b) begin
            // Different signs: negative < positive
            if (sign_a) lt = 1; else gt = 1;
        end else begin
            // Same sign
            if (a_mag_eq_b) begin
                eq = 1;
            end else if (sign_a == 0) begin
                // Both positive: larger magnitude = larger value
                if (a_mag_gt_b) gt = 1; else lt = 1;
            end else begin
                // Both negative: larger magnitude = smaller value
                if (a_mag_gt_b) lt = 1; else gt = 1;
            end
        end
    end

endmodule
