/*
 * fp16_mul.v – FP16 Multiplier
 *
 * What it does:
 *   Takes two 16-bit IEEE 754 half-precision numbers and outputs their product.
 *
 * How it works (combinational):
 *   1. Extract sign, exponent, and mantissa from both inputs.
 *   2. Result sign = XOR of input signs (positive * negative = negative).
 *   3. Result exponent = exp_a + exp_b - 15 (bias adjustment).
 *   4. Multiply the 11-bit mantissas (1 hidden + 10 fraction) to get a 22-bit product.
 *   5. Normalize: if the product's MSB (bit 21) is set, shift right by 1 and increment exponent.
 *   6. Round to nearest even using the lower bits.
 *   7. Pack into 16-bit FP16 output.
 *
 * Special cases: if either input is zero, output is zero.
 * No subnormals, NaN, or Inf.
 */

module fp16_mul (
    input  wire [15:0] a,       // FP16 operand A
    input  wire [15:0] b,       // FP16 operand B
    output reg  [15:0] result   // FP16 product
);

    // ── Extract fields ───────────────────────────────────────
    wire        sign_a = a[15];
    wire [4:0]  exp_a  = a[14:10];
    wire [9:0]  man_a  = a[9:0];

    wire        sign_b = b[15];
    wire [4:0]  exp_b  = b[14:10];
    wire [9:0]  man_b  = b[9:0];

    // Result sign: XOR of input signs
    wire result_sign = sign_a ^ sign_b;

    // Full mantissas with hidden bit (11 bits each)
    wire [10:0] full_man_a = (exp_a != 0) ? {1'b1, man_a} : 11'd0;
    wire [10:0] full_man_b = (exp_b != 0) ? {1'b1, man_b} : 11'd0;

    // ── Multiply ─────────────────────────────────────────────
    wire [21:0] man_product = full_man_a * full_man_b;  // 22 bits

    // ── Exponent calculation ─────────────────────────────────
    // Biased: exp_a + exp_b - 15
    // Use signed to handle underflow
    reg signed [6:0] exp_sum;
    reg [4:0]  result_exp;
    reg [21:0] man_shifted;
    reg        round_bit;
    reg        sticky;
    reg [11:0] man_rounded;  // 12 bits to catch carry out of 11-bit mantissa

    always @(*) begin
        // Check for zero inputs
        if (exp_a == 0 || exp_b == 0) begin
            result = {result_sign, 15'd0};
        end else begin
            exp_sum = {2'b0, exp_a} + {2'b0, exp_b} - 7'd15;

            // Normalize: check if bit 21 is set (product in [2,4) range)
            if (man_product[21]) begin
                // Product is in [2, 4): use bits [21:11] as mantissa+hidden
                // bit 21 = hidden, bits 20:11 = mantissa, bit 10 = round, 9:0 = sticky
                man_shifted = man_product;
                exp_sum = exp_sum + 1;
            end else begin
                // Product is in [1, 2): use bits [20:10] as mantissa+hidden
                // Shift left by 1 so bit 21 becomes the hidden bit
                man_shifted = man_product << 1;
            end

            // Round to nearest even
            // After normalization: man_shifted[21] is hidden bit,
            // [20:11] are the 10 mantissa bits we keep,
            // [10] is round bit, [9:0] is sticky region
            round_bit   = man_shifted[10];
            sticky      = |man_shifted[9:0];
            man_rounded = {1'b0, man_shifted[21:11]};

            if (round_bit && (sticky || man_rounded[0])) begin
                man_rounded = man_rounded + 12'd1;
                // Check for carry into bit 11 (1.1111111111 -> 10.0000000000)
                if (man_rounded[11]) begin
                    man_rounded = man_rounded >> 1;
                    exp_sum = exp_sum + 1;
                end
            end

            // Check exponent bounds
            if (exp_sum <= 0) begin
                // Underflow: return zero (no subnormals)
                result = 16'h0000;
            end else if (exp_sum >= 31) begin
                // Overflow: saturate to max FP16 value
                result = {result_sign, 5'd30, 10'h3FF};
            end else begin
                result_exp = exp_sum[4:0];
                result = {result_sign, result_exp, man_rounded[9:0]};
            end
        end
    end

endmodule
