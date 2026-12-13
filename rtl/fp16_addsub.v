/*
 * fp16_addsub.v – FP16 Adder / Subtractor
 *
 * What it does:
 *   Takes two 16-bit IEEE 754 half-precision numbers (a, b) and a mode bit.
 *   When mode=0, computes a + b.  When mode=1, computes a - b (by flipping b's sign).
 *
 * How it works (combinational, no clock needed):
 *   1. Extract sign, exponent (5 bits), and mantissa (10 bits) from each input.
 *   2. If mode=1 (subtract), flip the sign of b.
 *   3. Align mantissas: shift the smaller-exponent number right so both have
 *      the same exponent.  We use 14-bit mantissas (1 hidden + 10 mantissa +
 *      3 guard/round/sticky bits) and OR any shifted-out bits into the sticky bit.
 *   4. Add or subtract the aligned mantissas depending on the signs.
 *   5. Normalize: shift the result left or right (preserving sticky on right shift).
 *   6. Round to nearest even using the guard, round, and sticky bits.
 *   7. Pack sign, exponent, and 10-bit mantissa into the 16-bit output.
 *
 * Special cases: zero inputs, zero result, exponent overflow (saturate to max).
 * No subnormals, NaN, or Inf handling.
 */

module fp16_addsub (
    input  wire [15:0] a,       // FP16 operand A
    input  wire [15:0] b,       // FP16 operand B
    input  wire        mode,    // 0 = add, 1 = subtract
    output reg  [15:0] result   // FP16 result
);

    // ── Extract fields ───────────────────────────────────────
    wire        sign_a = a[15];
    wire [4:0]  exp_a  = a[14:10];
    wire [9:0]  man_a  = a[9:0];

    wire        sign_b_raw = b[15];
    wire [4:0]  exp_b  = b[14:10];
    wire [9:0]  man_b  = b[9:0];

    // If subtract mode, flip sign of B
    wire sign_b = sign_b_raw ^ mode;

    // Hidden bit: if exponent is nonzero, there's an implicit leading 1
    // 14-bit mantissa: {hidden, 10-bit frac, guard, round, sticky}
    wire [13:0] full_man_a = (exp_a != 0) ? {1'b1, man_a, 3'b000} : 14'd0;
    wire [13:0] full_man_b = (exp_b != 0) ? {1'b1, man_b, 3'b000} : 14'd0;

    // ── Align exponents ──────────────────────────────────────
    reg [4:0]  exp_big, exp_diff;
    reg [13:0] man_big, man_small;
    reg        sign_big, sign_small;
    reg [13:0] man_small_shifted;
    reg        sticky_align;

    // ── Add / subtract mantissas ─────────────────────────────
    reg [14:0] man_sum;    // 15 bits to catch carry
    reg        result_sign;

    // ── Normalize and round ──────────────────────────────────
    reg [5:0]  result_exp;
    reg [13:0] man_norm;
    integer    i;

    always @(*) begin
        // ── Step 1: Determine which operand has the larger exponent ──
        if (exp_a >= exp_b) begin
            exp_big    = exp_a;
            exp_diff   = exp_a - exp_b;
            man_big    = full_man_a;
            man_small  = full_man_b;
            sign_big   = sign_a;
            sign_small = sign_b;
        end else begin
            exp_big    = exp_b;
            exp_diff   = exp_b - exp_a;
            man_big    = full_man_b;
            man_small  = full_man_a;
            sign_big   = sign_b;
            sign_small = sign_a;
        end

        // ── Step 2: Shift smaller mantissa right to align, keeping sticky bit ──
        if (exp_diff > 14) begin
            man_small_shifted = 14'd0;
            sticky_align      = |man_small;
        end else begin
            man_small_shifted = man_small >> exp_diff;
            if (exp_diff == 0)
                sticky_align = 1'b0;
            else
                sticky_align = |(man_small & ((14'd1 << exp_diff) - 14'd1));
        end
        man_small_shifted[0] = man_small_shifted[0] | sticky_align;

        // ── Step 3: Add or subtract ──
        if (sign_big == sign_small) begin
            // Same sign: add magnitudes
            man_sum     = {1'b0, man_big} + {1'b0, man_small_shifted};
            result_sign = sign_big;
        end else begin
            // Different signs: subtract magnitudes
            if (man_big >= man_small_shifted) begin
                man_sum     = {1'b0, man_big} - {1'b0, man_small_shifted};
                result_sign = sign_big;
            end else begin
                man_sum     = {1'b0, man_small_shifted} - {1'b0, man_big};
                result_sign = sign_small;
            end
        end

        // ── Step 4: Normalize ──
        result_exp = exp_big;

        if (man_sum == 0) begin
            // Result is zero
            result = 16'h0000;
        end else begin
            // Check for carry (overflow into bit 14)
            if (man_sum[14]) begin
                man_norm   = {man_sum[14:2], man_sum[1] | man_sum[0]};
                result_exp = result_exp + 1;
            end else begin
                man_norm = man_sum[13:0];
            end

            // Shift left to normalize (leading 1 at bit 13)
            if (man_norm != 0) begin
                for (i = 0; i < 14; i = i + 1) begin
                    if (man_norm[13] == 0 && result_exp > 1) begin
                        man_norm   = man_norm << 1;
                        result_exp = result_exp - 1;
                    end
                end
            end

            // ── Step 5: Round to nearest even ──
            // man_norm[13] = hidden 1, [12:3] = 10-bit frac,
            // [2] = guard, [1] = round, [0] = sticky
            if (man_norm[2] && (man_norm[1] || man_norm[0] || man_norm[3])) begin
                // Round up
                if (man_norm[13:3] == 11'h7FF) begin
                    // Mantissa overflow from rounding
                    result_exp = result_exp + 1;
                    man_norm   = 14'b1_00_0000_0000_000;
                end else begin
                    man_norm[13:3] = man_norm[13:3] + 1;
                end
            end

            // ── Step 6: Check exponent overflow ──
            if (result_exp >= 6'd31) begin
                // Overflow: saturate to max FP16 (65504)
                result = {result_sign, 5'd30, 10'h3FF};
            end else if (result_exp == 6'd0 || man_norm[13] == 0) begin
                // Underflow to zero (no subnormals)
                result = 16'h0000;
            end else begin
                result = {result_sign, result_exp[4:0], man_norm[12:3]};
            end
        end
    end

endmodule
