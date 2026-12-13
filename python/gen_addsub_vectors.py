"""
gen_addsub_vectors.py – Generate ~20,000 FP16 add/subtract test vectors.

Categories covered (both add mode=0 and sub mode=1):
  - General random FP16 pairs (wide exponent range)
  - Large exponent differences (|exp_a - exp_b| >= 4)
  - Subnormals (subnormal operands and pairs near the subnormal threshold)
  - Near-cancellation (close magnitudes, opposite effective signs)
  - Equal / negated operands (a == b, a == -b)

Expected results are computed via struct.pack('<e', ...) / struct.unpack('<e', ...).
Skips Inf/NaN operands and any case whose result overflows to Inf.
Writes data/fp16_addsub_exact.mem with lines: a_hex b_hex mode_hex exp_hex
"""

import os
import random
import struct

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(ROOT, "data", "fp16_addsub_exact.mem")


def bits_to_float(bits):
    return struct.unpack("<e", (bits & 0xFFFF).to_bytes(2, "little"))[0]


def float_to_bits(val):
    try:
        packed = struct.pack("<e", float(val))
    except OverflowError:
        return None
    bits = int.from_bytes(packed, "little")
    if ((bits >> 10) & 0x1F) == 31:
        return None
    return bits


def is_finite_bits(bits):
    return ((bits >> 10) & 0x1F) != 31


def is_subnormal_bits(bits):
    return ((bits >> 10) & 0x1F) == 0 and (bits & 0x3FF) != 0


def make_fp16_bits(sign, exp, man):
    return ((sign & 1) << 15) | ((exp & 0x1F) << 10) | (man & 0x3FF)


def main():
    rng = random.Random(20261213)
    vectors = []

    def try_add_pair(a_bits, b_bits, mode):
        if not (is_finite_bits(a_bits) and is_finite_bits(b_bits)):
            return False
        fa = bits_to_float(a_bits)
        fb = bits_to_float(b_bits)
        res = (fa + fb) if mode == 0 else (fa - fb)
        res_bits = float_to_bits(res)
        if res_bits is None:
            return False
        # Canonicalize -0.0 to +0.0? Keep struct '<e' output directly,
        # note: IEEE 754 +0 == -0 only when both operands -0; normal cancellation gives +0.
        vectors.append((a_bits, b_bits, mode, res_bits))
        return True

    # 1. General random finite FP16 pairs (10,000 vectors)
    while len(vectors) < 10000:
        a = rng.randrange(0, 0x10000)
        b = rng.randrange(0, 0x10000)
        mode = rng.randint(0, 1)
        try_add_pair(a, b, mode)

    # 2. Large exponent differences (4,000 vectors: exp_diff between 3 and 16)
    target = len(vectors) + 4000
    while len(vectors) < target:
        s1, s2 = rng.randint(0, 1), rng.randint(0, 1)
        e_big = rng.randint(6, 28)
        e_small = max(1, e_big - rng.randint(3, 16))
        a = make_fp16_bits(s1, e_big, rng.randrange(0, 1024))
        b = make_fp16_bits(s2, e_small, rng.randrange(0, 1024))
        if rng.randint(0, 1):
            a, b = b, a
        try_add_pair(a, b, rng.randint(0, 1))

    # 3. Subnormals (2,000 vectors: subnormal operands & near-subnormal pairs)
    target = len(vectors) + 2000
    while len(vectors) < target:
        s1, s2 = rng.randint(0, 1), rng.randint(0, 1)
        kind = rng.randint(0, 2)
        if kind == 0:
            # Subnormal + normal
            a = make_fp16_bits(s1, 0, rng.randint(1, 1023))
            b = make_fp16_bits(s2, rng.randint(1, 15), rng.randrange(0, 1024))
        elif kind == 1:
            # Subnormal + subnormal
            a = make_fp16_bits(s1, 0, rng.randint(1, 1023))
            b = make_fp16_bits(s2, 0, rng.randint(1, 1023))
        else:
            # Two small normal numbers that cancel into subnormal range
            e = rng.randint(1, 4)
            m = rng.randrange(0, 1024)
            a = make_fp16_bits(0, e, m)
            b = make_fp16_bits(1, e, m ^ rng.randint(1, 15))
        try_add_pair(a, b, rng.randint(0, 1))

    # 4. Cancellation (2,000 vectors: close magnitudes, opposite effective sign)
    target = len(vectors) + 2000
    while len(vectors) < target:
        s1 = rng.randint(0, 1)
        e1 = rng.randint(2, 29)
        m1 = rng.randrange(0, 1024)
        a = make_fp16_bits(s1, e1, m1)
        mode = rng.randint(0, 1)
        # Choose s2 so effective sign of b is -s1
        s2 = (s1 ^ 1) ^ mode
        e2 = max(1, e1 - rng.randint(0, 1))
        m2 = rng.randrange(0, 1024) if e2 != e1 else ((m1 + rng.randint(-8, 8)) & 0x3FF)
        b = make_fp16_bits(s2, e2, m2)
        try_add_pair(a, b, mode)

    # 5. Equal / negated operands (2,000 vectors)
    target = len(vectors) + 2000
    while len(vectors) < target:
        s1 = rng.randint(0, 1)
        e1 = rng.randint(0, 30)
        m1 = rng.randrange(0, 1024)
        a = make_fp16_bits(s1, e1, m1)
        # Either exact same bits or sign-flipped
        b = a if rng.randint(0, 1) else (a ^ 0x8000)
        try_add_pair(a, b, rng.randint(0, 1))

    norm_cnt = 0
    sub_cnt = 0
    with open(OUT_PATH, "w") as f:
        for a, b, mode, res in vectors:
            is_sub = 1 if (is_subnormal_bits(a) or is_subnormal_bits(b) or is_subnormal_bits(res)) else 0
            if is_sub:
                sub_cnt += 1
            else:
                norm_cnt += 1
            f.write(f"{a:04x} {b:04x} {mode:04x} {res:04x} {is_sub:04x}\n")

    print(f"Wrote {len(vectors)} vectors to {OUT_PATH} (NORMAL={norm_cnt}, SUBNORMAL={sub_cnt})")


if __name__ == "__main__":
    main()
