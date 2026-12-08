# gen_u4k_modes.py - BF16 file that forces each Unified-4K router mode.
# Cost model: est_v6 = (H_e+H_s)*512+128; cost_top7 = 5648+4*exc7;
#             cost_v7 = 6168+4*exc15. v6 wins unless H_e+H_s is high AND
# exceptions are few. Regions (uniform sign+mantissa via LCG, H_s ~ 8 bits):
#   7 distinct exponents  -> top7 (exc7=0,  est_v6+256 ~ 5917 > 5648)
#   14 distinct exponents -> v7   (exc15=0, est_v6+256 ~ 6362 > 6168)
#   256 distinct exponents-> v6   (est_v6 ~ 8704 << cost_top7 ~ 21580)
# Usage: python gen_u4k_modes.py [out.bf16]
import struct, sys

TILE = 4096
REG = 16
out = []
state = 0x12345678
for region, n_exp in enumerate([7, 14, 256]):
    for t in range(REG):
        for i in range(TILE):
            state = (state * 1103515245 + 12345) & 0x7FFFFFFF
            sign = (state >> 16) & 1
            mant = (state >> 7) & 0x7F
            exp = i % n_exp                  # distinct exponents, uniform
            out.append((exp << 7) | (sign << 15) | mant)

path = sys.argv[1] if len(sys.argv) > 1 else 'u4k_modes.bf16'
with open(path, 'wb') as f:
    f.write(struct.pack('<%dH' % len(out), *out))
print('%s: %d weights (%d bytes), %d tiles' % (path, len(out), len(out) * 2, len(out) // TILE))
