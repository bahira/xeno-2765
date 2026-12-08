# gen_u4k_test.py - deterministic BF16 test file for `xeno r` (issue #12).
# Three regions matching the Unified-4K paper distributions:
#   dense gaussian N(0,0.02) | Adam v (squared, >=0) | ReLU 50% zeros
# Each region: 32 tiles of 4096 weights -> 393216 weights = 768 KiB.
# Usage: python gen_u4k_test.py [out.bf16]
import struct, math, random, sys

random.seed(0x9988776655443322)

def bf16(f):
    u = struct.unpack('<I', struct.pack('<f', f))[0]
    u += 0x7FFF + ((u >> 16) & 1)
    return u >> 16

def gauss():
    u1 = (random.getrandbits(53) + 0.5) / 9007199254740992.0
    u2 = (random.getrandbits(53) + 0.5) / 9007199254740992.0
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

TILE, REG = 4096, 32
out = []
for region in range(3):
    for t in range(REG):
        for i in range(TILE):
            if region == 0:      v = gauss() * 0.02
            elif region == 1:    g = gauss() * 0.02; v = g * g + 1e-8
            else:                a = gauss() * 0.5; v = a if a > 0 else 0.0
            out.append(bf16(v))

path = sys.argv[1] if len(sys.argv) > 1 else 'u4k_test.bf16'
with open(path, 'wb') as f:
    f.write(struct.pack('<%dH' % len(out), *out))
print('%s: %d weights (%d bytes), %d tiles' % (path, len(out), len(out) * 2, len(out) // TILE))
