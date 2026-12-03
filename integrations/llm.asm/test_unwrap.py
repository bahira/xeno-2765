"""xeno_unwrap.asm through its C harness: geometry, limit mode, corruption, fuzz.

Usage: python3 test_unwrap.py <test_unwrap exe> <xenofs_pack exe> [fuzz iterations]
"""
import array
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from xeno_fixtures import bf16_words, gauss_values  # noqa: E402


def main(harness, packer, fuzz=600):
    passed = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        def rc(container, original, limit=0):
            return subprocess.run([harness, str(container), str(original), str(limit)],
                                  capture_output=True).returncode

        # geometries: exact block multiple, partial last block, shift=1, one word past a block, exceptions
        cases = {"exact": (2_097_152, 0, 0.0), "partial": (2_200_001, 0, 0.0), "shift1": (2_200_001, 1, 0.0),
                 "block+1word": (2_129_921, 0, 0.0), "shift1+1word": (2_113_537, 1, 0.0),
                 "exceptions": (2_400_000, 1, 0.03)}
        files = {}
        for name, (nwords, lead, outl) in cases.items():
            rnd = random.Random(nwords + lead)
            blob = (b"\x5a" if lead else b"") + array.array(
                "H", bf16_words(gauss_values(nwords, rnd, 0.02, outliers=outl))).tobytes()
            raw, x = tmp / f"{name}.bin", tmp / f"{name}.xnf2"
            raw.write_bytes(blob)
            subprocess.check_output([packer, str(raw), str(x), "-v7"])
            assert x.read_bytes()[5] == lead, (name, "unexpected shift")
            files[name] = (raw, x)
            for limit in (0, 1, 2, 32767, 32768, 32769, 65537, 1_000_000, len(blob) - 1, 1 << 40):
                assert rc(x, raw, limit) == 0, (name, limit)
                passed += 1
        assert rc(files["exact"][0], files["exact"][0], 100) == 0  # pass-through
        passed += 1
        print(f"{len(cases)} geometries x 10 limits bit-exact, pass-through OK")

        # targeted corruption -> rejected
        raw, x = files["exceptions"]
        src = x.read_bytes()
        nblk = struct.unpack_from("<Q", src, 16)[0]
        offs = [struct.unpack_from("<Q", src, 24 + 8 * b)[0] for b in range(nblk)]
        o0 = offs[0]
        nexc = struct.unpack_from("<I", src, o0 + 16)[0]
        assert nexc > 0, "fixture must contain v7 exceptions"

        def put(at, fmt, v):
            b = bytearray(src)
            struct.pack_into(fmt, b, at, v)
            return bytes(b)
        targeted = {
            "truncated header": src[:20], "truncated tail": src[:-1], "version": put(4, "<B", 3),
            "shift 2": put(5, "<B", 2), "odd orig-shift": put(8, "<Q", struct.unpack_from("<Q", src, 8)[0] + 1),
            "huge orig": put(8, "<Q", 1 << 63), "nblk 0": put(16, "<Q", 0), "huge nblk": put(16, "<Q", 1 << 61),
            "nblk+1": put(16, "<Q", nblk + 1), "offset past EOF": put(24, "<Q", len(src) + 5),
            "offset inside table": put(24, "<Q", 8), "offset -1": put(24, "<Q", (1 << 64) - 1),
            "exc_off": put(o0 + 20, "<I", 100), "n_exc huge": put(o0 + 16, "<I", 0xFFFFFFFF),
            "n_exc+1": put(o0 + 16, "<I", nexc + 1), "total huge": put(o0 + 24, "<I", 0xFFFFFFF0),
            "exception idx 65535": put(o0 + 24604, "<H", 0xFFFF),
            "exception idx 16384": put(o0 + 24604, "<H", 16384),
        }
        m = tmp / "m.xnf2"
        for name, blob in targeted.items():
            m.write_bytes(blob)
            assert rc(m, raw) == 1, name
            passed += 1
        print(f"{len(targeted)} targeted corruptions rejected")

        # random mutations: never crash (XNF2 has no checksum: payload bit flips decode to other values)
        r = random.Random(1)
        hot = list(range(24 + 8 * nblk + 1)) + [o + i for o in offs[:4] for i in range(28)] \
            + [o0 + 24604 + i for i in range(60)]
        seen = {0: 0, 1: 0, 2: 0}
        for _ in range(fuzz):
            b = bytearray(src)
            for _ in range(r.randint(1, 4)):
                b[r.choice(hot) if r.random() < 0.7 else r.randrange(len(b))] = r.randrange(256)
            if r.random() < 0.1:
                b = b[:r.randrange(len(b))]
            m.write_bytes(bytes(b))
            code = rc(m, raw)
            assert code in seen, f"crash (exit {code})"
            seen[code] += 1
        passed += 1
        print(f"fuzz {fuzz}: {seen[1]} rejected, {seen[2]} decoded with altered payload, 0 crashes")
    print(f"{passed} xeno_unwrap checks passed")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 600)
