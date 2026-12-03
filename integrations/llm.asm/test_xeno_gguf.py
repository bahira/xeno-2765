"""BF16 GGUF + XENO XNF2 containers in the llm.asm native loader (CPU only, byte-exact).

Usage: python3 test_xeno_gguf.py <test_gguf_loader exe> <xenofs_pack exe>

Differential oracles (no re-implementation of the loader in Python):
  1. BF16 GGUF  vs  the same model stored as F32 (values = the BF16 values widened):
     the native GPU weight images must be byte-identical (upstream F32 path = reference).
  2. XNF2(BF16 GGUF)  vs  BF16 GGUF: identical images, identical planned size, and the
     'u' mode must return the original file bytes.
  3. Raw odd-sized BF16 blob (shift=1 container, partial last block, v7 exceptions): 'u' round-trip.
  4. Corrupted containers are rejected (exit code 1), never crash.
"""
import array
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_gguf_loader import metadata, string, u32, u64  # upstream fixture helpers
from xeno_fixtures import bf16_words, gauss_values

BF16, F32 = 30, 0


def model(arch, dim=512, hidden=1536, heads=4, kv_heads=2, seed=1):
    """Return {name: (shape, bf16_words)} for a 1-layer model plus metadata."""
    rnd = random.Random(seed)
    md = metadata(arch, dim, hidden, 1, heads, kv_heads)
    if arch == "qwen3":
        md["qwen3.attention.key_length"] = u32(4) + u32(128)
    qdim, kdim = heads * 128, kv_heads * 128
    tensors = []

    def vec(name, k):
        tensors.append((name, [k], bf16_words(gauss_values(k, rnd, 0.1, mean=1.0))))

    def mat(name, k, n, outliers=0.002):
        vals = gauss_values(k * n, rnd, 0.02, outliers=outliers, zero_rows=(1, n - 2), cols=k)
        tensors.append((name, [k, n], bf16_words(vals)))

    mat("token_embd.weight", dim, 256)
    vec("blk.0.attn_norm.weight", dim)
    if arch == "qwen3":
        vec("blk.0.attn_q_norm.weight", 128)
        vec("blk.0.attn_k_norm.weight", 128)
    vec("blk.0.ffn_norm.weight", dim)
    for suffix, k, n in (("attn_q", dim, qdim), ("attn_k", dim, kdim), ("attn_v", dim, kdim),
                         ("attn_output", qdim, dim), ("ffn_gate", dim, hidden),
                         ("ffn_up", dim, hidden), ("ffn_down", hidden, dim)):
        mat(f"blk.0.{suffix}.weight", k, n)
    vec("output_norm.weight", dim)
    if arch != "qwen3":
        mat("output.weight", dim, 256)
    return md, tensors


def gguf(md, tensors, typ):
    header = b"GGUF" + u32(3) + u64(len(tensors)) + u64(len(md))
    header += b"".join(string(k) + v for k, v in reversed(md.items()))
    data = bytearray()
    for name, shape, words in reversed(tensors):
        data.extend(bytes(-len(data) % 64))
        header += (string(name) + u32(len(shape)) + b"".join(map(u64, shape))
                   + u32(typ) + u64(len(data)))
        if typ == BF16:
            data.extend(array.array("H", words).tobytes())
        else:  # F32 holding exactly the BF16 values
            data.extend(array.array("I", (w << 16 for w in words)).tobytes())
    return header + bytes(-len(header) % 64) + data


def run(exe, path, mode, check=True):
    p = subprocess.run([exe, str(path), mode], capture_output=True)
    if check and p.returncode != 0:
        raise AssertionError(f"{path.name} mode {mode}: exit {p.returncode}")
    return p


def main(exe, packer):
    passed = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for arch in ("qwen3", "llama"):  # tied + q/k-norms ; untied + q/k row reorder
            md, tensors = model(arch)
            p16, p32, px = tmp / f"{arch}.bf16.gguf", tmp / f"{arch}.f32.gguf", tmp / f"{arch}.bf16.gguf.xnf2"
            p16.write_bytes(gguf(md, tensors, BF16))
            p32.write_bytes(gguf(md, tensors, F32))
            out = subprocess.check_output([packer, str(p16), str(px), "-v7"], text=True).strip()
            ratio = px.stat().st_size / p16.stat().st_size
            sizes = {run(exe, p, "s").stdout for p in (p16, p32, px)}
            assert len(sizes) == 1, (arch, "planned weight sizes differ")
            planned = struct.unpack("<Q", sizes.pop())[0]
            passed += 1
            for direct in ("0", "1"):
                img32 = run(exe, p32, direct).stdout
                img16 = run(exe, p16, direct).stdout
                imgx = run(exe, px, direct).stdout
                assert len(img32) == planned, (arch, direct, len(img32), planned)
                assert img16 == img32, (arch, direct, "BF16 image != F32 image",
                                        next(i for i, (a, b) in enumerate(zip(img16, img32)) if a != b))
                assert imgx == img16, (arch, direct, "XNF2 image != BF16 image")
                passed += 2
            assert run(exe, px, "u").stdout == p16.read_bytes(), (arch, "unwrap != original GGUF")
            passed += 1
            print(f"{arch}: BF16 == F32 and XNF2 == BF16 (direct 0/1), {len(img16)} B image; "
                  f"container {px.stat().st_size} B = {100 * ratio:.1f}% of {p16.stat().st_size} B")

        # odd-sized raw blob: shift=1, partial last block, exceptions
        rnd = random.Random(9)
        blob = b"\xa5" + array.array("H", bf16_words(gauss_values(2_300_001, rnd, 0.02, outliers=0.02))).tobytes()
        raw, rawx = tmp / "raw.bin", tmp / "raw.bin.xnf2"
        raw.write_bytes(blob)
        subprocess.check_output([packer, str(raw), str(rawx), "-v7"])
        x = rawx.read_bytes()
        assert x[5] == 1, "expected a shift=1 container"
        assert run(exe, rawx, "u").stdout == blob
        passed += 1
        print(f"raw odd blob: shift=1 round-trip OK ({len(blob)} B, {struct.unpack_from('<Q', x, 16)[0]} blocks)")

        # corruption: must exit 1 (no crash, no garbage weights)
        nblk = struct.unpack_from("<Q", x, 16)[0]
        o0 = struct.unpack_from("<Q", x, 24)[0]

        def put(at, fmt, v):
            b = bytearray(x)
            struct.pack_into(fmt, b, at, v)
            return bytes(b)
        bad = {"truncated": x[:-1], "version": put(4, "<B", 9), "odd orig-shift": put(8, "<Q", len(blob) + 1),
               "nblk+1": put(16, "<Q", nblk + 1), "offset past EOF": put(24, "<Q", len(x) + 1),
               "n_exc": put(o0 + 16, "<I", 0xFFFFFFFF), "exception index": put(o0 + 24604, "<H", 0xFFFF)}
        for name, blobx in bad.items():
            rawx.write_bytes(blobx)
            rc = run(exe, rawx, "u", check=False).returncode
            assert rc == 1, (name, rc)
            passed += 1
        print(f"{len(bad)} corrupted containers rejected (exit 1)")
    print(f"{passed} XENO/BF16 checks passed")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
