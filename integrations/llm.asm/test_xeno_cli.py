"""llm-asm CLI (inspect / vram-plan / run) on XENO XNF2 containers.

Usage: python3 test_xeno_cli.py <llm-asm exe> <xenofs_pack exe>

The CLI decodes only the leading 64 MiB of an XNF2 container (GGUF header + tensor
directory); weights stay compressed until the backend loads them.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_gguf_loader import string, u32, u64  # noqa: E402  (upstream helpers)
from test_xeno_gguf import BF16, gguf, model  # noqa: E402


def cli(exe, *args):
    return subprocess.run([exe, *map(str, args)], capture_output=True, text=True)


def main(exe, packer):
    passed = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for arch in ("qwen3", "llama"):
            md, tensors = model(arch)
            g, x = tmp / f"{arch}.gguf", tmp / f"{arch}.xnf2"
            g.write_bytes(gguf(md, tensors, BF16))
            subprocess.check_output([packer, str(g), str(x), "-v7"])
            for args in (("inspect",), ("vram-plan", "--context", "4096"),
                         ("vram-plan", "--context", "32768", "--cards", "12,24", "--reserve-mib", "768")):
                a, b = cli(exe, args[0], g, *args[1:]), cli(exe, args[0], x, *args[1:])
                assert a.returncode == 0 and b.returncode == 0, (arch, args, a.stderr, b.stderr)
                assert a.stdout == b.stdout, (arch, args, "output differs")
                passed += 1
            assert "weight_layout=phase07-native" in cli(exe, "vram-plan", x).stdout, "BF16 native plan"
            r = cli(exe, "run", x, "--backend", "/bin/echo", "--", "--prompt", "hi")
            assert r.returncode == 0 and r.stdout.split()[:2] == ["-m", str(x)], r.stdout
            passed += 2
        print("inspect / vram-plan identical on GGUF and XNF2 (qwen3, llama); run forwards the container")

        # corrupted container: clean error, no crash
        bad = tmp / "bad.xnf2"
        bad.write_bytes(x.read_bytes()[:40])
        r = cli(exe, "inspect", bad)
        assert r.returncode == 1 and "invalid GGUF" in r.stderr, (r.returncode, r.stderr)
        passed += 1

        # header larger than the decoded prefix: clean gguf_error (documented limit), GGUF itself fine
        md, tensors = model("qwen3")
        md["unused.blob"] = u32(8) + string(b"a" * (66 << 20))
        g, x = tmp / "hugehdr.gguf", tmp / "hugehdr.xnf2"
        g.write_bytes(gguf(md, tensors, BF16))
        subprocess.check_output([packer, str(g), str(x), "-v7"])
        assert cli(exe, "inspect", g).returncode == 0
        r = cli(exe, "inspect", x)
        assert r.returncode == 1 and "invalid GGUF" in r.stderr, (r.returncode, r.stderr)
        passed += 1
        print("corrupted container and >64 MiB header rejected cleanly (exit 1)")
    print(f"{passed} XENO CLI checks passed")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
