"""Copy new Qwen4 shards out of qwen4-work before the --publish uploader deletes them.

Watches for model-000XX-of-00033.safetensors appearing, copies each to
qwen4-work/robustness-sample-XX.safetensors, stops after --count shards or --timeout.
"""
import argparse
import shutil
import time
from pathlib import Path

WORK = Path(__file__).resolve().parent.parent / "qwen4-work"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-shard", type=int, default=18)
    ap.add_argument("--count", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=2400)
    args = ap.parse_args()

    got, t0 = 0, time.time()
    seen = set()
    while got < args.count and time.time() - t0 < args.timeout:
        for p in WORK.glob("model-*-of-00033.safetensors"):
            n = int(p.name.split("-")[1])
            if n < args.from_shard or n in seen:
                continue
            seen.add(n)
            # wait for size to stabilize (download finished, packer reading)
            last = -1
            while time.time() - t0 < args.timeout:
                sz = p.stat().st_size if p.exists() else -1
                if sz > 0 and sz == last:
                    break
                last = sz
                time.sleep(3)
            if not p.exists():
                continue
            dst = WORK / f"robustness-sample-{n:02d}.safetensors"
            shutil.copyfile(p, dst)
            if dst.stat().st_size != p.stat().st_size:
                raise RuntimeError(f"copy size mismatch for {p.name}")
            got += 1
            print(f"collected shard {n}: {dst.name} ({p.stat().st_size/1e9:.2f} GB)", flush=True)
            if got >= args.count:
                break
        time.sleep(2)
    print(f"watcher done: {got} shards collected", flush=True)


if __name__ == "__main__":
    main()
