#!/usr/bin/env python3
"""extract_gltf_anim.py - dump every float32 animation-sampler output of a GLB to a raw .f32 file.
Usage: python extract_gltf_anim.py CesiumMan.glb CesiumMan.anim.f32
"""
import json
import struct
import sys

src, dst = sys.argv[1], sys.argv[2]
data = open(src, "rb").read()
magic, ver, length = struct.unpack_from("<III", data, 0)
assert magic == 0x46546C67, "not a GLB"
off, chunks = 12, {}
while off < length:
    clen, ctype = struct.unpack_from("<II", data, off)
    off += 8
    chunks[ctype] = data[off:off + clen]
    off += clen
gltf = json.loads(chunks[0x4E4F534A])
binc = chunks[0x004E4942]
accs, views = gltf.get("accessors", []), gltf.get("bufferViews", [])
comps = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
out, tracks = [], []
for anim in gltf.get("animations", []):
    for s in anim["samplers"]:
        acc = accs[s["output"]]
        if acc["componentType"] != 5126:  # float32 only
            continue
        bv = views[acc["bufferView"]]
        start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        n = acc["count"] * comps[acc["type"]]
        out.extend(struct.unpack_from("<%df" % n, binc, start))
        tracks.append(n)
open(dst, "wb").write(struct.pack("<%df" % len(out), *out))
open(dst.replace(".f32", ".idx"), "wb").write(struct.pack("<%dI" % len(tracks), *tracks))
print(f"{len(out)} floats ({len(out)*4} B) from {len(tracks)} animation channels -> {dst} (+ .idx)")
