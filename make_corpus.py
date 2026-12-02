import os, struct, math, random, sys
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus")
os.makedirs(out, exist_ok=True)
LIB = r"C:\Python310\lib"

def w(name, b):
    open(os.path.join(out, name), "wb").write(b)
    print(f"{name:22s} {len(b):7d} B")

# 1. int32 telemetry, 8000 B
random.seed(1)
w("telemetry.bin", b"".join(struct.pack("<i", int(1000 + 50*math.sin(i*0.05) + random.randint(0, 6))) for i in range(2000)))

# 2. float32 3D trajectory, 12000 B
w("trajectory.f32", b"".join(struct.pack("<f", 1.5*math.sin(i*0.02) + 0.3*math.cos(i*0.007)) for i in range(3000)))

# 3. JSON logs, 11090 B
line = b'{"ts":1712345,"sensor":"temp","value":23.5,"ok":true}\n'
b = (line * 300)[:11090]
w("logs.json", b)

# 4. real Python source (argparse), 10000 B
src = open(os.path.join(LIB, "argparse.py"), "rb").read()
w("argparse.py", src[:10000])

# 5. stdlib text/code, 12000 B
src2 = open(os.path.join(LIB, "json", "decoder.py"), "rb").read()
w("stdlib_text.txt", src2[:12000])

# 6. DNA, 8000 B
random.seed(2)
w("dna.txt", bytes(random.choice(b"ACGT") for _ in range(8000)))

# 7. smooth RGB 64x64, 12288 B
px = bytearray()
for y in range(64):
    for x in range(64):
        px += bytes((int(128+60*math.sin(x*0.1)) & 255,
                     int(120+50*math.cos(y*0.08)) & 255,
                     int(100+40*math.sin((x+y)*0.05)) & 255))
w("image.rgb", bytes(px))

tot = sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out))
print("TOTAL", tot)
