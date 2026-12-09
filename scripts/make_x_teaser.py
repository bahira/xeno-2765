"""Render the X teaser image: Qwen4 shard 1, 3.84 GB BF16 -> 2.54 GB XENO .xnt."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(r"C:\Users\Yuri\Documents\XENO-2765\qwen4-teaser.png")
FONTS = Path(r"C:\Windows\Fonts")

W, H = 1600, 900
BG = np.array([8, 14, 26], np.float32)
TEAL = np.array([105, 225, 208], np.float32)
WHITE = (238, 245, 250)
SOFT = (200, 219, 232)
MUTED = (142, 167, 187)
PANEL = (14, 26, 43)

img = np.tile(BG, (H, W, 1))
yy, xx = np.mgrid[0:H, 0:W]
d = np.sqrt((xx - 1250.0) ** 2 + (yy + 100.0) ** 2)
a = (np.clip(1 - d / 1100.0, 0, 1) ** 2 * 0.30)[..., None]
img = img * (1 - a) + TEAL * a
im = Image.fromarray(img.astype(np.uint8))
draw = ImageDraw.Draw(im)

f_kick = ImageFont.truetype(str(FONTS / "segoeuib.ttf"), 26)
f_title = ImageFont.truetype(str(FONTS / "segoeuib.ttf"), 62)
f_sub = ImageFont.truetype(str(FONTS / "georgiai.ttf"), 30)
f_file = ImageFont.truetype(str(FONTS / "consola.ttf"), 24)
f_lab = ImageFont.truetype(str(FONTS / "segoeuib.ttf"), 26)
f_val = ImageFont.truetype(str(FONTS / "segoeuib.ttf"), 40)
f_foot = ImageFont.truetype(str(FONTS / "segoeui.ttf"), 24)

X = 120
draw.text((X, 90), "QWEN4-35B-A3B  \u00d7  XENO", font=f_kick, fill=tuple(int(c) for c in TEAL))
draw.text((X, 140), "Lossless, tensor by tensor.", font=f_title, fill=WHITE)
draw.text((X, 230), "Per-tensor BF16 compression, verified bit-exact after unpack.", font=f_sub, fill=SOFT)

# panel
px, py, pw, ph = X, 330, W - 2 * X, 380
draw.rounded_rectangle((px, py, px + pw, py + ph), radius=18, fill=PANEL, outline=(31, 52, 80), width=2)
draw.text((px + 40, py + 34), "model-00001-of-00033.safetensors", font=f_file, fill=MUTED)

bar_x0, bar_max = px + 40, pw - 320
rows = [
    ("BF16 safetensors", "3.84 GB", 1.00, (70, 92, 116)),
    ("XENO .xnt", "2.54 GB  (66.20%)", 0.6620, tuple(int(c) for c in TEAL)),
]
for i, (lab, val, frac, col) in enumerate(rows):
    y = py + 100 + i * 130
    draw.text((bar_x0, y), lab, font=f_lab, fill=SOFT)
    draw.text((bar_x0 + bar_max + 30, y - 10), val, font=f_val, fill=WHITE)
    draw.rounded_rectangle((bar_x0, y + 44, bar_x0 + bar_max, y + 64), radius=10, fill=(24, 38, 58))
    draw.rounded_rectangle((bar_x0, y + 44, bar_x0 + bar_max * frac, y + 64), radius=10, fill=col)

draw.text((X, 760), "617 tensors  \u00b7  sha256-verified bit-exact  \u00b7  0 mismatches", font=f_foot, fill=SOFT)
url = "huggingface.co/ichibanm/Qwen4-35B-A3B-XENO"
draw.text((W - X - draw.textlength(url, font=f_foot), 820), url, font=f_foot, fill=MUTED)

im.save(OUT, "PNG")
chk = Image.open(OUT)
assert chk.size == (1600, 900) and chk.format == "PNG", chk.size
print(f"wrote {OUT} ({OUT.stat().st_size} bytes, {chk.size})")
