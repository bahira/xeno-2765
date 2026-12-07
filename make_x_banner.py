"""Render the X (Twitter) header banner: 1500x500 PNG, XENO // SPEAR branding."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(r"C:\Users\Yuri\Documents\papersclean\bahira\docs\assets\x-banner.png")
FONTS = Path(r"C:\Windows\Fonts")

W, H = 1500, 500
BG = np.array([8, 14, 26], np.float32)
TEAL = np.array([105, 225, 208], np.float32)
TEXT = (238, 245, 250)
SOFT = (200, 219, 232)
MUTED = (142, 167, 187)

img = np.tile(BG, (H, W, 1))
yy, xx = np.mgrid[0:H, 0:W]
d = np.sqrt((xx - 1150.0) ** 2 + (yy + 80.0) ** 2)
a = (np.clip(1 - d / 950.0, 0, 1) ** 2 * 0.32)[..., None]
img = img * (1 - a) + TEAL * a
im = Image.fromarray(img.astype(np.uint8))
draw = ImageDraw.Draw(im)

f_kick = ImageFont.truetype(str(FONTS / "segoeuib.ttf"), 20)
f_brand = ImageFont.truetype(str(FONTS / "segoeuib.ttf"), 92)
f_tag = ImageFont.truetype(str(FONTS / "georgiai.ttf"), 34)
f_url = ImageFont.truetype(str(FONTS / "segoeui.ttf"), 22)

draw.text((96, 92), "APPLIED AI & SYSTEMS ENGINEERING", font=f_kick, fill=tuple(int(c) for c in TEAL))

x, y = 96, 150
for seg, col in (("XENO", TEXT), (" // ", tuple(int(c) for c in TEAL)), ("SPEAR", TEXT)):
    draw.text((x, y), seg, font=f_brand, fill=col)
    x += draw.textlength(seg, font=f_brand)

draw.text((96, 292), "Exact structure over iteration and guesswork.", font=f_tag, fill=SOFT)

url = "bahira.github.io/bahira"
draw.text((W - 96 - draw.textlength(url, font=f_url), H - 74), url, font=f_url, fill=MUTED)

im.save(OUT, "PNG")
im2 = Image.open(OUT)
assert im2.size == (1500, 500) and im2.format == "PNG", im2.size
print(f"wrote {OUT} ({OUT.stat().st_size} bytes, {im2.size})")
