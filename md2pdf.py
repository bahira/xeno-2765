"""Render a Markdown file to PDF without a LaTeX/pandoc toolchain.

Markdown -> styled HTML (python-markdown, math protected and rendered as
MathML via latex2mathml) -> PDF (Edge headless print-to-pdf).
Usage: python md2pdf.py papers/XPv4.md [papers/XPv4.pdf]
"""
import html
import os
import re
import subprocess
import sys
import tempfile

import markdown
from latex2mathml.converter import convert as latex_to_mathml

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: Georgia, 'Times New Roman', serif; font-size: 10.5pt; line-height: 1.45;
       color: #1a1a1a; max-width: 100%; }
h1 { font-size: 19pt; border-bottom: 2px solid #333; padding-bottom: 4px; }
h2 { font-size: 14.5pt; margin-top: 1.3em; border-bottom: 1px solid #bbb; padding-bottom: 2px; }
h3 { font-size: 12pt; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 9pt;
       background: #f3f3f3; padding: 0 3px; border-radius: 2px; }
pre { background: #f6f6f6; border: 1px solid #ddd; padding: 8px; overflow-x: hidden;
      white-space: pre-wrap; word-wrap: break-word; page-break-inside: avoid; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; margin: 0.8em 0; font-size: 9pt; page-break-inside: avoid; }
th, td { border: 1px solid #bbb; padding: 3px 7px; text-align: left; }
th { background: #eee; }
blockquote { border-left: 3px solid #999; margin-left: 0; padding-left: 12px; color: #444; }
a { color: #0645ad; }
img { max-width: 100%; }
ul, ol { margin: 0.4em 0; }
.math-display { text-align: center; margin: 0.6em 0; overflow-x: auto; font-size: 88%; }
"""


def render_math(latex, display):
    try:
        mml = latex_to_mathml(latex)
    except Exception:
        mml = "<code>" + html.escape(latex) + "</code>"
    return f"<div class='math-display'>{mml}</div>" if display else mml


def protect_math(text):
    """Replace code spans and $...$ / $$...$$ by tokens so markdown cannot
    mangle them (a `$` inside `code` would otherwise shift math pairing)."""
    spans = []

    def keep(rendered):
        spans.append(rendered)
        return f"XMATH{len(spans) - 1}TOKEN"

    text = re.sub(r"`([^`]+)`", lambda m: keep("<code>" + html.escape(m.group(1)) + "</code>"), text)
    text = re.sub(r"\$\$(.+?)\$\$", lambda m: keep(render_math(m.group(1).strip(), True)),
                  text, flags=re.S)
    text = re.sub(r"\$(.+?)\$", lambda m: keep(render_math(m.group(1).strip(), False)), text)
    return text, spans


def restore_math(html_text, spans):
    for i, s in enumerate(spans):
        html_text = html_text.replace(f"XMATH{i}TOKEN", s)
    return html_text


def main():
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(src)[0] + ".pdf"
    text = open(src, encoding="utf-8", errors="ignore").read()
    text, spans = protect_math(text)
    body = markdown.markdown(text, extensions=["tables", "fenced_code",
                                               "sane_lists", "md_in_html"])
    body = restore_math(body, spans)
    page = (f"<!doctype html><html><head><meta charset='utf-8'>"
            f"<title>{os.path.basename(src)}</title><style>{CSS}</style></head>"
            f"<body>{body}</body></html>")
    tmp = tempfile.NamedTemporaryFile("w", suffix=".html", delete=False,
                                     encoding="utf-8", dir=tempfile.gettempdir())
    tmp.write(page)
    tmp.close()
    dst_abs = os.path.abspath(dst)
    profile = tempfile.mkdtemp(prefix="edge-pdf-")
    r = subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-first-run",
                        f"--user-data-dir={profile}",
                        "--no-pdf-header-footer",
                        f"--print-to-pdf={dst_abs}",
                        "file:///" + tmp.name.replace("\\", "/")],
                       capture_output=True, text=True, timeout=180)
    os.unlink(tmp.name)
    if not os.path.exists(dst_abs) or os.path.getsize(dst_abs) == 0:
        print("Edge failed:", r.stderr[-800:], r.stdout[-400:])
        sys.exit(1)
    print(f"{src} -> {dst} ({os.path.getsize(dst_abs)/1024:.0f} KiB, {len(spans)} formulas)")


if __name__ == "__main__":
    main()
