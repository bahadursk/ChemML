"""Flatten one built HTML page into a single self-contained file (for sharing a preview).

    python tools/inline_page.py book/_build/html/intro.html out.html

CSS and images are inlined; scripts are dropped, so the page reads but does not
run search or the launch buttons. Not part of the website build.
"""
import base64, re, sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
root = src.parent
html = src.read_text(encoding="utf-8")

def resolve(href):
    p = (root / href).resolve()
    return p if p.exists() else None

def css(match):
    href = match.group(1).split("?")[0]
    p = resolve(href)
    return f"<style>\n{p.read_text(encoding='utf-8', errors='ignore')}\n</style>" if p else ""

html = re.sub(r'<link[^>]*rel="stylesheet"[^>]*href="([^"]+)"[^>]*>', css, html)
html = re.sub(r'<link[^>]*href="([^"]+)"[^>]*rel="stylesheet"[^>]*>', css, html)
html = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.S)
html = re.sub(r"<script[^>]*/?>", "", html)

def img(match):
    whole, url = match.group(0), match.group(1)
    if url.startswith(("data:", "http")):
        return whole
    p = resolve(url.split("?")[0])
    if not p:
        return whole
    mime = {"png": "image/png", "jpg": "image/jpeg", "svg": "image/svg+xml",
            "gif": "image/gif", "webp": "image/webp"}.get(p.suffix.lstrip(".").lower(), "image/png")
    data = base64.b64encode(p.read_bytes()).decode()
    return whole.replace(url, f"data:{mime};base64,{data}")

html = re.sub(r'src="([^"]+)"', img, html)
dst.write_text(html, encoding="utf-8")
print(f"wrote {dst} ({dst.stat().st_size/1e6:.1f} MB)")
