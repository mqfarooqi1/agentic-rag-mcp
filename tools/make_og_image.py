"""Draw the Open Graph card for the agentic-rag-mcp site.

Social platforms do not render SVG link previews, so the og:image has to be a
raster. This redraws the mark from site/logo.svg at 4x and downsamples, which
gives clean edges without needing an SVG rasteriser.

    python tools/make_og_image.py      # writes site/og.png
"""

import math
import os

from PIL import Image, ImageDraw, ImageFont

W, H = 1200, 630
SS = 4  # supersample factor

TEAL_HI = (20, 168, 150)
TEAL_LO = (10, 97, 88)
WHITE = (255, 255, 255, 255)
FAINT = (255, 255, 255, 128)
GOLD = (255, 211, 61, 255)
INK = (*TEAL_LO, 255)

OUT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "site", "og.png"
)


def gradient(w, h):
    """Diagonal brand gradient, built small and scaled up for smoothness."""
    small = Image.new("RGB", (64, 64))
    px = small.load()
    for y in range(64):
        for x in range(64):
            t = (x / 63 + y / 63) / 2
            px[x, y] = tuple(round(TEAL_HI[i] + (TEAL_LO[i] - TEAL_HI[i]) * t) for i in range(3))
    return small.resize((w, h), Image.BICUBIC).convert("RGBA")


def font(size, bold=False):
    names = ["segoeuib.ttf", "seguisb.ttf", "arialbd.ttf"] if bold else ["segoeui.ttf", "arial.ttf"]
    for name in names:
        path = os.path.join(r"C:\Windows\Fonts", name)
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def draw_mark(img, ox, oy, scale):
    """Redraw logo.svg: two pages, a lens, and a search-again loop. Logo space is 64x64."""

    def p(x, y):
        return (ox + x * scale, oy + y * scale)

    def box(x0, y0, x1, y1):
        return [p(x0, y0), p(x1, y1)]

    def w(v):
        return max(1, round(v * scale))

    # The back page is translucent, so it goes on its own layer.
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).rounded_rectangle(box(12, 10, 37, 41), radius=3.5 * scale, fill=FAINT)
    img.alpha_composite(layer)

    d = ImageDraw.Draw(img)
    d.rounded_rectangle(box(17, 14, 42, 45), radius=3.5 * scale, fill=WHITE)
    for (x0, y0, x1, y1) in [(22, 21.5, 37, 21.5), (22, 27, 37, 27), (22, 32.5, 30, 32.5)]:
        d.line([p(x0, y0), p(x1, y1)], fill=INK, width=w(2.3))
        for cx, cy in ((x0, y0), (x1, y1)):  # round caps
            r = 1.15 * scale
            c = p(cx, cy)
            d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=INK)

    # Handle, then the lens over it.
    d.line([p(46.8, 46.8), p(53.5, 53.5)], fill=GOLD, width=w(4.6))
    for cx, cy in ((46.8, 46.8), (53.5, 53.5)):
        r = 2.3 * scale
        c = p(cx, cy)
        d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=GOLD)
    d.ellipse(box(40 - 9.5, 40 - 9.5, 40 + 9.5, 40 + 9.5), fill=INK, outline=GOLD, width=w(3.4))

    # The loop: a 287-degree arc clockwise from the 3 o'clock side, then its arrowhead.
    start = math.degrees(math.atan2(0.4, 4.2))
    end = math.degrees(math.atan2(-3.9, 1.6)) % 360
    d.arc(box(40 - 4.3, 40 - 4.3, 40 + 4.3, 40 + 4.3), start, end, fill=WHITE, width=w(2))
    d.line([p(39.9, 34.4), p(42.2, 36.0), p(40.2, 38.0)], fill=WHITE, width=w(2), joint="curve")


def main():
    img = gradient(W * SS, H * SS)
    mark_px = 232 * SS
    draw_mark(img, 96 * SS, (H // 2) * SS - mark_px // 2, mark_px / 64)
    img = img.resize((W, H), Image.LANCZOS).convert("RGB")

    d = ImageDraw.Draw(img)
    x = 392
    d.text((x, 208), "agentic-rag-mcp", font=font(76, bold=True), fill=(255, 255, 255))
    sub = (226, 246, 242)
    d.text((x, 314), "Semantic search over your own documents,", font=font(33), fill=sub)
    d.text((x, 356), "for agents that search more than once.", font=font(33), fill=sub)
    foot = "Local embeddings  ·  Read-only MCP tools  ·  Measured recall"
    d.text((x, 426), foot, font=font(25), fill=(190, 234, 226))

    img.save(OUT, "PNG", optimize=True)
    print(OUT, os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    main()
