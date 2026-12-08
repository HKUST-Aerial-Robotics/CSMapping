"""White-canvas overlay tools for the CSMapping demo renders."""

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WHITE = (255, 255, 255)
INK = (24, 32, 34)
# Paper colors: crosswalk red, divider green, road edge blue, slightly deepened for the gray mesh.
PALETTE = ((222, 34, 34), (24, 178, 46), (28, 58, 222))
LABELS = ("Crosswalk", "Lane divider", "Road edge")


def overlay_image(canvas, rgb, box, *, alpha=1.0):
    """Place an actual RGB image directly over a viewport, preserving its proportions."""
    if alpha <= 0:
        return
    x, y, width, height = map(round, box)
    source_height, source_width = rgb.shape[:2]
    scale = max(width / source_width, height / source_height)
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    image = cv2.resize(rgb, (max(width, round(scale * source_width)),
                             max(height, round(scale * source_height))), interpolation=interpolation)
    left = (image.shape[1] - width) // 2
    top = (image.shape[0] - height) // 2
    x0, x1 = max(0, x), min(canvas.shape[1], x + width)
    y0, y1 = max(0, y), min(canvas.shape[0], y + height)
    if x0 >= x1 or y0 >= y1:
        return
    foreground = image[top + y0 - y:top + y1 - y, left + x0 - x:left + x1 - x]
    patch = canvas[y0:y1, x0:x1]
    if alpha >= 1:
        patch[:] = foreground
    else:
        cv2.addWeighted(foreground, alpha, patch, 1 - alpha, 0, dst=patch)


def floating_rgb(canvas, rgb, *, width=None, margin=None, alpha=1.0):
    """Return the rectangle of a borderless frame in the upper right."""
    margin = round(canvas.shape[1] * 0.029) if margin is None else round(margin)
    width = round(canvas.shape[1] * 0.24) if width is None else round(width)
    height = round(width * rgb.shape[0] / rgb.shape[1])
    box = (canvas.shape[1] - width - margin, margin, width, height)
    overlay_image(canvas, rgb, box, alpha=alpha)
    return box


@lru_cache(maxsize=40)
def _font(size, bold):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default(size=size)


@lru_cache(maxsize=512)
def _text_layers(label, size, bold, halo):
    font = _font(size, bold)
    left, top, right, bottom = font.getbbox(label, anchor="lt")
    width, height = max(1, right - min(0, left) + 2 * halo), max(1, bottom - top + 2 * halo)
    origin = (halo - min(0, left), halo - top)
    core = Image.new("L", (width, height))
    outline = Image.new("L", (width, height))
    ImageDraw.Draw(core).text(origin, label, font=font, anchor="lt", fill=255)
    if halo:
        ImageDraw.Draw(outline).text(origin, label, font=font, anchor="lt", fill=255, stroke_width=halo)
    return np.asarray(core), np.asarray(outline)


def caption(canvas, label, xy, size, color=INK, *, bold=False, halo=1, alpha=1.0):
    """Place readable text directly on the geometry without a backing panel."""
    if not label or alpha <= 0:
        return
    halo = max(0, round(halo))
    glyph, edge = _text_layers(label, max(1, round(size)), bold, halo)
    x, y = (round(value) - halo for value in xy)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(canvas.shape[1], x + glyph.shape[1]), min(canvas.shape[0], y + glyph.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    slices = (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))
    patch = canvas[y0:y1, x0:x1]
    alpha = min(1.0, alpha)
    if halo:
        coverage = edge[slices][..., None].astype(np.float32) * (alpha / 255)
        patch[:] = np.rint(patch * (1 - coverage) + 255 * coverage).astype(np.uint8)
    coverage = glyph[slices][..., None].astype(np.float32) * (alpha / 255)
    patch[:] = np.rint(patch * (1 - coverage) + np.asarray(color) * coverage).astype(np.uint8)


def semantic_key(canvas, xy, *, scale=1.0, alpha=1.0):
    """Draw the three manuscript semantics in a short, unboxed row."""
    x, y = xy
    size = max(11, round(31 * scale))
    swatch = round(33 * scale)
    gap = round(13 * scale)
    for label, color in zip(LABELS, PALETTE, strict=True):
        shade = tuple(round(255 - (255 - channel) * min(1.0, max(0.0, alpha))) for channel in color)
        center = round(y + size * 0.47)
        cv2.line(canvas, (round(x), center), (round(x + swatch), center),
                 shade, max(2, round(5 * scale)), cv2.LINE_AA)
        caption(canvas, label, (x + swatch + gap, y), size, halo=max(1, round(scale)), alpha=alpha)
        x += swatch + gap + _font(size, False).getlength(label) + round(33 * scale)
