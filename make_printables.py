"""Print-ready PDF (A4, true scale) for the physical mock-up.

    python make_printables.py      # writes printables/shelf_printables.pdf

Pages: ArUco markers (with a 100 mm scale bar), the box labels, and a
checkerboard for camera calibration. Print at 100% / "actual size" (not
"fit to page"), then MEASURE the marker and checkerboard squares with a
ruler and put the real sizes in config/slots.yaml and calibrate_camera.py.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from shelfsort.config import load_shelf
from shelfsort.labels import render_label, render_marker

DPI = 300
MM = DPI / 25.4
A4 = (int(210 * MM), int(297 * MM))


def mm(v: float) -> int:
    return int(round(v * MM))


def font(size_mm: float):
    for name in ("/System/Library/Fonts/Helvetica.ttc", "/Library/Fonts/Arial.ttf"):
        try:
            return ImageFont.truetype(name, mm(size_mm))
        except OSError:
            pass
    return ImageFont.load_default()


def page() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("RGB", A4, "white")
    return im, ImageDraw.Draw(im)


def scale_bar(d: ImageDraw.ImageDraw, x: float, y: float):
    d.rectangle([mm(x), mm(y), mm(x + 100), mm(y + 3)], fill="black")
    for k in range(0, 101, 10):
        d.line([mm(x + k), mm(y - 2), mm(x + k), mm(y + 5)], fill="black", width=2)
    d.text((mm(x), mm(y + 6)), "100 mm: measure this to check the print scale", fill="black", font=font(3.5))


def marker_page(cfg) -> Image.Image:
    im, d = page()
    d.text((mm(15), mm(12)), "ArUco markers (DICT_4X4_50), black square = "
           f"{cfg.marker_size_mm:.0f} mm. Stick one on each shelf corner:", fill="black", font=font(4))
    d.text((mm(15), mm(19)), "0 top-left, 1 top-right, 2 bottom-right, 3 bottom-left. Keep a white border around each.", fill="black", font=font(4))
    m = cfg.marker_size_mm
    for i, (x, y) in enumerate([(30, 40), (120, 40), (30, 130), (120, 130)]):
        mk = render_marker(i, mm(m), cfg.marker_dict)
        im.paste(Image.fromarray(mk).convert("RGB"), (mm(x), mm(y)))
        d.rectangle([mm(x - 8), mm(y - 8), mm(x + m + 8), mm(y + m + 8)], outline=(170, 170, 170), width=2)
        d.text((mm(x), mm(y + m + 10)), f"marker {i}", fill="black", font=font(5))
    scale_bar(d, 30, 230)
    return im


def label_pages(cfg) -> list[Image.Image]:
    pages, im, d = [], None, None
    lw, lh = cfg.label_w_mm, cfg.label_h_mm
    pos = [(20, 25), (110, 25), (20, 115), (110, 115), (20, 205), (110, 205)]
    for k, box in enumerate(cfg.box_ids):
        if k % len(pos) == 0:
            im, d = page()
            d.text((mm(15), mm(10)), f"Box labels ({lw:.0f} x {lh:.0f} mm, QR {cfg.code_mm:.0f} mm). "
                   "Cut out and stick flat on the box front, facing the camera.", fill="black", font=font(3.5))
            pages.append(im)
        x, y = pos[k % len(pos)]
        lab = render_label(box, MM, lw, lh, cfg.code_mm, "qr", color=(255, 255, 255))
        im.paste(Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_BGR2RGB)), (mm(x), mm(y)))
    # spare unknown-ID label for testing
    im, d = page() if len(cfg.box_ids) % len(pos) == 0 else (pages[-1], ImageDraw.Draw(pages[-1]))
    if im not in pages:
        pages.append(im)
    x, y = pos[len(cfg.box_ids) % len(pos)]
    lab = render_label("BOX-99", MM, lw, lh, cfg.code_mm, "qr", color=(255, 255, 255))
    im.paste(Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_BGR2RGB)), (mm(x), mm(y)))
    ImageDraw.Draw(im).text((mm(x), mm(y + lh + 2)), "test label: an ID not in slots.yaml", fill="black", font=font(3))
    scale_bar(ImageDraw.Draw(pages[-1]), 20, 270)
    return pages


def checkerboard_page(cols=10, rows=7, sq=18.0) -> Image.Image:
    """cols x rows squares -> (cols-1) x (rows-1) inner corners."""
    im, d = page()
    x0, y0 = (210 - cols * sq) / 2, 40
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                d.rectangle([mm(x0 + c * sq), mm(y0 + r * sq), mm(x0 + (c + 1) * sq) - 1, mm(y0 + (r + 1) * sq) - 1], fill="black")
    d.text((mm(15), mm(15)), f"Camera calibration checkerboard: {cols - 1} x {rows - 1} inner corners, squares {sq:.0f} mm.", fill="black", font=font(4))
    d.text((mm(15), mm(22)), "Glue to stiff card so it stays flat. Measure a square and pass --square to calibrate_camera.py.", fill="black", font=font(3.5))
    scale_bar(d, 55, y0 + rows * sq + 15)
    return im


def main():
    cfg = load_shelf()
    pages = [marker_page(cfg)] + label_pages(cfg) + [checkerboard_page()]
    out = Path("printables/shelf_printables.pdf")
    out.parent.mkdir(exist_ok=True)
    pages[0].save(out, save_all=True, append_images=pages[1:], resolution=DPI)
    for i, p in enumerate(pages):
        p.resize((A4[0] // 4, A4[1] // 4)).save(out.parent / f"preview_page{i + 1}.png")
    print(f"wrote {out} ({len(pages)} pages)")


if __name__ == "__main__":
    main()
