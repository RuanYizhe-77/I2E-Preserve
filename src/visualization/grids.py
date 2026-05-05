from __future__ import annotations

from pathlib import Path
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont


def text_panel(text: str, size: tuple[int, int], title: str = "instruction") -> Image.Image:
    panel = Image.new("RGB", size, (250, 250, 250))
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default()
    x, y = 10, 10
    draw.text((x, y), title, fill=(30, 30, 30), font=font)
    y += 24
    chars_per_line = max(18, size[0] // 7)
    for line in wrap(text, width=chars_per_line):
        if y + 14 > size[1] - 10:
            draw.text((x, y), "...", fill=(30, 30, 30), font=font)
            break
        draw.text((x, y), line, fill=(30, 30, 30), font=font)
        y += 14
    return panel


def image_cell(path: str | Path, size: tuple[int, int], label: str) -> Image.Image:
    image = Image.open(path).convert("RGB")
    image.thumbnail((size[0], size[1] - 24), Image.Resampling.LANCZOS)
    cell = Image.new("RGB", size, (245, 245, 245))
    draw = ImageDraw.Draw(cell)
    font = ImageFont.load_default()
    draw.text((8, 6), label, fill=(20, 20, 20), font=font)
    x = (size[0] - image.width) // 2
    y = 24 + (size[1] - 24 - image.height) // 2
    cell.paste(image, (x, y))
    return cell


def make_qualitative_grid(rows: list[list[Image.Image]], padding: int = 8) -> Image.Image:
    if not rows or not rows[0]:
        raise ValueError("No grid rows supplied")
    cell_w = max(cell.width for row in rows for cell in row)
    cell_h = max(cell.height for row in rows for cell in row)
    cols = max(len(row) for row in rows)
    width = cols * cell_w + (cols + 1) * padding
    height = len(rows) * cell_h + (len(rows) + 1) * padding
    canvas = Image.new("RGB", (width, height), (235, 235, 235))
    y = padding
    for row in rows:
        x = padding
        for cell in row:
            canvas.paste(cell, (x, y))
            x += cell_w + padding
        y += cell_h + padding
    return canvas
