from __future__ import annotations

from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont


def load_rgb_image(path: str | Path, max_size: int | None = None) -> Image.Image:
    image = Image.open(path).convert("RGB")
    if max_size and max(image.size) > max_size:
        image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    return image


def save_image(image: Image.Image, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def make_side_by_side_grid(
    images: Iterable[Image.Image],
    labels: Iterable[str],
    padding: int = 12,
    background: tuple[int, int, int] = (245, 245, 245),
) -> Image.Image:
    images = [image.convert("RGB") for image in images]
    labels = list(labels)
    if not images:
        raise ValueError("No images supplied for grid")

    max_w = max(image.width for image in images)
    max_h = max(image.height for image in images)
    label_h = 28 if labels else 0
    width = len(images) * max_w + (len(images) + 1) * padding
    height = max_h + label_h + 2 * padding
    canvas = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    x = padding
    for idx, image in enumerate(images):
        y = padding + label_h
        canvas.paste(image, (x + (max_w - image.width) // 2, y + (max_h - image.height) // 2))
        if idx < len(labels):
            draw.text((x, padding), labels[idx], fill=(20, 20, 20), font=font)
        x += max_w + padding
    return canvas
