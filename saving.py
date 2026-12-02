"""File naming and export formats for cutouts."""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from PIL import Image

FORMATS = ["PNG", "WebP", "JPG"]
FORMAT_INFO = "PNG and WebP keep transparency. JPG has no transparency, so it's filled with the colour below."
NAME_TOKENS = "{name} = original file name, {n} = running number ({n:03} = 001), {date} = today, {time} = now"
_BAD_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def to_rgb_hex(c: str | None, default=(255, 255, 255)) -> tuple[int, int, int]:
    c = (c or "").strip()
    if c.startswith("#") and len(c) >= 7:
        return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))
    nums = re.findall(r"[\d.]+", c)
    return tuple(int(float(n)) for n in nums[:3]) if len(nums) >= 3 else default


def render_name(pattern: str, name: str, n: int = 1) -> str:
    """Fill a name pattern like '{name}_cutout' or 'product_{n:03}'."""
    now = datetime.now()
    pattern = (pattern or "{name}").strip() or "{name}"
    try:
        out = pattern.format(name=name, n=n, date=now.strftime("%Y-%m-%d"), time=now.strftime("%H%M%S"))
    except (KeyError, IndexError, ValueError):
        out = pattern.replace("{name}", name).replace("{n}", str(n))
    out = _BAD_CHARS.sub("_", out).strip(" .")
    return out or name


def unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    for i in range(2, 10_000):
        cand = path.with_name(f"{path.stem}_{i}{path.suffix}")
        if not cand.exists():
            return cand
    return path


def save_cutout(fg: Image.Image, folder: Path, stem: str, fmt: str = "PNG", bg: str | None = None,
                mask: Image.Image | None = None, overwrite: bool = False) -> Path:
    """Save an RGBA cutout as PNG/WebP/JPG (+ optional mask PNG). Returns the cutout path."""
    folder.mkdir(parents=True, exist_ok=True)
    fmt = fmt if fmt in FORMATS else "PNG"
    ext = {"PNG": ".png", "WebP": ".webp", "JPG": ".jpg"}[fmt]
    path = folder / f"{stem}{ext}"
    if not overwrite:
        path = unique_path(path)
    fg = fg.convert("RGBA")
    if fmt == "PNG":
        fg.save(path, optimize=False)
    elif fmt == "WebP":
        fg.save(path, quality=95, method=4)
    else:
        flat = Image.new("RGB", fg.size, to_rgb_hex(bg))
        flat.paste(fg, mask=fg.getchannel("A"))
        flat.save(path, quality=95, subsampling=0)
    if mask is not None:
        mask.convert("L").save(path.with_name(f"{path.stem}_mask.png"))
    return path
