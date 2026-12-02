r"""Draws the BEN3 app icon (assets/ben3.ico + assets/ben3.png).

Idea: a portrait silhouette whose background has been cut away. The left half of
the tile is the "photo" (solid dark), the right half shows the transparency
checkerboard, and the subject sits across the seam - before and after in one mark.
Run:  .venv\Scripts\python.exe assets\make_icon.py
"""
from pathlib import Path

from PIL import Image, ImageDraw

S = 1024  # draw large, then downsample for clean edges
HERE = Path(__file__).parent

DARK = (24, 24, 27, 255)        # zinc-900, matches the app
CHECK_A = (244, 244, 245, 255)  # zinc-100
CHECK_B = (212, 212, 216, 255)  # zinc-300
SUBJECT = (34, 197, 94, 255)    # green-500, the "kept" colour from the status pill


def draw(size: int = S) -> Image.Image:
    tile = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    # checkerboard right half, dark left half
    bg = Image.new("RGBA", (size, size), DARK)
    d = ImageDraw.Draw(bg)
    n = 4  # 4x4 squares across the tile -> still readable at 32 px
    cell = size / n
    for r in range(n):
        for c in range(n):
            x0 = int(c * cell)
            if x0 < size // 2:
                continue
            d.rectangle([x0, int(r * cell), int((c + 1) * cell), int((r + 1) * cell)],
                        fill=CHECK_A if (r + c) % 2 == 0 else CHECK_B)
    # rounded-square mask
    m = Image.new("L", (size, size), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, size - 1, size - 1], radius=int(size * 0.22), fill=255)
    tile.paste(bg, (0, 0), m)

    # subject: head + shoulders, centred on the seam
    d = ImageDraw.Draw(tile)
    cx = size / 2
    head_r = size * 0.155
    head_cy = size * 0.40
    d.ellipse([cx - head_r, head_cy - head_r, cx + head_r, head_cy + head_r], fill=SUBJECT)
    sh_w, sh_top = size * 0.30, size * 0.60
    d.rounded_rectangle([cx - sh_w, sh_top, cx + sh_w, size * 1.02], radius=int(size * 0.20), fill=SUBJECT)
    # clip the shoulders to the tile's rounded corners again
    clipped = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    clipped.paste(tile, (0, 0), m)
    return clipped


if __name__ == "__main__":
    big = draw()
    sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256]
    big.resize((256, 256), Image.LANCZOS).save(HERE / "ben3.png")
    big.resize((256, 256), Image.LANCZOS).save(HERE / "ben3.ico", sizes=[(s, s) for s in sizes])
    # preview sheet for checking legibility at small sizes
    sheet = Image.new("RGBA", (sum(sizes) + 10 * len(sizes) + 10, 276), (255, 255, 255, 255))
    x = 10
    for s in sizes:
        sheet.paste(big.resize((s, s), Image.LANCZOS), (x, 10), big.resize((s, s), Image.LANCZOS))
        x += s + 10
    dark = Image.new("RGBA", sheet.size, (32, 32, 32, 255))
    dark.paste(sheet.crop((0, 0, sheet.width, 138)), (0, 138))
    sheet.save(HERE.parent / "output" / "_icon_preview.png")
    print("wrote", HERE / "ben3.ico")
