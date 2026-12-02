"""Edge-aware touch-up for BEN3 masks.

The user paints rough strokes: red = "this should be removed", green = "this should
be kept". With snapping on, the strokes are treated as hints rather than exact
paint: GrabCut grows each stroke out to the nearest real edge in the photo (within
a limited reach), and a guided filter then softens the new edge so it blends with
the model's own soft mask. Pixels the strokes don't reach are left untouched.
"""
from __future__ import annotations

import cv2
import numpy as np

# How far (as a fraction of the image's long side) a stroke may reach to find an edge.
REACH = 0.025
# GrabCut is O(pixels); larger work areas are solved at reduced size and the
# guided filter restores full-resolution edge detail.
MAX_GRABCUT_PIXELS = 1_500_000


def _guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Classic He et al. guided filter (grey guide), using fast box filters."""
    k = (2 * radius + 1, 2 * radius + 1)
    mean = lambda x: cv2.boxFilter(x, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    mi, mp = mean(guide), mean(src)
    cov = mean(guide * src) - mi * mp
    var = mean(guide * guide) - mi * mi
    a = cov / (var + eps)
    b = mp - a * mi
    return mean(a) * guide + mean(b)


def apply_strokes(
    image: np.ndarray,      # H x W x 3 uint8 RGB
    mask: np.ndarray,       # H x W float32 in [0, 1]
    remove: np.ndarray,     # H x W float32 stroke coverage in [0, 1]
    restore: np.ndarray,    # H x W float32 stroke coverage in [0, 1]
    snap: bool = True,
) -> np.ndarray:
    # Plain painting: exactly what was painted.
    painted = mask * (1 - remove)
    painted = painted + (1 - painted) * restore
    rem, res = remove > 0.5, restore > 0.5
    if not snap or not (rem.any() or res.any()):
        return painted

    h, w = mask.shape
    reach = max(12, int(REACH * max(h, w)))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    band = cv2.dilate((rem | res).astype(np.uint8), disk) > 0

    # Work only inside the strokes' bounding box (plus a margin) for speed.
    ys, xs = np.nonzero(band)
    y0, y1 = max(0, ys.min() - reach), min(h, ys.max() + reach + 1)
    x0, x1 = max(0, xs.min() - reach), min(w, xs.max() + reach + 1)
    img = np.ascontiguousarray(image[y0:y1, x0:x1])
    m, bnd = mask[y0:y1, x0:x1], band[y0:y1, x0:x1]
    r_rem, r_res = rem[y0:y1, x0:x1], res[y0:y1, x0:x1]

    # GrabCut labels: inside the reach band the current mask is only a guess;
    # outside it the current mask is fixed; strokes are certain.
    fg_now = m > 0.5
    gc = np.where(fg_now, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    gc[~bnd & fg_now] = cv2.GC_FGD
    gc[~bnd & ~fg_now] = cv2.GC_BGD
    gc[r_rem] = cv2.GC_BGD
    gc[r_res] = cv2.GC_FGD
    is_fg = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
    if is_fg.all() or not is_fg.any():
        return painted  # GrabCut needs some of both to build its colour models

    scale = min(1.0, (MAX_GRABCUT_PIXELS / gc.size) ** 0.5)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if scale < 1.0:
        size = (max(1, int(gc.shape[1] * scale)), max(1, int(gc.shape[0] * scale)))
        small_bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
        small_gc = cv2.resize(gc, size, interpolation=cv2.INTER_NEAREST)
        # keep thin strokes after downscaling
        for label, sel in ((cv2.GC_BGD, r_rem), (cv2.GC_FGD, r_res)):
            hit = cv2.resize(sel.astype(np.uint8), size, interpolation=cv2.INTER_AREA) > 0
            small_gc[hit] = label
    else:
        small_bgr, small_gc = bgr, gc.copy()

    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small_bgr, small_gc, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return painted
    cut = ((small_gc == cv2.GC_FGD) | (small_gc == cv2.GC_PR_FGD)).astype(np.float32)
    if scale < 1.0:
        cut = cv2.resize(cut, (gc.shape[1], gc.shape[0]), interpolation=cv2.INTER_LINEAR)

    # Soft, edge-following alpha for the new boundary.
    grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    soft = np.clip(_guided_filter(grey, cut, radius=max(2, reach // 12), eps=1e-3), 0, 1)

    # Keep the model's own (soft) values wherever GrabCut agrees with it; only
    # pixels that flip sides take the new value. Outside the band nothing changes.
    flipped = (cut > 0.5) != fg_now
    region = np.where(bnd & flipped, soft, m)
    # The strokes themselves always win.
    region = region * (1 - remove[y0:y1, x0:x1])
    region = region + (1 - region) * restore[y0:y1, x0:x1]

    out = painted.copy()
    out[y0:y1, x0:x1] = np.where(bnd, region, painted[y0:y1, x0:x1])
    return out
