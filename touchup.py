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


# ---------------------------------------------------------------- smart select
# A stroke that closes into a loop is a selection, not paint:
#   green loop -> "find the subject in here": BEN3 is run again on just that area
#                 (zoomed in, so it sees much more detail) and what it finds is added.
#   red loop   -> "remove everything in here", with a soft edge.
# Strokes that don't enclose anything are handled by apply_strokes() as before.

LOOP_GAP = 0.03       # gaps up to 3% of the long side still count as a closed loop
MIN_LOOP_GAIN = 2.0   # a loop must enclose at least 2x the area of its own ink


def split_loops(coverage: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a stroke mask into (filled loop regions, remaining open strokes)."""
    ink = (coverage > 0.5).astype(np.uint8)
    if not ink.any():
        return np.zeros_like(ink, bool), ink.astype(bool)
    h, w = ink.shape
    gap = max(5, int(LOOP_GAP * max(h, w)))
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap, gap)))
    loops = np.zeros_like(ink, bool)
    strokes = np.zeros_like(ink, bool)
    n, labels = cv2.connectedComponents(closed)
    for i in range(1, n):
        comp = (labels == i).astype(np.uint8)
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(comp)
        cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
        own_ink = (ink & comp).sum()
        if filled.sum() >= MIN_LOOP_GAIN * max(1, own_ink):
            loops |= filled.astype(bool)
        else:
            strokes |= (ink & comp).astype(bool)
    return loops, strokes


def _feather(region: np.ndarray, px: int) -> np.ndarray:
    k = max(3, px | 1)
    return cv2.GaussianBlur(region.astype(np.float32), (k, k), 0)


def smart_select(
    image: np.ndarray,        # H x W x 3 uint8 RGB
    mask: np.ndarray,         # H x W float32 [0, 1]
    add_loops: np.ndarray,    # H x W bool, filled green loops
    remove_loops: np.ndarray, # H x W bool, filled red loops
    segment,                  # callable(PIL.Image RGB) -> PIL.Image L mask, same size
) -> np.ndarray:
    from PIL import Image

    h, w = mask.shape
    out = mask.copy()
    feather = max(3, int(0.003 * max(h, w)))

    n, labels = cv2.connectedComponents(add_loops.astype(np.uint8))
    for i in range(1, n):
        region = labels == i
        ys, xs = np.nonzero(region)
        # crop around the loop with some context so BEN3 can tell subject from background
        pad = int(0.25 * max(np.ptp(ys) + 1, np.ptp(xs) + 1)) + 16
        y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad + 1)
        crop = Image.fromarray(image[y0:y1, x0:x1])
        found = np.asarray(segment(crop), dtype=np.float32) / 255.0
        wgt = _feather(region, feather)[y0:y1, x0:x1]
        cur = out[y0:y1, x0:x1]
        out[y0:y1, x0:x1] = cur * (1 - wgt) + np.maximum(cur, found) * wgt

    if remove_loops.any():
        wgt = _feather(remove_loops, feather)
        out = out * (1 - wgt)
    return out
