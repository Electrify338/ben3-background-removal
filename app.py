"""BEN3 Background Removal - local desktop app.

Opens in its own window (pywebview / Edge WebView2). Closing the window (X or
Alt+F4) unloads the model, frees VRAM and ends the process. "Unload" frees VRAM
without closing; the idle timer does the same automatically.

    python app.py            # desktop window (default)
    python app.py --browser  # old behaviour: serve and open a browser tab
"""
from __future__ import annotations

import gc
import os
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

# Started with pythonw.exe (no console): send all output and errors to a log file.
if sys.stdout is None or sys.stderr is None:
    _log = open(Path(__file__).parent / "ben3.log", "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = _log
    print(f"\n===== BEN3 started {datetime.now():%Y-%m-%d %H:%M:%S} =====")

# Keep model downloads inside this project folder (D:) instead of C:\Users\...\.cache
os.environ.setdefault("HF_HOME", str(Path(__file__).parent / "models"))

import gradio as gr
import torch
from PIL import Image

from ben3 import BEN3
from ben3_loader import load_ben3
from touchup import apply_strokes

ROOT = Path(__file__).parent
OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

_model: BEN3 | None = None
_lock = threading.Lock()
_last_used = time.time()
_idle_minutes = 10  # 0 = never auto-unload


# ---------------------------------------------------------------- model mgmt
def _vram_text() -> str:
    if not torch.cuda.is_available():
        return "CPU mode"
    used = torch.cuda.memory_reserved() / 1024**3
    free, total = torch.cuda.mem_get_info()
    return f"{used:.1f} GB used · {free / 1024**3:.1f} / {total / 1024**3:.0f} GB free"


def status() -> str:
    """Status pill rendered in the header (HTML)."""
    loaded = _model is not None
    idle = f"auto-unload {_idle_minutes} min" if _idle_minutes else "auto-unload off"
    return (
        f'<div class="status-pill {"on" if loaded else "off"}">'
        f'<span class="dot"></span>'
        f'<span class="state">{"Model loaded" if loaded else "Model not loaded"}</span>'
        f'<span class="sep">·</span><span>{_vram_text()}</span>'
        f'<span class="sep">·</span><span>{idle}</span>'
        f"</div>"
    )


def _get_model(image_size: int) -> BEN3:
    global _model, _last_used
    if _model is None:
        _model = load_ben3()
    _model.image_size = int(image_size)
    _last_used = time.time()
    return _model


def load_model():
    with _lock:
        _get_model(1024)
    return status()


def unload_model():
    global _model
    with _lock:
        _model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return status()


def set_idle(minutes):
    global _idle_minutes
    _idle_minutes = int(minutes or 0)
    return status()


def _idle_watcher():
    while True:
        time.sleep(30)
        if _model is not None and _idle_minutes and time.time() - _last_used > _idle_minutes * 60:
            unload_model()
            print("[BEN3] Model unloaded after idle timeout - VRAM freed.")


_window = None  # pywebview window, when running as a desktop app


def shutdown():
    """Free the model and VRAM, then end the whole process (no orphan python.exe)."""
    try:
        unload_model()
    finally:
        print("[BEN3] Shutting down - model unloaded, VRAM freed.")
        sys.stdout.flush()
        os._exit(0)


def quit_app():
    unload_model()
    if _window is not None:
        # Closing the window triggers shutdown() via the closed event.
        threading.Timer(0.3, _window.destroy).start()
    threading.Timer(2.0, shutdown).start()  # fallback if the window doesn't close
    return '<div class="status-pill off"><span class="dot"></span><span class="state">App closed</span><span class="sep">·</span><span>you can close this tab</span></div>'


# ---------------------------------------------------------------- tasks
def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def process_image(img: Image.Image | None, image_size, progress=gr.Progress()):
    global _last_used
    if img is None:
        raise gr.Error("Upload an image first.")
    progress(0.1, desc="Loading model (first time takes a moment)...")
    with _lock:
        model = _get_model(image_size)
        progress(0.4, desc="Removing background...")
        t0 = time.time()
        fg, mask = model.inference(img)
        _last_used = time.time()
    out = OUTPUT_DIR / f"image_{_stamp()}.png"
    fg.save(out)
    mask.save(out.with_name(out.stem + "_mask.png"))
    info = f"Done in {time.time() - t0:.2f}s — {img.width}×{img.height} — saved to {out}"
    src = {"image": img.convert("RGB"), "mask": mask.convert("L"), "path": out}
    return fg, mask, str(out), info, status(), src


# ---------------------------------------------------------------- touch-up
# The editor shows the original photo: kept areas in full colour, removed areas
# dimmed. The user paints red over anything that should be removed and green over
# anything that should be kept, then "Apply" edits the mask at full resolution.
REMOVE_COLOR = "#ff3b30"
RESTORE_COLOR = "#34c759"


def _touchup_preview(img: Image.Image, mask: Image.Image) -> Image.Image:
    dim = Image.blend(img, Image.new("RGB", img.size, (30, 30, 34)), 0.72)
    return Image.composite(img, dim, mask)


EDITOR_MAX_SIDE = 2560  # the editor uploads whole layers; smaller = much faster Apply


def _editor_value(src: dict | None):
    if not src:
        return None
    preview = _touchup_preview(src["image"], src["mask"])
    # Strokes are scaled back to full size on Apply, and edge snapping works at
    # full resolution, so a smaller canvas costs little precision.
    preview.thumbnail((EDITOR_MAX_SIDE, EDITOR_MAX_SIDE), Image.LANCZOS)
    return {"background": preview, "layers": [], "composite": None}


def apply_touchup(editor: dict | None, src: dict | None, snap: bool = True):
    if not src:
        raise gr.Error("Remove a background first, then touch it up.")
    layers = [l for l in (editor or {}).get("layers") or [] if l is not None]
    if not layers:
        raise gr.Error("Paint over the image first: red removes, green restores.")
    import numpy as np

    size = src["mask"].size
    remove = np.zeros(size[::-1], dtype=np.float32)
    restore = np.zeros(size[::-1], dtype=np.float32)
    for layer in layers:
        layer = layer.convert("RGBA")
        if layer.size != size:
            layer = layer.resize(size, Image.BILINEAR)
        px = np.asarray(layer, dtype=np.float32)
        a = px[..., 3] / 255.0
        is_red = px[..., 0] > px[..., 1]
        remove = np.maximum(remove, np.where(is_red, a, 0))
        restore = np.maximum(restore, np.where(~is_red, a, 0))
    m = np.asarray(src["mask"], dtype=np.float32) / 255.0
    m = apply_strokes(np.asarray(src["image"]), m, remove, restore, snap=bool(snap))
    mask = Image.fromarray((m * 255 + 0.5).astype(np.uint8), "L")

    fg = src["image"].copy()
    fg.putalpha(mask)
    out = src["path"].with_name(src["path"].stem.removesuffix("_edited") + "_edited.png")
    fg.save(out)
    mask.save(out.with_name(out.stem + "_mask.png"))
    new_src = {**src, "mask": mask, "path": out}
    info = f"Touch-up applied — saved to {out}"
    return fg, mask, str(out), info, new_src


def reset_touchup(src: dict | None):
    return _editor_value(src)


def process_folder(in_dir: str, out_dir: str, image_size, save_masks: bool, progress=gr.Progress()):
    global _last_used
    src = Path((in_dir or "").strip().strip('"'))
    if not src.is_dir():
        raise gr.Error(f"Input folder not found: {src}")
    dst = Path((out_dir or "").strip().strip('"')) if out_dir and out_dir.strip() else src / "ben3_output"
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise gr.Error("No images found in that folder.")
    log = []
    t0 = time.time()
    with _lock:
        model = _get_model(image_size)
        for i, p in enumerate(files):
            progress((i, len(files)), desc=f"{p.name}")
            try:
                fg, mask = model.inference(Image.open(p))
                fg.save(dst / f"{p.stem}.png")
                if save_masks:
                    mask.save(dst / f"{p.stem}_mask.png")
                log.append(f"✓ {p.name}")
            except Exception as e:  # keep going on bad files
                log.append(f"✗ {p.name}: {e}")
            _last_used = time.time()
    log.append(f"\n{len(files)} images in {time.time() - t0:.1f}s → {dst}")
    return "\n".join(log), status()


def _parse_color(c: str) -> tuple[int, int, int]:
    c = (c or "#00ff00").strip()
    if c.startswith("#"):
        c = c[1:]
        return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))
    nums = re.findall(r"[\d.]+", c)  # rgb()/rgba() form
    return tuple(int(float(n)) for n in nums[:3])


def process_video(video_path, mode, color, batch, image_size, keep_audio, progress=gr.Progress()):
    global _last_used
    if not video_path:
        raise gr.Error("Upload a video first.")
    webm = mode.startswith("Transparent")
    out = OUTPUT_DIR / f"video_{_stamp()}.{'webm' if webm else 'mp4'}"
    progress(0.05, desc="Processing video (see console for frame progress)...")
    t0 = time.time()
    with _lock:
        model = _get_model(image_size)
        model.segment_video(
            video_path=video_path,
            output_path=str(out),
            batch=int(batch),
            webm=webm,
            rgb_value=_parse_color(color),
            add_audio=keep_audio,
            print_frames_processed=True,
        )
        _last_used = time.time()
    info = f"Done in {time.time() - t0:.1f}s — saved to {out}"
    return (None if webm else str(out)), str(out), info, status()


# ---------------------------------------------------------------- UI
SIZE_CHOICES = [1024, 1536, 2048]
SIZE_INFO = "Internal resolution. 1024 = what the model was trained on. Higher may sharpen 4K edges, but is slower and uses more VRAM."

CSS_PATH = ROOT / "ui.css"
ICON_PATH = ROOT / "assets" / "ben3.ico"

# "Quiet neutral": zinc greys, near-black primary, system fonts (no web-font download),
# flat blocks with hairline borders. Dark mode follows the OS via Gradio's .dark class.
THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.zinc,
    secondary_hue=gr.themes.colors.zinc,
    neutral_hue=gr.themes.colors.zinc,
    radius_size=gr.themes.sizes.radius_md,
    spacing_size=gr.themes.sizes.spacing_md,
    text_size=gr.themes.sizes.text_md,
    font=["Inter", "Segoe UI Variable Text", "Segoe UI", "system-ui", "sans-serif"],
    font_mono=["Cascadia Mono", "Consolas", "ui-monospace", "monospace"],
).set(
    body_background_fill="*neutral_50",
    body_background_fill_dark="*neutral_950",
    background_fill_primary="white",
    background_fill_primary_dark="*neutral_900",
    background_fill_secondary="*neutral_50",
    background_fill_secondary_dark="*neutral_950",
    block_background_fill="white",
    block_background_fill_dark="*neutral_900",
    block_border_width="1px",
    block_border_color="*neutral_200",
    block_border_color_dark="*neutral_800",
    block_shadow="none",
    block_shadow_dark="none",
    block_label_background_fill="transparent",
    block_label_background_fill_dark="transparent",
    block_label_border_width="0px",
    block_label_text_color="*neutral_500",
    block_label_text_color_dark="*neutral_400",
    block_title_text_weight="500",
    input_background_fill="white",
    input_background_fill_dark="*neutral_900",
    input_border_color="*neutral_200",
    input_border_color_dark="*neutral_700",
    input_shadow="none",
    input_shadow_focus="0 0 0 3px *neutral_200",
    input_shadow_focus_dark="0 0 0 3px *neutral_700",
    button_border_width="1px",
    button_large_text_weight="500",
    button_small_text_weight="500",
    button_primary_background_fill="*neutral_900",
    button_primary_background_fill_hover="*neutral_700",
    button_primary_background_fill_dark="*neutral_100",
    button_primary_background_fill_hover_dark="*neutral_300",
    button_primary_text_color="white",
    button_primary_text_color_dark="*neutral_900",
    button_primary_border_color="*neutral_900",
    button_primary_border_color_dark="*neutral_100",
    button_secondary_background_fill="white",
    button_secondary_background_fill_hover="*neutral_100",
    button_secondary_background_fill_dark="*neutral_900",
    button_secondary_background_fill_hover_dark="*neutral_800",
    button_secondary_border_color="*neutral_200",
    button_secondary_border_color_dark="*neutral_700",
    button_cancel_background_fill="white",
    button_cancel_background_fill_hover="#fef2f2",
    button_cancel_background_fill_dark="*neutral_900",
    button_cancel_background_fill_hover_dark="#3b1212",
    button_cancel_text_color="#b91c1c",
    button_cancel_text_color_dark="#f87171",
    button_cancel_border_color="*neutral_200",
    button_cancel_border_color_dark="*neutral_700",
    checkbox_label_background_fill_selected="*neutral_900",
    checkbox_label_background_fill_selected_dark="*neutral_100",
    checkbox_label_text_color_selected="white",
    checkbox_label_text_color_selected_dark="*neutral_900",
    slider_color="*neutral_900",
    slider_color_dark="*neutral_100",
    color_accent_soft="*neutral_100",
    color_accent_soft_dark="*neutral_800",
)

with gr.Blocks(title="BEN3 Background Removal") as demo:
    # ---- header: name left, status pill + model controls right
    with gr.Row(elem_id="topbar", equal_height=True):
        gr.HTML('<div class="brand"><b>BEN3</b><span>Background removal</span></div>', elem_id="brand")
        status_md = gr.HTML(status(), elem_id="status")
        with gr.Row(elem_id="controls"):
            load_btn = gr.Button("Load", size="sm", min_width=0)
            unload_btn = gr.Button("Unload", size="sm", min_width=0)
            refresh_btn = gr.Button("↻", size="sm", min_width=0, elem_id="refresh-btn")
            quit_btn = gr.Button("Quit", variant="stop", size="sm", min_width=0)

    with gr.Tabs(elem_id="main-tabs"):
        with gr.Tab("Image"):
            with gr.Row(equal_height=False):
                with gr.Column():
                    in_img = gr.Image(type="pil", label="Input", image_mode="RGB", height=420)
                    size1 = gr.Radio(SIZE_CHOICES, value=1024, label="Processing size", info=SIZE_INFO)
                    run_img = gr.Button("Remove background", variant="primary")
                with gr.Column():
                    out_fg = gr.Image(type="pil", label="Cutout", format="png", image_mode="RGBA",
                                      height=420, elem_classes="checker",
                                      buttons=["fullscreen", "download"])
                    with gr.Accordion("Mask and download", open=False):
                        out_mask = gr.Image(type="pil", label="Mask", format="png", height=260,
                                            buttons=["fullscreen"])
                        img_file = gr.File(label="Full-resolution PNG")
            img_info = gr.Markdown(elem_classes="info-line")

            img_src = gr.State(None)  # original image + current mask, for touch-up
            with gr.Accordion("Touch up", open=False, elem_id="touchup"):
                gr.Markdown(
                    "Kept areas show in full colour; removed areas are dimmed. "
                    "Roughly paint <b style='color:#ff3b30'>red</b> inside anything that should go and "
                    "<b style='color:#34c759'>green</b> inside anything that should stay, then **Apply**; "
                    "with *Snap to edges* on, each stroke spreads to the nearest edge. "
                    "Zoom with the + / − buttons at the top right, and use the hand tool to move around.",
                    elem_classes="info-line",
                )
                editor = gr.ImageEditor(
                    type="pil",
                    label="Touch up",
                    show_label=False,
                    sources=(),
                    transforms=(),
                    brush=gr.Brush(colors=[REMOVE_COLOR, RESTORE_COLOR], default_color=REMOVE_COLOR,
                                   color_mode="fixed", default_size=24),
                    eraser=gr.Eraser(default_size=24),
                    layers=gr.LayerOptions(allow_additional_layers=False, layers=["Touch-up"]),
                    height=640,
                    format="webp",  # much faster for the browser to encode than PNG
                    buttons=["fullscreen"],
                )
                with gr.Row(elem_id="touchup-actions"):
                    snap = gr.Checkbox(value=True, label="Snap to edges",
                                       info="Strokes grow out to the nearest edge in the photo. Turn off to paint exactly.")
                    reset_btn = gr.Button("Clear strokes", size="sm")
                    apply_btn = gr.Button("Apply touch-up", variant="primary", size="sm")

        with gr.Tab("Folder"):
            with gr.Row():
                in_dir = gr.Textbox(label="Input folder", placeholder=r"D:\Photos\products")
                out_dir = gr.Textbox(label="Output folder", placeholder=r"blank = <input>\ben3_output")
            with gr.Row():
                size2 = gr.Radio(SIZE_CHOICES, value=1024, label="Processing size", info=SIZE_INFO, scale=3)
                masks = gr.Checkbox(value=False, label="Also save masks", scale=1)
            run_dir = gr.Button("Process folder", variant="primary")
            dir_log = gr.Textbox(label="Log", lines=12, elem_classes="mono")

        with gr.Tab("Video"):
            with gr.Row(equal_height=False):
                with gr.Column():
                    in_vid = gr.Video(label="Input video", height=320)
                    with gr.Row():
                        mode = gr.Radio(["Transparent WebM", "Solid background MP4"], value="Transparent WebM", label="Output")
                        color = gr.ColorPicker(value="#00ff00", label="Background colour (MP4)")
                    vbatch = gr.Slider(1, 16, value=4, step=1, label="Frames per batch", info="Higher = faster, more VRAM")
                    size3 = gr.Radio(SIZE_CHOICES, value=1024, label="Processing size")
                    audio = gr.Checkbox(value=True, label="Keep audio")
                    run_vid = gr.Button("Process video", variant="primary")
                with gr.Column():
                    out_vid = gr.Video(label="Preview (MP4 only)", height=320)
                    vid_file = gr.File(label="Download")
                    vid_info = gr.Markdown(elem_classes="info-line")

    with gr.Accordion("Settings", open=False, elem_id="settings"):
        idle = gr.Number(value=_idle_minutes, label="Auto-unload after idle (minutes, 0 = off)",
                         precision=0, minimum=0)

    load_btn.click(load_model, outputs=status_md)
    unload_btn.click(unload_model, outputs=status_md)
    refresh_btn.click(status, outputs=status_md)
    idle.change(set_idle, inputs=idle, outputs=status_md)
    quit_btn.click(quit_app, outputs=status_md)
    run_img.click(process_image, [in_img, size1],
                  [out_fg, out_mask, img_file, img_info, status_md, img_src])
    # Touch-up runs on the CPU, so it doesn't need the one-at-a-time GPU queue.
    apply_btn.click(apply_touchup, [editor, img_src, snap], [out_fg, out_mask, img_file, img_info, img_src],
                    concurrency_limit=None)
    # The editor is refreshed by its own event whenever the source changes. Updating
    # it from the same event (or a .then of one) that reads it leaves it stuck.
    img_src.change(reset_touchup, img_src, editor, concurrency_limit=None,
                   trigger_mode="always_last", show_progress="hidden")
    reset_btn.click(reset_touchup, img_src, editor, concurrency_limit=None)
    run_dir.click(process_folder, [in_dir, out_dir, size2, masks], [dir_log, status_md])
    run_vid.click(process_video, [in_vid, mode, color, vbatch, size3, audio], [out_vid, vid_file, vid_info, status_md])


def main():
    browser_mode = "--browser" in sys.argv
    threading.Thread(target=_idle_watcher, daemon=True).start()
    demo.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1",
        inbrowser=browser_mode,
        prevent_thread_lock=not browser_mode,
        quiet=not browser_mode,
        allowed_paths=[str(OUTPUT_DIR)],
        theme=THEME,
        css_paths=[CSS_PATH],
        footer_links=[],
        favicon_path=str(ROOT / "assets" / "ben3.png"),
    )
    if browser_mode:
        return

    if sys.platform == "win32":
        # Own taskbar identity, so Windows shows the BEN3 icon instead of Python's.
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("BEN3.BackgroundRemoval.Local")

    import webview

    global _window
    webview.settings["ALLOW_DOWNLOADS"] = True  # so "Download" links save files
    _window = webview.create_window(
        "BEN3 Background Removal",
        demo.local_url,
        width=1280,
        height=860,
        min_size=(900, 640),
        background_color="#18181b",
        text_select=True,
    )
    _window.events.closed += shutdown  # X button, Alt+F4, or Quit
    try:
        webview.start(private_mode=False, storage_path=str(ROOT / "models" / "webview"),
                      icon=str(ICON_PATH))
    finally:
        shutdown()  # in case the GUI loop exits without firing "closed"


if __name__ == "__main__":
    main()
