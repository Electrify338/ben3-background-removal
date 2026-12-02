# BEN3 Background Removal (local)

A small local desktop app around [PramaLLC/BEN3](https://github.com/PramaLLC/BEN3), an open-source
image and video background-removal model. It runs entirely on your own GPU, opens in its own window
(not a browser tab), and has three modes:

- **Image**: one image in, a transparent PNG cutout and its mask out. Open the cutout full screen
  to inspect it, then fix anything the model missed under **Touch up** (see below).
- **Folder**: batch-process every image in a folder.
- **Video**: transparent WebM, or MP4 on a solid colour, with optional audio.

The model only uses VRAM while it's loaded. The header has **Load** and **Unload** buttons, a live
VRAM readout, and **Quit**. The model also unloads itself after a set number of idle minutes
(under *Settings*). You can choose a processing size of 1024, 1536 or 2048; 1024 is what the model
was trained on. Results are saved to `output/`.

Tested on Windows 11 with an RTX 5070 Ti (12 GB), Python 3.13, torch 2.11.0+cu128, transformers 5.25
and Gradio 6.33. A 4K image takes about 0.3 s at size 1024.

## Setup

```powershell
# 1. Virtual environment (Python 3.13)
py -3.13 -m venv .venv
.venv\Scripts\activate

# 2. PyTorch with CUDA 12.8 (needed for RTX 50-series GPUs)
pip install torch --index-url https://download.pytorch.org/whl/cu128

# 3. Other dependencies
pip install -r requirements.txt

# 4. BEN3 itself. --no-deps stops it from replacing the CUDA torch build above.
pip install --no-deps git+https://github.com/PramaLLC/BEN3.git
```

On the first run, the weights (about 0.9 GB) download from Hugging Face into `models/`, because
`HF_HOME` points there.

### Why `ben3_loader.py` exists

The published `ben3.pth` checkpoint was saved with transformers 4.x, where the DINOv3 encoder blocks
are named `encoder.layer.N`. transformers 5.x renamed them to `encoder.model.layer.N`, so the
checkpoint no longer loads. `ben3_loader.py` renames those keys once and caches the converted
weights in `models/ben3_transformers5.pth`. The weights and maths are unchanged. With transformers
4.x it falls back to the original file.

## Run

Double-click **`Start BEN3.vbs`** (or `Start BEN3.bat`). The app opens in its own 1280×860 window
with no console window.

**Closing the window (X or Alt+F4) unloads the model, frees VRAM and ends the process completely.**
The **Quit** button does the same. **Unload** frees VRAM but keeps the window open.

The window is [pywebview](https://pywebview.flowrl.com/), which uses the Edge WebView2 runtime
already built into Windows 11, so the extra download is small. Because there's no console, output
and errors go to `ben3.log` in the project folder.

### Touching up a cutout

After removing a background, open **Touch up** below the result. It shows the original photo, with
the parts that will be kept in full colour and the removed parts dimmed.

- Paint **red** over anything that should be removed, and **green** over anything that should be kept.
- Zoom with the **+ / −** buttons at the top right of the editor, and use the hand tool to move around.
- Click **Apply touch-up**. The mask is edited at full resolution and saved next to the original as
  `*_edited.png` (plus `*_edited_mask.png`). You can repeat this as many times as you need.
- **Clear strokes** throws away strokes you haven't applied yet.

Other ways to run it:

```powershell
# With a visible console, for troubleshooting
.venv\Scripts\python.exe app.py

# Old behaviour: serve on http://127.0.0.1:7860 and open a browser tab
.venv\Scripts\python.exe app.py --browser
```

## Files

| File | Purpose |
| --- | --- |
| `app.py` | The app: model management, the image, folder and video tabs, the theme and the desktop window |
| `ui.css` | Layout and styling for the header, status pill, tabs and checkerboard preview |
| `ben3_loader.py` | Loads BEN3 under transformers 5.x (see above) |
| `Start BEN3.vbs` | Windows launcher with no console window |
| `Start BEN3.bat` | Same, as a batch file |
| `requirements.txt` | Python dependencies, apart from torch and BEN3 |

`.venv/`, `models/`, `output/`, `test/`, `downloads/` and `*.log` are local only and are not
committed.

## License

This app is released under the [MIT License](LICENSE).

It uses [BEN3](https://github.com/PramaLLC/BEN3) by Prama LLC, which is also MIT-licensed. The
model weights are downloaded from Hugging Face at first run and are not part of this repository.
