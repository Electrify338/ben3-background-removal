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

Double-click **`Start BEN3.vbs`** (or `Start BEN3.bat`). To get the app icon, make a shortcut
(right-click `Start BEN3.vbs`, then *Create shortcut*, and pick `assets\ben3.ico` under *Change Icon*),
or run the PowerShell command at the end of this section. The app opens in its own 1280×860 window
with no console window.

**Closing the window (X or Alt+F4) unloads the model, frees VRAM and ends the process completely.**
The **Quit** button does the same. **Unload** frees VRAM but keeps the window open.

The window is [pywebview](https://pywebview.flowrl.com/), which uses the Edge WebView2 runtime
already built into Windows 11, so the extra download is small. Because there's no console, output
and errors go to `ben3.log` in the project folder.

### Touching up a cutout

After removing a background, open **Touch up** below the result. It shows the original photo, with
the parts that will be kept in full colour and the removed parts dimmed.

- Roughly paint **red** inside anything that should be removed, and **green** inside anything that
  should be kept. You don't need to trace the edge.
- With **Snap to edges** on (the default), each stroke spreads out to the nearest real edge in the
  photo, up to about 2.5% of the image width away. This uses OpenCV GrabCut, and a guided filter then
  softens the new edge so it blends with the model's mask. Areas your strokes don't reach are never
  changed. Turn it off to paint exactly what you draw.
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

# Desktop shortcut with the BEN3 icon (run from the project folder)
$s = (New-Object -ComObject WScript.Shell).CreateShortcut("$env:USERPROFILE\Desktop\BEN3.lnk")
$s.TargetPath = "$PWD\.venv\Scripts\pythonw.exe"; $s.Arguments = "`"$PWD\app.py`""
$s.WorkingDirectory = "$PWD"; $s.IconLocation = "$PWD\assets\ben3.ico,0"; $s.Save()
```

## Files

| File | Purpose |
| --- | --- |
| `app.py` | The app: model management, the image, folder and video tabs, the theme and the desktop window |
| `touchup.py` | Edge-aware touch-up: grows strokes to real edges (GrabCut and a guided filter) |
| `assets/` | App icon (`ben3.ico`, `ben3.png`) and `make_icon.py`, which draws it |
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
