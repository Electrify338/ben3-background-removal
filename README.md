# BEN3 Background Removal (local)

A small local desktop app around [PramaLLC/BEN3](https://github.com/PramaLLC/BEN3), an open-source
image and video background-removal model. It runs entirely on your own GPU, opens in its own window
(not a browser tab), and has three modes:

- **Image**: one image in, a transparent PNG cutout and its mask out. Open the cutout full screen
  to inspect it, fix anything the model missed with **✎ Edit**, and save it as PNG,
  WebP or JPG under any name (see below).
- **Folder**: batch-process every image in a folder, with rename patterns such as `product_{n:03}`.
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

### Inspecting a cutout

Hold **Ctrl and scroll** over the result to zoom in (up to 32×) around the mouse pointer, drag to
move around while zoomed, and double-click to go back to the full view. A new result always opens
unzoomed. The full-screen button in the result's corner works too. In edit mode, **Ctrl + scroll** zooms the editor
the same way, and plain scrolling moves around.

### Editing a cutout

Click **✎ Edit** above the result. The preview turns into an editor in place: the original photo,
with the kept parts in full colour and the removed parts dimmed. Pick the **green** (keep) or
**red** (remove) brush.

- **Circle an area to smart-select it.** A green loop runs BEN3 again on just that area, zoomed in
  so it sees more detail, and adds what it finds (handy for a missed hand, strap or handle). A red
  loop erases everything inside it with a soft edge. The loop doesn't have to be perfectly closed:
  as soon as it counts as closed, it turns into a dashed outline with a *Smart select* tag, so you
  know it will select the area rather than paint.
- **Paint** (strokes that don't enclose anything) to fix details. With **Snap paint to edges** on,
  each stroke grows out to the nearest real edge in the photo (OpenCV GrabCut, then a guided filter
  so the edge stays soft). Turn it off to paint exactly what you draw.
- **Ctrl + scroll** zooms around the mouse pointer (or use the **+ / −** buttons). Scroll or use the
  hand tool to move around.
- Click **Apply**, repeat as needed, then **✓ Done** to go back to the preview. **Clear** throws
  away strokes you haven't applied yet. Each apply is also saved as `*_edited.png` in `output/`.

### Saving

Every result is saved straight away to `output/{name}_cutout.png`. Under **Save** you can export it
again with your own settings:

- **File name** pattern: `{name}` (the original file name), `{date}` and `{time}`.
- **Format**: PNG or WebP (both transparent), or JPG on a background colour you choose.
- **Folder**, and whether to save the mask alongside.
- **Save to folder** writes the file. **Download** gives you the same file through the browser.

In the **Folder** tab, **Rename to** takes the same pattern plus `{n}`, a running number starting
wherever you like (`{n:03}` gives `001`, `002` and so on). For example, `product_{n:03}` turns a
folder of photos into `product_001.png`, `product_002.png` and so on. The format choice works the
same way here.

### In your browser instead

Double-click **`Start BEN3 (browser).vbs`** to get the same app as a tab in your normal browser at
http://127.0.0.1:7860, still with no console. Closing the tab does **not** stop it, so use **Quit**
when you're done to unload the model and end the process. Running the launcher again while BEN3 is
already open just opens another tab instead of starting a second copy. If the copy that's running is
older than the code on disk (say, after a `git pull`), the launcher closes it and starts the new one.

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
| `touchup.py` | Editing: smart select (loops) and edge-snapping paint (GrabCut and a guided filter) |
| `saving.py` | Export formats (PNG, WebP, JPG) and file-name patterns |
| `assets/` | App icon (`ben3.ico`, `ben3.png`) and `make_icon.py`, which draws it |
| `select_hint.js` | Shows the dashed smart-select outline while you draw a loop in the editor |
| `zoom.js` | Ctrl + mouse wheel zoom on the result preview and in the editor |
| `ui.css` | Layout and styling for the header, status pill, tabs and checkerboard preview |
| `ben3_loader.py` | Loads BEN3 under transformers 5.x (see above) |
| `Start BEN3.vbs` | Windows launcher with no console window |
| `Start BEN3.bat` | Same, as a batch file |
| `Start BEN3 (browser).vbs` | Runs it in your browser instead of its own window |
| `requirements.txt` | Python dependencies, apart from torch and BEN3 |

`.venv/`, `models/`, `output/`, `test/`, `downloads/` and `*.log` are local only and are not
committed.

## License

This app is released under the [MIT License](LICENSE).

It uses [BEN3](https://github.com/PramaLLC/BEN3) by Prama LLC, which is also MIT-licensed. The
model weights are downloaded from Hugging Face at first run and are not part of this repository.
