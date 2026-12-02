# BEN3 Background Removal (local)

A small local web app around [PramaLLC/BEN3](https://github.com/PramaLLC/BEN3), an open-source
image and video background-removal model. It runs entirely on your own GPU and has three modes:

- **Image**: one image in, a transparent PNG cutout and its mask out.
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

Double-click **`Start BEN3.bat`**, or run:

```powershell
.venv\Scripts\python.exe app.py
```

The app serves http://127.0.0.1:7860 and opens your browser. Click **Quit** in the page (or close
the console window) to stop it and free all VRAM.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | Gradio app: model management, the image, folder and video tabs, and the theme |
| `ui.css` | Layout and styling for the header, status pill, tabs and checkerboard preview |
| `ben3_loader.py` | Loads BEN3 under transformers 5.x (see above) |
| `Start BEN3.bat` | Windows launcher |
| `requirements.txt` | Python dependencies, apart from torch and BEN3 |

`.venv/`, `models/`, `output/`, `test/` and `downloads/` are local only and are not committed.
