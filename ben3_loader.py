"""Load BEN3 with transformers 5.x.

The published ben3.pth was saved with transformers 4.x, where the DINOv3
encoder's blocks live at `encoder.layer.N`. In transformers 5.x they moved to
`encoder.model.layer.N`. Weights and maths are identical, so we rename the keys
once and cache a converted copy next to the downloaded model.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).parent
os.environ.setdefault("HF_HOME", str(ROOT / "models"))

import torch
from huggingface_hub import hf_hub_download

from ben3 import BEN3

CONVERTED = ROOT / "models" / "ben3_transformers5.pth"


def _converted_checkpoint() -> Path:
    if CONVERTED.exists():
        return CONVERTED
    original = hf_hub_download("PramaLLC/BEN3", "ben3.pth")
    state = torch.load(original, map_location="cpu", weights_only=True)
    fixed = {
        ("encoder.model.layer." + k[len("encoder.layer."):] if k.startswith("encoder.layer.") else k): v
        for k, v in state.items()
    }
    torch.save(fixed, CONVERTED)
    return CONVERTED


def load_ben3(device: str | None = None, **kwargs) -> BEN3:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        return BEN3(checkpoint_path=str(_converted_checkpoint()), device=device, **kwargs)
    except RuntimeError:
        # transformers 4.x layout: the original file loads as-is
        return BEN3(checkpoint_path=hf_hub_download("PramaLLC/BEN3", "ben3.pth"), device=device, **kwargs)
