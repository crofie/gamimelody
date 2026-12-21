import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

VT_DIR = Path(os.environ.get("GAMIMELODY_VT_DIR", ROOT / "Variation-Transformer"))
VT_MODEL = Path(os.environ.get(
    "GAMIMELODY_VT_MODEL",
    VT_DIR / "trained_models" / "VaTr_vgmidi_epoch_10.pth",
))
FLUIDSYNTH_BIN = Path(os.environ.get(
    "GAMIMELODY_FLUIDSYNTH_BIN",
    ROOT / "tools" / "fluidsynth" / "fluidsynth-v2.6.3-win10-x64-cpp11" / "bin",
))
SOUNDFONT = Path(os.environ.get(
    "GAMIMELODY_SOUNDFONT",
    ROOT / "soundfonts" / "GeneralUser-GS.sf2",
))
SCENES = Path(__file__).resolve().parent / "scenes.json"
