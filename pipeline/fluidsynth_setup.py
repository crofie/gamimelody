import os

from paths import FLUIDSYNTH_BIN

# must be imported before pretty_midi so pyfluidsynth finds the dll on Windows
if FLUIDSYNTH_BIN.exists():
    os.environ["PATH"] = str(FLUIDSYNTH_BIN) + os.pathsep + os.environ["PATH"]

SAMPLE_RATE = 44100
