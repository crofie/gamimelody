import subprocess
from pathlib import Path

import fluidsynth_setup  # must come before pretty_midi
import numpy as np
import pretty_midi

from paths import SOUNDFONT

SR = fluidsynth_setup.SAMPLE_RATE


def write_mp3(audio: np.ndarray, target: Path) -> None:
    peak = np.abs(audio).max()
    if peak > 0:
        audio = audio / peak * 0.9

    pcm = (audio * 32767).astype(np.int16).tobytes()
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "-",
        "-c:a", "libmp3lame", "-b:a", "128k", str(target),
    ]
    subprocess.run(cmd, input = pcm, check = True)


def write_theme(theme_path: Path, target: Path, soundfont: Path = SOUNDFONT) -> None:
    midi = pretty_midi.PrettyMIDI(str(theme_path))
    audio = midi.fluidsynth(fs = SR, synthesizer = str(soundfont))
    write_mp3(audio, target)


def write_version(
    midi_path: Path,
    theme_bars: int,
    target: Path,
    soundfont: Path = SOUNDFONT,
) -> float:
    midi = pretty_midi.PrettyMIDI(str(midi_path))
    audio = midi.fluidsynth(fs = SR, synthesizer = str(soundfont))

    cut_sec = midi.tick_to_time(theme_bars * 4 * midi.resolution)
    audio = audio[int(cut_sec * SR):]
    write_mp3(audio, target)
    return len(audio) / SR
