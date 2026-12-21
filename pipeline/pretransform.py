import warnings
from dataclasses import dataclass
from pathlib import Path

import pretty_midi
from music21 import key as m21key

from skeleton_annotate import (
    DOMINANT_TRIADS,
    Note,
    annotate_notes,
    estimate_key,
    extract_melody,
    load_theme,
    refine_key,
)

WINDOW_BEATS = 2
KEY_REFINE_BELOW = 0.7
MIN_MODE_NOTES = 4
VT_TICKS_PER_BEAT = 480

MAJOR_TO_MINOR = {
    "I": "i", "ii": "iio", "iii": "III", "IV": "iv", "V": "V", "vi": "VI",
    "viio": "viio", "v": "v", "bVII": "VII", "iv": "iv", "bVI": "VI",
}
MINOR_TO_MAJOR = {
    "i": "I", "iio": "ii", "III": "iii", "iv": "IV", "v": "V", "V": "V",
    "VI": "vi", "VII": "viio", "viio": "viio", "IV": "IV",
}


@dataclass
class Transformed:
    notes: list[Note]
    meta: dict
    key: m21key.Key
    mode_notes: int


def window_of(harmony: list[dict], t: float) -> dict:
    idx = min(int(t // WINDOW_BEATS), len(harmony) - 1)
    return harmony[idx]


def theme_key(notes: list[Note]) -> m21key.Key:
    key, info = estimate_key(notes)
    if info["confidence"] < KEY_REFINE_BELOW:
        key, _ = refine_key(notes, key, info)
    return key


def dominant_at(t: float, harmony: list[dict]) -> bool:
    return window_of(harmony, t)["triad"] in DOMINANT_TRIADS


def shift_to_minor(note: Note, degree: int, next_in_melody: dict, harmony: list[dict]) -> int:
    if degree == 4:
        return -1

    if degree == 11:
        return 0 if dominant_at(note.start, harmony) else -1

    if degree == 9:
        nxt = next_in_melody.get((note.pitch, note.start))
        if nxt is not None and nxt.pitch - note.pitch == 2 and dominant_at(nxt.start, harmony):
            return 0
        return -1

    return 0


def shift_to_major(degree: int) -> int:
    if degree in (3, 8, 10):
        return 1
    return 0


def change_mode(notes: list[Note], meta: dict, target_mode: str, key: m21key.Key) -> Transformed:
    harmony = annotate_notes(notes, meta, window_beats = WINDOW_BEATS, key_override = key)["harmony"]
    tonic = key.tonic.pitchClass
    table = MAJOR_TO_MINOR if target_mode == "minor" else MINOR_TO_MAJOR

    melody = extract_melody(notes)
    next_in_melody = {}
    for i in range(len(melody) - 1):
        m = melody[i]
        next_in_melody[(m.pitch, m.start)] = melody[i + 1]

    new_notes = []
    mode_notes = 0
    for n in notes:
        h = window_of(harmony, n.start)
        degree = (n.pitch - tonic) % 12

        if h["triad"] not in table:
            shift = 0
        elif target_mode == "minor":
            shift = shift_to_minor(n, degree, next_in_melody, harmony)
        else:
            shift = shift_to_major(degree)

        new_notes.append(Note(n.pitch + shift, n.start, n.end, n.velocity))
        if shift and degree in (3, 4, 8, 9):
            mode_notes += 1

    if mode_notes < MIN_MODE_NOTES:
        warnings.warn(f"{meta['source']}: only {mode_notes} 3rd/6th degrees change")

    new_meta = {**meta, "source": f"{Path(meta['source']).stem}_{target_mode}.mid"}
    new_notes.sort(key = lambda n: (n.start, -n.pitch))
    new_key = m21key.Key(key.tonic.name, target_mode)
    return Transformed(new_notes, new_meta, new_key, mode_notes)


def write_theme(notes: list[Note], meta: dict, path: Path) -> None:
    pm = pretty_midi.PrettyMIDI(resolution = VT_TICKS_PER_BEAT, initial_tempo = meta["bpm"])
    pm.time_signature_changes.append(pretty_midi.TimeSignature(meta["beats_per_bar"], 4, 0.0))

    piano = pretty_midi.Instrument(program = 0, name = "Piano")
    sec_per_beat = 60.0 / meta["bpm"]
    for n in sorted(notes, key = lambda n: (n.start, n.pitch)):
        piano.notes.append(pretty_midi.Note(
            velocity = int(n.velocity),
            pitch = int(n.pitch),
            start = n.start * sec_per_beat,
            end = n.end * sec_per_beat,
        ))

    pm.instruments.append(piano)
    pm.write(str(path))


def flip_mode(theme: Path, out_dir: Path) -> tuple[Path, str, str, int]:
    notes, meta = load_theme(theme)
    key = theme_key(notes)
    target = "major" if key.mode == "minor" else "minor"

    result = change_mode(notes, meta, target, key)
    out_dir.mkdir(parents = True, exist_ok = True)
    path = out_dir / result.meta["source"]
    write_theme(result.notes, result.meta, path)
    return path, key.mode, target, result.mode_notes
