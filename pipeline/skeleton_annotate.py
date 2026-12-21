from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import pretty_midi
from music21 import key as m21key, note as m21note, pitch as m21pitch, roman as m21roman, stream as m21stream

GRID_PER_BEAT = 4  # VT uses 16 beat positions per bar
MAJOR_TRIADS = ["I", "ii", "iii", "IV", "V", "vi", "viio"]
MINOR_TRIADS = ["i", "iio", "III", "iv", "v", "V", "VI", "VII", "viio"]

BORROWED_MAJOR = ["v", "bVII", "iv", "bVI"]
BORROWED_MINOR = ["IV", "bII"]
BORROWED_MIN_SHARE = 0.10
BORROWED_PENALTY = 0.05

COMMON_FIGURES = {"I", "i", "IV", "iv", "V"}
DOMINANT_TRIADS = {"V", "viio"}
TONIC_TRIADS = {"I", "i"}

SEVENTH_MIN_SHARE = 0.10
KEY_FIT_TIE = 0.02

SEVENTH_TYPES = {
    ("major", 10): ("dominant-seventh", "7"),
    ("major", 11): ("major-seventh", "maj7"),
    ("minor", 10): ("minor-seventh", "m7"),
    ("minor", 11): ("minor-major-seventh", "mMaj7"),
    ("diminished", 10): ("half-diminished-seventh", "m7b5"),
    ("diminished", 9): ("diminished-seventh", "dim7"),
}
TRIAD_SUFFIX = {"major": "", "minor": "m", "diminished": "dim", "augmented": "aug"}


@dataclass
class Note:
    pitch: int
    start: float  # beats on the 16th grid
    end: float
    velocity: int


def load_theme(path: Path, max_bar: int | None = None) -> tuple[list[Note], dict]:
    pm = pretty_midi.PrettyMIDI(str(path))
    tpb = pm.resolution

    _, tempos = pm.get_tempo_changes()
    tempo = float(tempos[0]) if len(tempos) else 120.0

    if pm.time_signature_changes:
        ts = pm.time_signature_changes[0]
        numerator, denominator = ts.numerator, ts.denominator
    else:
        numerator, denominator = 4, 4

    if denominator != 4:
        raise ValueError("expected quarter-note time signature (x/4)")

    tracks = []
    notes = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        tracks.append(inst.name)

        for note in inst.notes:
            start = round(pm.time_to_tick(note.start) / tpb * GRID_PER_BEAT) / GRID_PER_BEAT
            end = round(pm.time_to_tick(note.end) / tpb * GRID_PER_BEAT) / GRID_PER_BEAT
            if start >= end:
                end = start + 1 / GRID_PER_BEAT
            notes.append(Note(note.pitch, start, end, note.velocity))

    if not notes:
        raise ValueError("no pitched notes found")

    offset = int(min(n.start for n in notes) // numerator) * numerator
    for note in notes:
        note.start -= offset
        note.end -= offset

    if max_bar is not None:
        max_beat = float(max_bar * numerator)
        notes = [n for n in notes if n.start < max_beat]
        for n in notes:
            if n.end > max_beat:
                n.end = max_beat

    notes.sort(key = lambda n: (n.start, -n.pitch))
    bars = int(-(-max(n.end for n in notes) // numerator))

    meta = {
        "source": path.name,
        "ticks_per_beat": tpb,
        "bpm": round(tempo, 2),
        "meter": f"{numerator}/{denominator}",
        "beats_per_bar": numerator,
        "bars": bars,
        "tracks": tracks,
    }
    return notes, meta


def extract_melody(notes: list[Note]) -> list[Note]:
    notes_map: dict[float, list[Note]] = defaultdict(list)
    for note in notes:
        notes_map[note.start].append(note)

    melody: list[Note] = []
    for t in sorted(notes_map):
        top = max(notes_map[t], key = lambda n: n.pitch)
        if melody and melody[-1].end > t and melody[-1].pitch > top.pitch:
            continue
        if melody and melody[-1].end > t:
            melody[-1] = Note(melody[-1].pitch, melody[-1].start, t, melody[-1].velocity)
        melody.append(top)

    return melody


def estimate_key(notes: list[Note]) -> tuple[m21key.Key, dict]:
    m21notes = m21stream.Stream()
    for note in notes:
        m21n = m21note.Note(note.pitch)
        m21n.quarterLength = max(note.end - note.start, 0.25)
        m21notes.insert(note.start, m21n)

    key = m21notes.analyze("key")
    alt = [
        {
            "tonic": a.tonic.name.replace("-", "b"),
            "mode": a.mode,
            "confidence": round(a.correlationCoefficient, 3),
        }
        for a in key.alternateInterpretations[:3]
    ]

    meta = {
        "tonic": key.tonic.name.replace("-", "b"),
        "mode": key.mode,
        "confidence": round(key.correlationCoefficient, 3),
        "alternatives": alt,
    }
    return key, meta


def build_candidates(key: m21key.Key) -> list[dict]:
    if key.mode == "major":
        diatonic, borrowed = MAJOR_TRIADS, BORROWED_MAJOR
    else:
        diatonic, borrowed = MINOR_TRIADS, BORROWED_MINOR
    return [chord_info(f, key) for f in diatonic] + [chord_info(f, key, borrowed = True) for f in borrowed]


def get_sounding(notes: list[Note], t: float) -> list[Note]:
    return [n for n in notes if n.start <= t < n.end]


def refine_key(notes: list[Note], key: m21key.Key, meta: dict) -> tuple[m21key.Key, dict]:
    pcs = Counter()
    bass = Counter()
    for note in notes:
        pcs[note.pitch % 12] += max(note.end - note.start, 0.25)

    beat = 0.0
    end = max(note.end for note in notes)
    while beat < end:
        sounding = [note for note in notes if note.start <= beat < note.end]
        if sounding:
            bass_pc = min(sounding, key = lambda note: note.pitch).pitch % 12
            bass[bass_pc] += 2.0 if beat % 2 == 0 else 1.0
        beat += 1.0

    total = sum(pcs.values())
    bass_total = sum(bass.values()) or 1.0

    scored = []
    for cand in [meta] + meta["alternatives"]:
        k = m21key.Key(cand["tonic"].replace("b", "-"), cand["mode"])
        tonic = k.tonic.pitchClass
        steps = (0, 2, 4, 5, 7, 9, 11) if cand["mode"] == "major" else (0, 2, 3, 5, 7, 8, 10, 11)
        scale = {(tonic + step) % 12 for step in steps}

        fit = sum(w for pc, w in pcs.items() if pc in scale) / total
        third = (tonic + (4 if cand["mode"] == "major" else 3)) % 12
        support = (bass[tonic] + 0.5 * bass[(tonic + 7) % 12] + 0.3 * bass[third]) / bass_total
        scored.append((fit, support, k, cand))

    best = max(fit for fit, *_ in scored)
    close = [x for x in scored if x[0] >= best - KEY_FIT_TIE]
    fit, support, k, cand = max(close, key = lambda x: (x[1], x[0]))

    if cand is meta:
        return key, meta

    refined = {
        **meta,
        "tonic": cand["tonic"],
        "mode": cand["mode"],
        "refined_from": f"{meta['tonic']} {meta['mode']}",
        "scale_fit": round(fit, 3),
    }
    return k, refined


def base_figure(figure: str) -> str:
    if figure.endswith("/o7"):
        return figure[:-3] + "o"
    if figure.endswith("o7"):
        return figure[:-1]
    if figure.endswith("7"):
        return figure[:-1]
    return figure


def chord_info(figure: str, key: m21key.Key, borrowed: bool = False) -> dict:
    roman = m21roman.RomanNumeral(figure, key)
    pitchset = sorted({p.pitchClass for p in roman.pitches})

    root = roman.root()
    root_name = root.name.replace("-", "b")
    triad_quality = roman.quality
    seventh_pc = roman.seventh.pitchClass if roman.isSeventh() else None

    if seventh_pc is not None:
        quality, suffix = SEVENTH_TYPES.get((triad_quality, (seventh_pc - root.pitchClass) % 12), ("seventh", "7"))
    else:
        quality, suffix = triad_quality, TRIAD_SUFFIX.get(triad_quality, "?")

    scale_pcs = {p.pitchClass for p in key.getScale().getPitches()}
    return {
        "figure": figure,
        "triad": base_figure(figure),
        "pcset": pitchset,
        "root_pc": root.pitchClass,
        "root": root_name,
        "triad_quality": triad_quality,
        "quality": quality,
        "symbol": root_name + suffix,
        "third_pc": roman.third.pitchClass,
        "fifth_pc": roman.fifth.pitchClass if roman.fifth else None,
        "seventh_pc": seventh_pc,
        "borrowed": borrowed,
        "chromatic_pcs": [pc for pc in pitchset if pc not in scale_pcs],
        "seventh_diatonic": None if seventh_pc is None else True,
    }


def window_weights(
    notes: list[Note],
    melody_ids: set[int],
    t0: float,
    t1: float,
    bass_pc: int | None,
) -> dict[int, float]:
    weights: dict[int, float] = defaultdict(float)

    for note in notes:
        overlap = min(note.end, t1) - max(note.start, t0)
        if overlap <= 0:
            continue

        factor = 0.6 if id(note) in melody_ids else 1.0
        if note.start == t0 or (note.start < t0 < note.end):
            factor *= 1.2
        weights[note.pitch % 12] += overlap * factor

    if bass_pc is not None:
        weights[bass_pc] += sum(weights.values()) * 0.25

    return weights


def score_chord(chord: dict, weights: dict[int, float], bass_pc: int | None) -> float:
    total = sum(weights.values()) or 1.0

    if chord["borrowed"]:
        chromatic_share = sum(weights.get(pc, 0) for pc in chord["chromatic_pcs"]) / total
        if chromatic_share < BORROWED_MIN_SHARE:
            return float("-inf")

    inside = sum(w for pc, w in weights.items() if pc in chord["pcset"])
    score = (inside - 0.7 * (total - inside)) / total

    if bass_pc == chord["root_pc"]:
        score += 0.15
    if chord["borrowed"]:
        score -= BORROWED_PENALTY
    elif chord["figure"] in COMMON_FIGURES:
        score += 0.05

    return score


def add_seventh(chord: dict, weights: dict[int, float], key: m21key.Key) -> dict:
    root = chord["root_pc"]
    options = [10, 11] if chord["triad_quality"] in ("major", "minor") else [10, 9]

    total = sum(weights.values()) or 1.0
    interval = max(options, key = lambda i: weights.get((root + i) % 12, 0))
    seventh_pc = (root + interval) % 12

    if weights.get(seventh_pc, 0) < SEVENTH_MIN_SHARE * total:
        return chord

    quality, suffix = SEVENTH_TYPES.get((chord["triad_quality"], interval), ("seventh", "7"))
    figure = chord["figure"]
    if figure.endswith("o"):
        figure = figure[:-1] + ("/o7" if interval == 10 else "o7")
    else:
        figure = figure + "7"

    diatonic_seventh = m21roman.RomanNumeral(figure, key).seventh.pitchClass
    return {
        **chord,
        "figure": figure,
        "pcset": sorted(set(chord["pcset"]) | {seventh_pc}),
        "seventh_pc": seventh_pc,
        "quality": quality,
        "symbol": chord["root"] + suffix,
        "seventh_diatonic": diatonic_seventh == seventh_pc,
    }


def position(beat: float, beats_per_bar: int) -> tuple[int, float]:
    bar = int(beat // beats_per_bar) + 1
    return bar, round(beat - (bar - 1) * beats_per_bar + 1, 4)


def name_of(midi_pitch: int) -> str:
    return m21pitch.Pitch(midi = midi_pitch).nameWithOctave.replace("-", "b")


def inversion_of(chord: dict, bass_pc: int | None) -> str:
    if bass_pc is None or bass_pc == chord["root_pc"]:
        return "root"
    if bass_pc == chord["third_pc"]:
        return "first"
    if bass_pc == chord["fifth_pc"]:
        return "second"
    if bass_pc == chord["seventh_pc"]:
        return "third"
    return "other"


def no_chord_window(bar: int, beat: float, window_beats: int) -> dict:
    return {
        "bar": bar,
        "beat": beat,
        "duration_beats": window_beats,
        "roman": "N.C.",
        "triad": "N.C.",
        "chord": "N.C.",
        "root": None,
        "quality": None,
        "borrowed": False,
        "seventh_diatonic": None,
        "inversion": None,
        "bass": None,
        "chord_pcs": [],
        "confidence": None,
        "margin": None,
    }


def estimate_harmony(
    notes: list[Note],
    melody: list[Note],
    key: m21key.Key,
    meta: dict,
    window_beats: int,
    override = None,
) -> list[dict]:
    templates = build_candidates(key)
    melody_ids = {id(n) for n in melody}

    windows = []
    total_beats = meta["bars"] * meta["beats_per_bar"]
    for i, t0 in enumerate(range(0, total_beats, window_beats)):
        low = get_sounding(notes, float(t0))
        bass_note = min(low, key = lambda n: n.pitch).pitch if low else None
        bass_pc = bass_note % 12 if bass_note is not None else None

        weights = window_weights(notes, melody_ids, t0, t0 + window_beats, bass_pc)
        bar, beat = position(t0, meta["beats_per_bar"])

        is_nc = (override[i] == "N.C.") if override is not None else not weights
        if is_nc:
            windows.append(no_chord_window(bar, beat, window_beats))
            continue

        if override is not None:
            best = chord_info(override[i], key)
            confidence = None
            margin = None
        else:
            scored = sorted(
                ((score_chord(t, weights, bass_pc), t) for t in templates),
                key = lambda x: x[0],
                reverse = True,
            )
            confidence = round(max(0.0, min(1.0, scored[0][0])), 3)
            margin = round(scored[0][0] - scored[1][0], 3)
            best = add_seventh(scored[0][1], weights, key)

        windows.append({
            "bar": bar,
            "beat": beat,
            "duration_beats": window_beats,
            "roman": best["figure"],
            "triad": best["triad"],
            "chord": best["symbol"],
            "root": best["root"],
            "quality": best["quality"],
            "borrowed": best["borrowed"],
            "seventh_diatonic": best["seventh_diatonic"],
            "inversion": inversion_of(best, bass_pc),
            "bass": name_of(bass_note) if bass_note is not None else None,
            "chord_pcs": best["pcset"],
            "confidence": confidence,
            "margin": margin,
        })

    return windows


def detect_cadences(harmony, melody, k, meta, phrase_bars) -> list[dict]:
    tonic_pc = k.tonic.pitchClass
    windows_per_bar = meta["beats_per_bar"] // harmony[0]["duration_beats"] or 1

    cadences = []
    for start in range(1, meta["bars"] + 1, phrase_bars):
        end = min(start + phrase_bars - 1, meta["bars"])
        last_idx = end * windows_per_bar - 1
        if last_idx < 1 or last_idx >= len(harmony):
            continue

        last_h = harmony[last_idx]
        j = last_idx - 1
        while j > (start - 1) * windows_per_bar and harmony[j]["triad"] in (last_h["triad"], "N.C."):
            j -= 1

        prev_h = harmony[j]
        phrase_melody = [n for n in melody if n.start < end * meta["beats_per_bar"]]
        if not phrase_melody:
            continue

        p, l = prev_h["triad"], last_h["triad"]
        if p in DOMINANT_TRIADS and l in TONIC_TRIADS:
            perfect = (
                last_h["inversion"] == "root"
                and prev_h["inversion"] == "root"
                and phrase_melody[-1].pitch % 12 == tonic_pc
                and p != "viio"
            )
            ctype = "PAC" if perfect else "IAC"
        elif l == "V":
            ctype = "HC"
        elif p == "V" and l in {"vi", "VI"}:
            ctype = "deceptive"
        elif p in {"IV", "iv"} and l in TONIC_TRIADS:
            ctype = "plagal"
        else:
            ctype = "none"

        cadences.append({
            "bar": end,
            "type": ctype,
            "progression": [prev_h["roman"], last_h["roman"]],
        })

    return cadences


def note_range(notes: list[Note], melody: list[Note], meta: dict) -> dict:
    bass = []
    for b in range(meta["bars"] * meta["beats_per_bar"]):
        active = get_sounding(notes, float(b))
        if active:
            bass.append(min(active, key = lambda n: n.pitch).pitch)

    mel = [n.pitch for n in melody]
    return {
        "melody": {"low": min(mel), "high": max(mel)},
        "bass": {"low": min(bass), "high": max(bass)},
    }


def annotate_notes(
    notes: list[Note],
    meta: dict,
    phrase_bars: int = 4,
    window_beats: int | None = None,
    chords_override: list[str] | None = None,
    key_override: m21key.Key | None = None,
    key_refine_below: float | None = None,
) -> dict:
    bpb = meta["beats_per_bar"]
    window_beats = window_beats or (2 if bpb == 4 else bpb)
    melody = extract_melody(notes)

    if key_override is not None:
        key = key_override
        key_info = {
            "tonic": key.tonic.name.replace("-", "b"),
            "mode": key.mode,
            "confidence": None,
            "alternatives": [],
        }
    else:
        key, key_info = estimate_key(notes)
        if key_refine_below is not None and key_info["confidence"] < key_refine_below:
            key, key_info = refine_key(notes, key, key_info)

    n_windows = meta["bars"] * bpb // window_beats
    if chords_override is not None and len(chords_override) != n_windows:
        raise ValueError(f"chords_override has {len(chords_override)} chords")

    harmony = estimate_harmony(notes, melody, key, meta, window_beats, chords_override)

    return {
        "source": meta["source"],
        "ticks_per_beat": meta["ticks_per_beat"],
        "bpm": meta["bpm"],
        "meter": meta["meter"],
        "bars": meta["bars"],
        "key": key_info,
        "harmony": harmony,
        "cadences": detect_cadences(harmony, melody, key, meta, phrase_bars),
        "range": note_range(notes, melody, meta),
    }


def skeleton_annotate(
    path: Path,
    phrase_bars: int = 4,
    window_beats: int | None = None,
    chords_override: list[str] | None = None,
    max_bar: int | None = None,
    key_refine_below: float | None = None,
) -> dict:
    notes, meta = load_theme(path, max_bar)
    return annotate_notes(
        notes,
        meta,
        phrase_bars,
        window_beats,
        chords_override,
        key_refine_below = key_refine_below,
    )
