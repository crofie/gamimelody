import statistics
from dataclasses import dataclass
from pathlib import Path

import pretty_midi

ONSET_TOLERANCE = 0.02  # seconds
MELODY_DROP = 12
MELODY_WINDOW = 6
VOICES = ("melody", "inner", "bass")
BASS_SPAN = 7
BASS_MEAN = 55

KICK = 36
SNARE = 38
HIHAT = 42
CRASH = 49
OPEN_HIHAT = 46
HIGH_TOM = 50
LOW_TOM = 45
TIMPANI_PROGRAM = 47
TIMPANI_RANGE = (40, 55)


@dataclass
class Voiced:
    note: pretty_midi.Note
    voice: str


def split_voices(notes: list[pretty_midi.Note], bar_of) -> list[Voiced]:
    notes = sorted(notes, key = lambda n: (n.start, -n.pitch))

    tops = []
    for n in notes:
        active = [m.pitch for m in notes if m.start <= n.start + ONSET_TOLERANCE and m.end > n.start + ONSET_TOLERANCE]
        if active:
            tops.append(max(active))
    tops.sort()

    # seed running melody register from upper quartile of top voice
    recent = [tops[3 * len(tops) // 4]] if tops else []
    out = []

    for n in notes:
        sounding = [m.pitch for m in notes if m.start <= n.start + ONSET_TOLERANCE and m.end > n.start + ONSET_TOLERANCE]
        if not sounding:
            sounding = [n.pitch]

        register = statistics.median(recent) if recent else None
        if n.pitch >= max(sounding) and (register is None or n.pitch >= register - MELODY_DROP):
            out.append(Voiced(n, "melody"))
            recent = (recent + [n.pitch])[-MELODY_WINDOW:]
        else:
            out.append(Voiced(n, "inner"))

    bars = {}
    for v in out:
        if v.voice != "melody":
            bars.setdefault(bar_of(v.note.start), []).append(v)

    for vs in bars.values():
        pitches = [v.note.pitch for v in vs]
        low, high = min(pitches), max(pitches)
        for v in vs:
            if high - low >= BASS_SPAN:
                v.voice = "bass" if v.note.pitch <= low + (high - low) / 3 else "inner"
            else:
                v.voice = "bass" if statistics.mean(pitches) < BASS_MEAN else "inner"

    return out


def fold(pitch: int, low: int, high: int) -> int:
    while pitch < low:
        pitch += 12
    while pitch > high:
        pitch -= 12
    return pitch


def build_voice(notes: list[pretty_midi.Note], spec: dict, end_time: float) -> tuple[pretty_midi.Instrument, int]:
    inst = pretty_midi.Instrument(program = spec["program"], name = spec.get("name", ""))
    low, high = spec["range"]
    notes = sorted(notes, key = lambda n: n.start)

    def count_outside(octaves: int) -> int:
        return sum(1 for n in notes if not low <= n.pitch + 12 * octaves <= high)

    best_oct = min((-2, -1, 0, 1, 2), key = lambda k: (count_outside(k), abs(k)))
    shift = 12 * best_oct

    folded = 0
    for i, n in enumerate(notes):
        pitch = fold(n.pitch + shift, low, high)
        if pitch != n.pitch + shift:
            folded += 1

        end = n.end
        if spec.get("legato"):
            later = [m.start for m in notes[i + 1:] if m.start > n.start + ONSET_TOLERANCE]
            next_start = later[0] if later else end_time
            end = max(end, min(next_start, n.start + spec.get("max_hold", 4.0)))

        vel = int(min(127, max(1, n.velocity + spec.get("velocity", 0))))
        inst.notes.append(pretty_midi.Note(vel, pitch, n.start, end))

    return inst, folded


def action_drums(drums: pretty_midi.Instrument, hit, bars: int, phrase: int) -> pretty_midi.Instrument:
    for bar in range(bars):
        b = bar * 4
        fill = (bar + 1) % phrase == 0

        if bar == 0:
            hit(CRASH, b, 95, 2)

        for beat, vel in ((0, 100), (1.5, 80), (2, 92)):
            hit(KICK, b + beat, vel)

        snare_beats = (1,) if fill else (1, 3)
        for beat in snare_beats:
            hit(SNARE, b + beat, 92)

        if fill:
            for k, pitch in enumerate((SNARE, SNARE, HIGH_TOM, LOW_TOM)):
                hit(pitch, b + 3 + k / 4, 72 + 8 * k, 0.2)

        for k in range(8):
            if fill and k >= 6:
                continue
            pitch = OPEN_HIHAT if k == 7 else HIHAT
            vel = 68 if k % 2 == 0 else 52
            hit(pitch, b + k / 2, vel, 0.2)

    return drums


def build_percussion(
    pm: pretty_midi.PrettyMIDI,
    first_bar: int,
    bars: int,
    spec: dict,
    bass: list[pretty_midi.Note],
) -> list[pretty_midi.Instrument]:
    def beat_time(beat: float) -> float:
        return pm.tick_to_time(int(round((first_bar * 4 + beat) * pm.resolution)))

    drums = pretty_midi.Instrument(program = 0, is_drum = True, name = "drums")
    timpani = pretty_midi.Instrument(program = TIMPANI_PROGRAM, name = "timpani")
    gain = spec.get("velocity", 0)

    def hit(pitch: int, beat: float, vel: int, length: float = 0.25) -> None:
        v = int(min(127, max(1, vel + gain)))
        drums.notes.append(pretty_midi.Note(v, pitch, beat_time(beat), beat_time(beat + length)))

    phrase = spec.get("phrase_bars", 4)
    if spec.get("pattern") == "action":
        return [action_drums(drums, hit, bars, phrase)]

    for bar in range(bars):
        b = bar * 4
        fill = (bar + 1) % phrase == 0

        if bar % phrase == 0:
            hit(CRASH, b, 100, 2)

        hit(KICK, b, 105)
        hit(KICK, b + 2, 95)

        snare_beats = (1,) if fill else (1, 3)
        for beat in snare_beats:
            hit(SNARE, b + beat, 95)

        if fill:
            for k in range(4):
                hit(SNARE, b + 3 + k / 4, 70 + 8 * k, 0.2)

        steps = spec.get("hihat", 8)
        for k in range(steps):
            pos = k * 4 / steps
            if fill and pos >= 3:
                continue
            vel = 70 if k % 2 == 0 else 55
            hit(HIHAT, b + pos, vel, 0.2)

        if spec.get("timpani"):
            start = beat_time(b)
            under = [
                n.pitch for n in bass
                if n.start <= start + ONSET_TOLERANCE and n.end > start + ONSET_TOLERANCE
            ]
            if not under:
                before = [n for n in bass if beat_time(b - 4) <= n.start < start]
                after = [n for n in bass if start <= n.start < beat_time(b + 4)]
                if before:
                    under = [max(before, key = lambda n: n.start).pitch]
                elif after:
                    under = [min(after, key = lambda n: n.start).pitch]

            if under:
                vel = int(min(127, 95 + gain))
                pitch = fold(min(under), *TIMPANI_RANGE)
                timpani.notes.append(pretty_midi.Note(vel, pitch, start, beat_time(b + 1)))

    out = [drums]
    if timpani.notes:
        out.append(timpani)
    return out


def build_pad(notes: list[pretty_midi.Note], bar_times: list[float], spec: dict) -> pretty_midi.Instrument:
    inst = pretty_midi.Instrument(program = spec["program"], name = spec.get("name", ""))
    low, high = spec["range"]

    for start, end in zip(bar_times, bar_times[1:]):
        weight = {}
        vels = []
        for n in notes:
            overlap = min(n.end, end) - max(n.start, start)
            if overlap > 0:
                pc = n.pitch % 12
                weight[pc] = weight.get(pc, 0.0) + overlap
                vels.append(n.velocity)

        if not weight:
            continue

        pcs = sorted(weight, key = lambda pc: -weight[pc])[:spec.get("notes", 3)]
        vel = int(min(127, max(1, statistics.mean(vels) + spec.get("velocity", 0))))
        for pc in pcs:
            pitch = low + (pc - low) % 12
            if pitch > high:
                pitch -= 12
            inst.notes.append(pretty_midi.Note(vel, pitch, start, end))

    return inst


def instrument_piece(src: Path, dst: Path, theme_bars: int, scene: dict) -> dict:
    pm = pretty_midi.PrettyMIDI(str(src))
    split = pm.tick_to_time(theme_bars * 4 * pm.resolution)
    notes = [n for i in pm.instruments for n in i.notes]

    theme = pretty_midi.Instrument(program = 0, name = "Theme piano")
    theme.notes = [n for n in notes if n.start < split - 1e-6]

    def bar_of(t: float) -> int:
        return int(pm.time_to_tick(t) // (4 * pm.resolution))

    var_notes = [n for n in notes if n.start >= split - 1e-6]
    voiced = split_voices(var_notes, bar_of)
    end_time = pm.get_end_time()

    report = {"notes": {}, "folded": {}}
    instruments = [theme]
    for voice in VOICES:
        part = [v.note for v in voiced if v.voice == voice]
        spec = scene["instrumentation"][voice]
        inst, folded = build_voice(part, spec, end_time)
        inst.name = f"{voice}: {spec.get('name', spec['program'])}"
        instruments.append(inst)
        report["notes"][voice] = len(part)
        report["folded"][voice] = folded

    extra = []
    if scene.get("pads"):
        res = pm.resolution
        bar_times = [pm.tick_to_time((theme_bars + b) * 4 * res) for b in range(theme_bars + 1)]
        for spec in scene["pads"]:
            pad = build_pad([v.note for v in voiced], bar_times, spec)
            pad.name = f"{spec.get('stem', 'inner')}: {spec.get('name', spec['program'])}"
            extra.append(pad)

    for voice, specs in scene.get("doubles", {}).items():
        part = [v.note for v in voiced if v.voice == voice]
        for spec in specs:
            inst, _ = build_voice(part, spec, end_time)
            inst.name = f"{voice}: {spec.get('name', spec['program'])}"
            extra.append(inst)

    melody = sorted((v.note for v in voiced if v.voice == "melody"), key = lambda n: n.start)
    report["melody_leaps"] = sum(1 for a, b in zip(melody, melody[1:]) if abs(b.pitch - a.pitch) > 12)

    if scene.get("percussion"):
        perc = build_percussion(pm, theme_bars, theme_bars, scene["percussion"], instruments[3].notes)
        instruments.extend(perc)
        report["percussion"] = {p.name: len(p.notes) for p in perc}

    pm.instruments = instruments + extra
    pm.write(str(dst))
    return report
