import statistics
from dataclasses import dataclass
from pathlib import Path

import mido

MIN_VELOCITY = 30
ONSET_TOLERANCE = 1 / 8  # in beats


@dataclass
class Shape:
    env: float = 1.0
    beat1: float = 6.0
    beat3: float = 3.0
    offbeat: float = -3.0
    melody: float = 6.0
    accompaniment: float = -6.0
    keep: float = 0.5
    level: float = 0.0


@dataclass
class Note:
    track: int
    index: int
    on: float
    off: float
    pitch: int
    velocity: int


def read_notes(mid: mido.MidiFile) -> list[Note]:
    notes = []
    for t, track in enumerate(mid.tracks):
        tick = 0
        open_notes = {}

        for i, msg in enumerate(track):
            tick += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                open_notes.setdefault((msg.channel, msg.note), []).append((i, tick, msg.velocity))
            elif msg.type in ("note_off", "note_on") and open_notes.get((msg.channel, msg.note)):
                i0, t0, v = open_notes[(msg.channel, msg.note)].pop(0)
                notes.append(Note(
                    track = t,
                    index = i0,
                    on = t0 / mid.ticks_per_beat,
                    off = tick / mid.ticks_per_beat,
                    pitch = msg.note,
                    velocity = v,
                ))

    return notes


def shape_piece(src: Path, dst: Path, theme_bars: int, shape: Shape) -> None:
    mid = mido.MidiFile(str(src))
    notes = read_notes(mid)

    cut = theme_bars * 4
    theme = [n for n in notes if n.on < cut - 1e-6]
    var = [n for n in notes if n.on >= cut - 1e-6]
    if not var:
        mid.save(str(dst))
        return

    theme_mean = statistics.mean(n.velocity for n in theme) if theme else 0
    theme_bar = {}
    for n in theme:
        b = int(n.on // 4)
        theme_bar.setdefault(b, []).append(n.velocity)

    var_mean = statistics.mean(n.velocity for n in var)
    var_bar = {}
    for n in var:
        b = int((n.on - cut) // 4)
        var_bar.setdefault(b, []).append(n.velocity)

    new_vels = {}
    for n in var:
        bar = int((n.on - cut) // 4)
        if bar in theme_bar:
            env = statistics.mean(theme_bar[bar]) - theme_mean
        else:
            env = 0.0

        beat = (n.on - cut) % 4
        if abs(beat) <= ONSET_TOLERANCE or abs(beat - 4) <= ONSET_TOLERANCE:
            accent = shape.beat1
        elif abs(beat - 2) <= ONSET_TOLERANCE:
            accent = shape.beat3
        elif abs(beat - round(beat)) > ONSET_TOLERANCE:
            accent = shape.offbeat
        else:
            accent = 0.0

        sounding = [
            m for m in var
            if m is not n and m.on <= n.on + ONSET_TOLERANCE and m.off > n.on + ONSET_TOLERANCE
        ]
        if not sounding:
            layer = 0.0
        elif all(m.pitch < n.pitch for m in sounding):
            layer = shape.melody
        else:
            layer = shape.accompaniment

        own = n.velocity - statistics.mean(var_bar[bar])
        v = var_mean + shape.level + shape.env * env + accent + layer + shape.keep * own
        new_vels[(n.track, n.index)] = int(round(min(127, max(MIN_VELOCITY, v))))

    for (t, i), v in new_vels.items():
        mid.tracks[t][i] = mid.tracks[t][i].copy(velocity = v)

    mid.save(str(dst))
