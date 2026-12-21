import statistics
import tempfile
import warnings
from pathlib import Path

import mido

import constrained_vt as cv
import dynamics_shape as ds
import rerank as rr
from skeleton_annotate import skeleton_annotate

QUALITY_MARGIN = 3.0
LOWEST_PITCH = 28
HIGHEST_PITCH = 103
SCENE_ORDER = ("high", "low", "mid", "peak")


def pick(pool: list[dict], energy: str, used: set[str]) -> dict:
    free = [r for r in pool if r["name"] not in used] or pool
    best = max(r["score"] for r in free)
    good = [r for r in free if r["score"] >= best - QUALITY_MARGIN]

    if energy in ("high", "peak"):
        return max(good, key = lambda r: r["density"])
    if energy == "low":
        return min(good, key = lambda r: r["density"])

    median = statistics.median(r["density"] for r in pool)
    return min(good, key = lambda r: abs(r["density"] - median))


def note_events(mid: mido.MidiFile) -> list[list]:
    out = []
    for track in mid.tracks:
        tick = 0
        open_notes = {}

        for msg in track:
            tick += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                open_notes.setdefault(msg.note, []).append((tick, msg.velocity))
            elif msg.type in ("note_off", "note_on") and open_notes.get(msg.note):
                on, vel = open_notes[msg.note].pop(0)
                out.append([on, tick, msg.note, vel])

    return out


def tempo_of(mid: mido.MidiFile) -> int:
    for track in mid.tracks:
        for msg in track:
            if msg.type == "set_tempo":
                return msg.tempo
    return 500000


def voice_of(note: list, notes: list[list]) -> str:
    sounding = [n[2] for n in notes if n[0] <= note[0] < n[1]]
    if len(sounding) < 2 or note[2] == max(sounding):
        return "melody"
    if note[2] == min(sounding):
        return "bass"
    return "inner"


def shift_registers(notes: list[list], shift: dict) -> list[list]:
    if not shift:
        return notes

    voices = [voice_of(n, notes) for n in notes]
    # if full shift pushes bass out of range, keep bass unchanged
    attempts = (shift, {**shift, "bass": 0})
    for attempt in attempts:
        moved = [
            [n[0], n[1], n[2] + attempt.get(v, 0), n[3]]
            for n, v in zip(notes, voices)
        ]
        if all(LOWEST_PITCH <= n[2] <= HIGHEST_PITCH for n in moved):
            return moved

    warnings.warn("register shift leaves piano range, skipping shift")
    return notes


def compose(theme_file: Path, variation_file: Path, theme_bars: int, scene: dict, out: Path) -> None:
    theme_mid = mido.MidiFile(str(theme_file))
    var_mid = mido.MidiFile(str(variation_file))
    tpb = theme_mid.ticks_per_beat
    assert var_mid.ticks_per_beat == tpb

    cut = theme_bars * 4 * tpb
    theme = [n for n in note_events(theme_mid) if n[0] < cut]
    var = [n for n in note_events(var_mid) if n[0] >= cut]
    var = shift_registers(var, scene["shift"])

    if scene.get("transpose"):
        for n in var:
            n[2] += scene["transpose"]
            while n[2] > HIGHEST_PITCH:
                n[2] -= 12
            while n[2] < LOWEST_PITCH:
                n[2] += 12

    tempo = tempo_of(theme_mid)
    var_tempo = int(round(tempo / scene["tempo_scale"]))

    events = [
        (0, mido.MetaMessage("set_tempo", tempo = tempo)),
        (0, mido.MetaMessage("time_signature", numerator = 4, denominator = 4)),
        (cut, mido.MetaMessage("set_tempo", tempo = var_tempo)),
    ]
    for on, off, pitch, vel in theme + var:
        events.append((on, mido.Message("note_on", note = pitch, velocity = vel)))
        events.append((off, mido.Message("note_off", note = pitch, velocity = 0)))

    events.sort(key = lambda e: (e[0], e[1].type == "note_on", e[1].type != "set_tempo"))

    track = mido.MidiTrack([mido.MetaMessage("track_name", name = "Piano")])
    last = 0
    for tick, msg in events:
        track.append(msg.copy(time = tick - last))
        last = tick

    result = mido.MidiFile(ticks_per_beat = tpb)
    result.tracks.append(track)
    result.save(str(out))


def select_scenes(
    theme: Path,
    flipped: Path,
    candidates_dir: Path,
    scenes: dict,
    out: Path,
) -> list[dict]:
    rules = cv.Rules()
    mode = skeleton_annotate(theme, key_refine_below = rules.key_refine_below)["key"]["mode"]
    other_mode = "major" if mode == "minor" else "minor"

    pools = {
        mode: rr.candidates(candidates_dir, theme, rules),
        other_mode: rr.candidates(candidates_dir, flipped, rules),
    }

    prime, length = cv.make_prime(theme)
    bars = cv.theme_context(theme, prime, length, rules).bars
    prime_f, length_f = cv.make_prime(flipped)
    if cv.theme_context(flipped, prime_f, length_f, rules).bars != bars:
        raise ValueError(f"{flipped.name} has a different bar count than {theme.name}")

    theme_file = pools[mode][0]["path"]
    out.mkdir(parents = True, exist_ok = True)

    key = []
    used = set()
    ordered_scenes = sorted(scenes, key = lambda s: SCENE_ORDER.index(scenes[s]["energy"]))

    for scene_name in ordered_scenes:
        scene = scenes[scene_name]
        choice = pick(pools[scene["mode"]], scene["energy"], used)
        used.add(choice["name"])

        accent = scene["accent_scale"]
        shape = ds.Shape(
            level = scene["level"],
            beat1 = 6.0 * accent,
            beat3 = 3.0 * accent,
            offbeat = -3.0 * accent,
        )
        piece = out / f"{theme.stem}_{scene_name}.mid"

        with tempfile.TemporaryDirectory() as tmp:
            shaped = Path(tmp) / choice["path"].name
            ds.shape_piece(choice["path"], shaped, bars, shape)
            compose(theme_file, shaped, bars, scene, piece)

        key.append({
            "piece": piece.stem,
            "theme": theme.stem,
            "scene": scene_name,
            "source": choice["name"],
            "mode": scene["mode"],
            "score": round(choice["score"], 2),
            "density": round(choice["density"], 2),
            "theme_bars": bars,
        })
        print(
            f"  {scene_name:17s} <- {choice['name']}  "
            f"score {choice['score']:.1f}  density {choice['density']:.2f}"
        )

    return key
