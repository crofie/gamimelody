import contextlib
import copy
import io
import sys
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch
from music21 import key as m21key

from paths import VT_DIR
from skeleton_annotate import skeleton_annotate

sys.path.insert(0, str(VT_DIR / "workspace"))

from gen_VaTr_var_user_input import (
    BAR_TOKEN,
    END_TOKEN,
    filter_index,
    filter_top_k,
    filter_top_p,
    get_theme_length,
    get_theme_var_encoding,
    is_terminal,
    obtain_theme_var_tokens_per_bar,
    sample_tokens,
)
from encoder_var_gen import VOCAB_SIZE, Event, decode_midi, encode_user_input_midi, start_idx
from var_transformer import Transformer

SEP_TOKEN = 520
STRONG_POSITIONS = (0, 8)
MAX_THEME_TOKENS = 512


def token_type(tok: int) -> str:
    if tok == SEP_TOKEN:
        return "sep"

    types = list(start_idx)
    for i, name in enumerate(types):
        upper = start_idx[types[i + 1]] if i + 1 < len(types) else start_idx["control"] + 4
        if start_idx[name] <= tok < upper:
            return name
    return "unknown"


@dataclass
class TrackedNote:
    section: str
    bar: int
    pos: int
    pitch: int
    velocity_bin: int | None
    duration_bin: int | None


@dataclass
class DecodeState:
    section: str = "theme"
    bar: int = 0
    pos: int = 0
    expect: str = "any"
    velocity_bin: int | None = None
    duration_bin: int | None = None
    notes: list[TrackedNote] = field(default_factory = list)
    n_tokens: int = 0
    last_kind: str = ""

    @property
    def strong(self) -> bool:
        return self.pos in STRONG_POSITIONS

    @property
    def bar_notes(self) -> list[TrackedNote]:
        return [n for n in self.notes if n.section == self.section and n.bar == self.bar]

    def update(self, tok: int) -> None:
        kind = token_type(tok)
        self._update(tok, kind)
        self.last_kind = kind

    def _update(self, tok: int, kind: str) -> None:
        self.n_tokens += 1

        if kind == "sep":
            if self.section == "theme":
                self.section = "variation"
                self.bar = 0
                self.pos = 0
                self.expect = "any"
            return

        if self.expect != "any" and kind != self.expect:
            self.expect = "any"

        if tok == BAR_TOKEN:
            self.bar += 1
            self.pos = 0
        elif kind == "beat":
            self.pos = tok - start_idx["beat"]
        elif kind == "velocity":
            self.velocity_bin = tok - start_idx["velocity"]
            self.expect = "duration"
        elif kind == "duration":
            self.duration_bin = tok - start_idx["duration"]
            self.expect = "pitch"
        elif kind == "pitch":
            note = TrackedNote(
                self.section,
                self.bar,
                self.pos,
                tok - start_idx["pitch"],
                self.velocity_bin,
                self.duration_bin,
            )
            self.notes.append(note)
            self.velocity_bin = None
            self.duration_bin = None
            self.expect = "any"


def load_model(
    model_path: Path,
    device: torch.device,
    n_layers: int = 8,
    d_model: int = 512,
    n_heads: int = 8,
) -> Transformer:
    model = Transformer(vocab = VOCAB_SIZE, n_layer = n_layers, n_head = n_heads, d_model = d_model).to(device)
    try:
        state = torch.load(model_path, map_location = device)
    except Exception:
        state = torch.load(model_path, map_location = device, weights_only = False)

    model.load_state_dict(state["model_state"])
    model.eval()
    return model


def truncate_theme(theme: list[int], max_tokens: int) -> list[int]:
    if len(theme) <= max_tokens:
        return theme

    ends = [i + 1 for i, tok in enumerate(theme[:max_tokens]) if tok == BAR_TOKEN]
    if not ends:
        raise ValueError(f"first bar alone exceeds {max_tokens} tokens")
    return theme[:ends[-1]]


def make_prime(
    theme_path: Path,
    emotion: int = 0,
    max_tokens: int | None = MAX_THEME_TOKENS,
) -> tuple[list[int], int]:
    with contextlib.redirect_stdout(io.StringIO()):
        theme = encode_user_input_midi(str(theme_path))
    theme.pop()

    if max_tokens is not None:
        theme = truncate_theme(theme, max_tokens)

    prime = theme + [
        SEP_TOKEN,
        Event(event_type = "control", value = 0).to_int(),
        Event(event_type = "emotion", value = emotion).to_int(),
        Event(event_type = "beat", value = 0).to_int(),
    ]
    return prime, len(theme)


@torch.no_grad()
def next_token(
    model: Transformer,
    generated: torch.Tensor,
    state: DecodeState,
    device: torch.device,
    k: int,
    p: float,
    constrain: Callable[[torch.Tensor, DecodeState], torch.Tensor],
    temperature: float,
) -> torch.Tensor:
    # convert to list so VT's Python loops don't trigger per-element GPU syncs
    seq = generated.squeeze().tolist()
    theme_var_tokens_per_bar = obtain_theme_var_tokens_per_bar(seq)
    theme_length = get_theme_length(seq)
    theme_var_encoding = get_theme_var_encoding(seq, theme_var_tokens_per_bar, theme_length)
    theme_var_encoding = torch.unsqueeze(torch.from_numpy(theme_var_encoding).to(device), 0)

    y = model(generated, theme_var_encoding)[:, -1, :]
    y = filter_index(y, END_TOKEN)
    y = constrain(y, state)

    if temperature != 1.0:
        y = y / temperature
    if k > 0:
        y = filter_top_k(y, k)
    if 0 < p < 1.0:
        y = filter_top_p(y, p)

    return sample_tokens(y)


@dataclass
class Rules:
    low_margin: int = 7
    range_margin: int = 3
    melody_margin_up: int = 12
    force_cadences: tuple[str, ...] = ("PAC", "IAC")
    max_tries: int = 4
    temperature_step: float = 0.05
    min_in_key: float = 0.8
    key_tolerance: float = 0.1
    min_harmony_confidence: float = 0.5
    min_strong_chord: float = 0.5
    max_copy: float = 0.9
    min_similarity: float = 0.2
    min_density: float = 0.4
    max_density: float = 3.0
    theme_repeat_similarity: float = 0.8
    budgets: dict[str, float] = field(default_factory = lambda: {
        "copy": 0.4,
        "strong_beat": 0.3,
        "key": 0.25,
        "loop": 0.125,
    })
    key_penalty_weak: float = 1.0
    key_penalty_strong: float = 2.0
    chord_tone_bonus: float = 0.5
    non_chord_penalty: float = 0.5
    chord_token_bonus: float = 1.0
    density_target: float = 1.0
    density_trigger: float = 1.5
    density_penalty: float = 2.0
    key_whitelist_confidence: float = 0.7
    key_whitelist_share: float = 0.05
    key_refine_below: float = 0.7
    loop_skyline_jaccard: float = 0.9
    single_pitch_notes: int = 6
    single_pitch_share: float = 0.6


@dataclass
class ThemeContext:
    bars: int
    scale_pcs: set[int]
    harmony: list[dict]
    low: int
    high: int
    forced_bars: set[int]
    bar_tokens: list[list[int]]
    bar_notes: list[list[TrackedNote]]
    theme_in_key: float
    theme_chords: dict[tuple[int, int], int]
    harmony_tones: list[set[int]]
    tempo_tokens: set[int]


def theme_context(theme_path: Path, prime: list[int], theme_len: int, rules: Rules) -> ThemeContext:
    theme = prime[:theme_len]
    bars = theme.count(BAR_TOKEN)
    skel = skeleton_annotate(theme_path, max_bar = bars, key_refine_below = rules.key_refine_below)
    if skel["bars"] != bars:
        warnings.warn(f"{theme_path.name}: skeleton has {skel['bars']} bars, VT sees {bars}")

    key = m21key.Key(skel["key"]["tonic"].replace("b", "-"), skel["key"]["mode"])
    scale_pcs = {pitch.pitchClass for pitch in key.getScale().pitches}
    if key.mode == "minor":
        # include raised 6th and 7th for harmonic/melodic minor
        scale_pcs.add((key.tonic.pitchClass + 9) % 12)
        scale_pcs.add((key.tonic.pitchClass + 11) % 12)

    rng = skel["range"]
    low = min(rng["melody"]["low"], rng["bass"]["low"]) - rules.low_margin
    high = max(rng["melody"]["high"] + rules.melody_margin_up, rng["bass"]["high"] + rules.range_margin)

    forced = {c["bar"] - 1 for c in skel["cadences"] if c["type"] in rules.force_cadences}
    forced = {b for b in forced if 0 < b < bars}

    bar_tokens = []
    current = []
    for tok in theme[2:]:
        current.append(tok)
        if tok == BAR_TOKEN:
            bar_tokens.append(current)
            current = []

    state = DecodeState()
    theme_chords = {}
    for tok in theme:
        if token_type(tok) == "chord":
            theme_chords[(state.bar, state.pos)] = tok
        state.update(tok)

    bar_notes = [[n for n in state.notes if n.bar == b] for b in range(bars)]

    confidence = skel["key"]["confidence"]
    if confidence is not None and confidence < rules.key_whitelist_confidence and state.notes:
        shares = Counter(n.pitch % 12 for n in state.notes)
        added = {
            pc for pc, count in shares.items()
            if count / len(state.notes) >= rules.key_whitelist_share
        } - scale_pcs
        if added:
            warnings.warn(
                f"{theme_path.name}: low key confidence ({confidence}), whitelisting pitch classes {sorted(added)}"
            )
            scale_pcs |= added

    if state.notes:
        theme_in_key = sum(1 for n in state.notes if n.pitch % 12 in scale_pcs) / len(state.notes)
    else:
        theme_in_key = 1.0

    harmony_tones = [chord_tones(chord, scale_pcs) for chord in skel["harmony"]]
    tempo_tokens = {tok for tok in theme if token_type(tok) == "tempo"}

    return ThemeContext(
        bars = bars,
        scale_pcs = scale_pcs,
        harmony = skel["harmony"],
        low = low,
        high = high,
        forced_bars = forced,
        bar_tokens = bar_tokens,
        bar_notes = bar_notes,
        theme_in_key = theme_in_key,
        theme_chords = theme_chords,
        harmony_tones = harmony_tones,
        tempo_tokens = tempo_tokens,
    )


def harmony_index(ctx: ThemeContext, bar: int, pos: int) -> int:
    window = ctx.harmony[0]["duration_beats"]
    return min(int((bar * 4 + pos / 4) // window), len(ctx.harmony) - 1)


def harmony_at(ctx: ThemeContext, bar: int, pos: int) -> dict:
    return ctx.harmony[harmony_index(ctx, bar, pos)]


def chord_tones(chord: dict, scale_pcs: set[int]) -> set[int]:
    if chord["roman"] == "N.C.":
        return set()
    root = m21key.pitch.Pitch(chord["root"].replace("b", "-")).pitchClass
    sevenths = {pc for pc in ((root + 10) % 12, (root + 11) % 12) if pc in scale_pcs}
    return set(chord["chord_pcs"]) | sevenths


def hard_constraint(ctx: ThemeContext) -> Callable[[torch.Tensor, DecodeState], torch.Tensor]:
    pitch0 = start_idx["pitch"]

    # block START, PAD, emotion, unused/SEP tokens, and non-theme tempos inside variation
    invalid = [start_idx["control"], start_idx["control"] + 3]
    invalid.extend(range(start_idx["emotion"], start_idx["control"]))
    invalid.extend(range(start_idx["control"] + 4, VOCAB_SIZE))
    if ctx.tempo_tokens:
        for tok in range(start_idx["tempo"], start_idx["chord"]):
            if tok not in ctx.tempo_tokens:
                invalid.append(tok)

    def constrain(y: torch.Tensor, state: DecodeState) -> torch.Tensor:
        if state.section != "variation":
            return y

        y[:, invalid] = -float("inf")
        if state.expect == "pitch":
            y[:, pitch0:pitch0 + max(ctx.low, 0)] = -float("inf")
            y[:, pitch0 + min(ctx.high, 127) + 1:pitch0 + 128] = -float("inf")
        return y

    return constrain


def soft_constraint(ctx: ThemeContext, rules: Rules) -> Callable[[torch.Tensor, DecodeState], torch.Tensor]:
    pitch0 = start_idx["pitch"]
    velocity0 = start_idx["velocity"]
    n_velocities = start_idx["duration"] - start_idx["velocity"]

    pitch_classes = torch.arange(128) % 12
    in_scale = torch.tensor([pc in ctx.scale_pcs for pc in range(12)])[pitch_classes]

    def constrain(y: torch.Tensor, state: DecodeState) -> torch.Tensor:
        if state.section != "variation" or state.bar >= ctx.bars:
            return y

        chord = harmony_at(ctx, state.bar, state.pos)
        trusted = (
            chord["roman"] != "N.C."
            and (chord["confidence"] is None or chord["confidence"] >= rules.min_harmony_confidence)
        )

        if state.expect == "pitch":
            tones = ctx.harmony_tones[harmony_index(ctx, state.bar, state.pos)] if trusted else set()
            in_chord = torch.tensor([pc in tones for pc in range(12)])[pitch_classes]

            bias = torch.zeros(128)
            penalty = rules.key_penalty_strong if state.strong else rules.key_penalty_weak
            bias[~in_scale & ~in_chord] -= penalty

            if state.strong and trusted:
                bias[in_chord] += rules.chord_tone_bonus
                bias[in_scale & ~in_chord] -= rules.non_chord_penalty

            y[:, pitch0:pitch0 + 128] += bias.to(y.device)
            return y

        if state.expect != "any":
            return y

        if state.last_kind in ("beat", "tempo"):
            tok = ctx.theme_chords.get((state.bar, state.pos))
            if tok is not None:
                y[:, tok] += rules.chord_token_bonus

        target = len(ctx.bar_notes[state.bar]) * rules.density_target
        if target and len(state.bar_notes) >= rules.density_trigger * target:
            y[:, velocity0:velocity0 + n_velocities] -= rules.density_penalty

        return y

    return constrain


def jaccard(a: set, b: set) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def skyline(notes: list[TrackedNote]) -> set[tuple[int, int]]:
    tops = {}
    for n in notes:
        tops[n.pos] = max(tops.get(n.pos, 0), n.pitch)
    return set(tops.items())


def single_pitch(notes: list[TrackedNote], rules: Rules) -> bool:
    if len(notes) < rules.single_pitch_notes:
        return False
    top_count = Counter(n.pitch for n in notes).most_common(1)[0][1]
    return top_count / len(notes) >= rules.single_pitch_share


def half_bar_loop(notes: list[TrackedNote]) -> bool:
    if len(notes) < 4:
        return False
    first = {(n.pos, n.pitch) for n in notes if n.pos < 8}
    second = {(n.pos - 8, n.pitch) for n in notes if n.pos >= 8}
    return bool(first) and first == second


def is_loop(
    notes: list[TrackedNote],
    earlier: list[list[TrackedNote]],
    ctx: ThemeContext,
    bar: int,
    rules: Rules,
) -> bool:
    theme = ctx.bar_notes[bar]
    if single_pitch(notes, rules) and not single_pitch(theme, rules):
        return True
    if half_bar_loop(notes) and not half_bar_loop(theme):
        return True

    top = skyline(notes)
    if not top:
        return False

    theme_top = skyline(theme)
    for back, prev in enumerate(earlier, start = 1):
        if bar - back < 0:
            continue
        prev_theme_top = skyline(ctx.bar_notes[bar - back])
        if (
            jaccard(top, skyline(prev)) >= rules.loop_skyline_jaccard
            and jaccard(theme_top, prev_theme_top) < rules.loop_skyline_jaccard
        ):
            return True

    return False


def quick_check(
    notes: list[TrackedNote],
    ctx: ThemeContext,
    bar: int,
    rules: Rules,
    prev_notes: list[TrackedNote] | None = None,
    used: Counter | None = None,
    prev2_notes: list[TrackedNote] | None = None,
) -> tuple[bool, float, list[str], list[str]]:
    theme_notes = ctx.bar_notes[bar]
    violations = []

    min_in_key = min(rules.min_in_key, ctx.theme_in_key - rules.key_tolerance)
    if notes:
        in_key = sum(1 for n in notes if n.pitch % 12 in ctx.scale_pcs) / len(notes)
    else:
        in_key = 1.0

    if in_key < min_in_key:
        violations.append("key")
    if not notes and theme_notes:
        violations.append("empty")

    strong_ok = 0
    strong_total = 0
    for pos in STRONG_POSITIONS:
        pitches = [n.pitch for n in notes if n.pos == pos]
        idx = harmony_index(ctx, bar, pos)
        chord = ctx.harmony[idx]
        if not pitches or chord["roman"] == "N.C.":
            continue
        if chord["confidence"] is not None and chord["confidence"] < rules.min_harmony_confidence:
            continue

        strong_total += 1
        tones = ctx.harmony_tones[idx]
        if (max(pitches) % 12 in tones) or (min(pitches) % 12 in tones):
            strong_ok += 1

    strong = strong_ok / strong_total if strong_total else 1.0
    if strong < rules.min_strong_chord:
        violations.append("strong_beat")

    var_set = {(n.pos, n.pitch) for n in notes}
    theme_set = {(n.pos, n.pitch) for n in theme_notes}
    copy_ratio = len(var_set & theme_set) / len(var_set) if var_set else 0.0
    if copy_ratio >= rules.max_copy:
        violations.append("copy")

    pc_sim = jaccard({n.pitch % 12 for n in notes}, {n.pitch % 12 for n in theme_notes})
    pos_sim = jaccard({n.pos for n in notes}, {n.pos for n in theme_notes})
    similarity = 0.5 * pc_sim + 0.5 * pos_sim
    if similarity < rules.min_similarity:
        violations.append("drift")

    if theme_notes:
        ratio = len(notes) / len(theme_notes)
        if not (rules.min_density <= ratio <= rules.max_density):
            violations.append("density")

    if bar > 0 and prev_notes is not None and var_set:
        prev_set = {(n.pos, n.pitch) for n in prev_notes}
        theme_prev_set = {(n.pos, n.pitch) for n in ctx.bar_notes[bar - 1]}
        if var_set == prev_set and jaccard(theme_set, theme_prev_set) < rules.theme_repeat_similarity:
            violations.append("repeat")

    if notes and prev_notes is not None:
        earlier = [prev_notes]
        if prev2_notes is not None:
            earlier.append(prev2_notes)
        if is_loop(notes, earlier, ctx, bar, rules):
            violations.append("loop")

    used = used or Counter()
    fails = [
        v for v in violations
        if v not in rules.budgets or used[v] + 1 > rules.budgets[v] * ctx.bars
    ]
    budgeted = len(violations) - len(fails)
    score = (6 - len(fails)) - 0.5 * budgeted + 0.1 * (in_key + strong + similarity)
    return not fails, score, fails, violations


@torch.no_grad()
def sample_bar(
    model: Transformer,
    generated: torch.Tensor,
    state: DecodeState,
    n_bars: int,
    seq_len: int,
    device: torch.device,
    k: int,
    p: float,
    constrain: Callable[[torch.Tensor, DecodeState], torch.Tensor],
    temperature: float,
) -> tuple[torch.Tensor, bool]:
    bar = state.bar
    while not is_terminal(generated.squeeze(), n_bars, seq_len):
        tok = next_token(model, generated, state, device, k, p, constrain, temperature)
        state.update(int(tok))
        generated = torch.cat((generated, tok), dim = 1)
        if state.bar > bar:
            return generated, True
    return generated, False


def generate_constrained(
    model: Transformer,
    prime: list[int],
    n_bars: int,
    seq_len: int,
    device: torch.device,
    ctx: ThemeContext,
    rules: Rules,
    k: int = 0,
    p: float = 0.0,
) -> tuple[list[int], DecodeState, dict]:
    state = DecodeState()
    for tok in prime:
        state.update(tok)

    generated = torch.tensor(prime).unsqueeze(dim = 0).to(device)
    hard = hard_constraint(ctx)
    soft = soft_constraint(ctx, rules)

    def constrain(y: torch.Tensor, st: DecodeState) -> torch.Tensor:
        return soft(hard(y, st), st)

    report = {
        "tries": [],
        "fails": Counter(),
        "forced": [],
        "kept_failing": [],
        "budget_used": Counter(),
    }

    for bar in range(n_bars - ctx.bars):
        if generated.shape[1] >= seq_len:
            break

        if bar in ctx.forced_bars:
            for tok in ctx.bar_tokens[bar]:
                state.update(tok)
            forced = torch.tensor(ctx.bar_tokens[bar]).unsqueeze(dim = 0).to(device)
            generated = torch.cat((generated, forced), dim = 1)
            report["forced"].append(bar + 1)
            report["tries"].append(0)
            continue

        best = None
        for attempt in range(rules.max_tries):
            trial_state = copy.deepcopy(state)
            temp = 1.0 + attempt * rules.temperature_step
            trial, finished = sample_bar(
                model, generated, trial_state, n_bars, seq_len, device, k, p, constrain, temp
            )

            notes = [n for n in trial_state.notes if n.section == "variation" and n.bar == bar]
            prev = [n for n in trial_state.notes if n.section == "variation" and n.bar == bar - 1]
            prev2 = [n for n in trial_state.notes if n.section == "variation" and n.bar == bar - 2]

            ok, score, fails, violations = quick_check(
                notes, ctx, bar, rules, prev, report["budget_used"], prev2
            )
            report["fails"].update(fails)

            if best is None or score > best[0]:
                best = (score, trial, trial_state, ok, violations)
            if ok or not finished:
                break

        _, generated, state, ok, violations = best
        report["budget_used"].update(v for v in violations if v in rules.budgets)
        report["tries"].append(attempt + 1)
        if not ok:
            report["kept_failing"].append(bar + 1)

    return [int(t) for t in generated.squeeze(0)], state, report
