import contextlib
import io
import re
import statistics
from collections import Counter
from pathlib import Path

import constrained_vt as cv

# feature weights normalized by std from evaluation set
WEIGHTS = {
    "similarity": +1 / 0.1194,
    "bars_ok": +1 / 0.1912,
    "in_key": +1 / 0.0536,
    "viol_loop": -1 / 0.1919,
    "viol_repeat": -1 / 0.0749,
    "empty": -1 / 0.0937,
    "no_final_bar": -1 / 0.1057,
}
PER_BAR = ("bars_ok", "viol_loop", "viol_repeat", "empty")


def variation_notes(path: Path, ctx: cv.ThemeContext) -> list[cv.TrackedNote]:
    with contextlib.redirect_stdout(io.StringIO()):
        tokens = cv.encode_user_input_midi(str(path))
    tokens.pop()

    state = cv.DecodeState()
    state.update(cv.SEP_TOKEN)
    for tok in tokens:
        state.update(tok)

    out = []
    for n in state.notes:
        if n.bar >= ctx.bars:
            out.append(cv.TrackedNote(
                "variation", n.bar - ctx.bars, n.pos, n.pitch, n.velocity_bin, n.duration_bin
            ))
    return out


def features(var_notes: list[cv.TrackedNote], ctx: cv.ThemeContext, rules: cv.Rules) -> dict:
    bars = ctx.bars
    var_bars = [[n for n in var_notes if n.bar == b] for b in range(bars)]

    counts = Counter()
    used = Counter()
    for b in range(bars):
        prev = var_bars[b - 1] if b > 0 else None
        prev2 = var_bars[b - 2] if b > 1 else None
        ok, _, _, violations = cv.quick_check(var_bars[b], ctx, b, rules, prev, used, prev2)

        used.update(v for v in violations if v in rules.budgets)
        if ok:
            counts["bars_ok"] += 1
        for v in violations:
            counts[f"viol_{v}"] += 1
        if not var_bars[b]:
            counts["empty"] += 1

    all_var = [n for b in var_bars for n in b]
    theme_all = [n for b in ctx.bar_notes for n in b]

    if all_var:
        in_key = sum(1 for n in all_var if n.pitch % 12 in ctx.scale_pcs) / len(all_var)
    else:
        in_key = 0.0

    density = len(all_var) / len(theme_all) if theme_all else None

    bar_sims = []
    for v_bar, t_bar in zip(var_bars, ctx.bar_notes):
        pc_sim = cv.jaccard({n.pitch % 12 for n in v_bar}, {n.pitch % 12 for n in t_bar})
        pos_sim = cv.jaccard({n.pos for n in v_bar}, {n.pos for n in t_bar})
        bar_sims.append(0.5 * pc_sim + 0.5 * pos_sim)

    result = {"bars": bars}
    result.update(counts)
    result["in_key"] = in_key
    result["density"] = density
    result["similarity"] = statistics.mean(bar_sims)
    result["no_final_bar"] = not var_bars[-1]
    return result


def score(row: dict) -> float:
    total = 0.0
    for name, weight in WEIGHTS.items():
        val = row.get(name, 0)
        val = 0.0 if val is None else float(val)
        if name in PER_BAR:
            val = val / row["bars"]
        total += weight * val
    return total


def candidates(folder: Path, theme: Path, rules: cv.Rules) -> list[dict]:
    prime, theme_len = cv.make_prime(theme)
    ctx = cv.theme_context(theme, prime, theme_len, rules)

    pattern = re.escape(theme.stem) + r"_s\d+_B_constrained"
    rows = []
    for path in sorted(folder.glob(f"{theme.stem}_s*_B_constrained.mid")):
        if not re.fullmatch(pattern, path.stem):
            continue

        row = features(variation_notes(path, ctx), ctx, rules)
        row["name"] = path.stem
        row["theme"] = theme.stem
        row["path"] = path
        row["score"] = score(row)
        rows.append(row)

    return rows
