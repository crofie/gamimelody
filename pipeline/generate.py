import contextlib
import io
from pathlib import Path

import torch

from constrained_vt import (
    BAR_TOKEN,
    Rules,
    decode_midi,
    generate_constrained,
    load_model,
    make_prime,
    theme_context,
)
from paths import VT_MODEL

TOP_P = 0.9
SEQ_LEN = 1025


def save_pair(theme_tokens: list[int], piece: list[int], theme_len: int, path: Path) -> None:
    # write theme followed by variation; skip SEP, START, emotion tokens
    combined = theme_tokens + piece[theme_len + 3:]
    with contextlib.redirect_stdout(io.StringIO()):
        decode_midi(combined, str(path))


def generate_candidates(
    themes: list[Path],
    seeds: list[int],
    out: Path,
    device: str | None = None,
) -> list[Path]:
    if 0 in seeds:
        raise ValueError("seed 0 is treated as unseeded by VT; use seeds >= 1")

    out.mkdir(parents = True, exist_ok = True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_model(VT_MODEL, dev)
    rules = Rules()

    written = []
    for theme in themes:
        prime, theme_len = make_prime(theme)
        n_bars = 2 * prime.count(BAR_TOKEN)
        ctx = theme_context(theme, prime, theme_len, rules)

        for seed in seeds:
            path = out / f"{theme.stem}_s{seed}_B_constrained.mid"
            if path.exists():
                written.append(path)
                continue

            torch.manual_seed(seed)
            piece, state, report = generate_constrained(
                model, prime, n_bars, SEQ_LEN, dev, ctx, rules, p = TOP_P
            )
            save_pair(prime[:theme_len], piece, theme_len, path)
            written.append(path)
            print(
                f"  {path.name}: tries {report['tries']}, kept failing {report['kept_failing']}",
                flush = True,
            )

    return written
