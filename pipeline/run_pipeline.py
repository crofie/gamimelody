import argparse
import json
import shutil
import warnings
from pathlib import Path

import fluidsynth_setup  # must come before pretty_midi
import generate
import instrument
import pretransform
import preview
import scene_select
from paths import SCENES


def main():
    parser = argparse.ArgumentParser(
        description = "Generate scene-specific instrumented variations from theme MIDI files."
    )
    parser.add_argument("themes", type = Path, nargs = "+", help = "input theme MIDI files")
    parser.add_argument("--out", type = Path, required = True, help = "output directory")
    parser.add_argument("--seeds", type = int, nargs = "+", default = [7, 8, 9, 10, 11, 12])
    parser.add_argument("--scenes", type = Path, default = SCENES)
    parser.add_argument("--device", default = None, help = "cuda or cpu (default: cuda if available)")
    args = parser.parse_args()

    scenes = json.loads(args.scenes.read_text(encoding = "utf-8"))
    dirs = {}
    for name in ("themes", "candidates", "scenes", "instrumented", "audio"):
        d = args.out / name
        d.mkdir(parents = True, exist_ok = True)
        dirs[name] = d

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        pairs = []
        print("1. pretransform")
        for theme in args.themes:
            original = dirs["themes"] / theme.name
            shutil.copy2(theme, original)
            flipped, source_mode, target, mode_notes = pretransform.flip_mode(original, dirs["themes"])
            pairs.append((original, flipped))

            note = ""
            if mode_notes < pretransform.MIN_MODE_NOTES:
                note = "  (mode change hardly audible)"
            print(f"  {theme.stem}: {source_mode} -> {flipped.name}, {mode_notes} changed 3rds/6ths{note}")

        print(f"2. generate (seeds {args.seeds})")
        all_themes = [t for pair in pairs for t in pair]
        generate.generate_candidates(all_themes, args.seeds, dirs["candidates"], args.device)

        for original, flipped in pairs:
            theme = original.stem

            print(f"3. scene_select: {theme}")
            key = scene_select.select_scenes(original, flipped, dirs["candidates"], scenes, dirs["scenes"])
            key_path = dirs["scenes"] / f"{theme}_scene_key.json"
            key_path.write_text(json.dumps(key, indent = 1), encoding = "utf-8")

            print(f"4. instrument: {theme}")
            for row in key:
                src = dirs["scenes"] / f"{row['piece']}.mid"
                dst = dirs["instrumented"] / f"{row['piece']}.mid"
                report = instrument.instrument_piece(src, dst, row["theme_bars"], scenes[row["scene"]])
                print(f"  {row['scene']:17s} notes {report['notes']}, folded {report['folded']}")

            print(f"5. render: {theme}")
            shutil.copy2(original, dirs["audio"] / f"{theme}_theme.mid")
            preview.write_theme(original, dirs["audio"] / f"{theme}_theme.mp3")
            for row in key:
                mid_path = dirs["instrumented"] / f"{row['piece']}.mid"
                mp3_path = dirs["audio"] / f"{row['piece']}.mp3"
                seconds = preview.write_version(mid_path, row["theme_bars"], mp3_path)
                print(f"  {row['piece']}.mp3  ({seconds:.1f} s)")

    print(f"done: MIDI in {dirs['instrumented']}, audio in {dirs['audio']}")


if __name__ == "__main__":
    main()
