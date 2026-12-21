# GamiMelody

Generate scene-specific variations of a video game music theme without retraining the underlying model.

GamiMelody wraps a pretrained [Variation Transformer](https://github.com/ChenyuGAO-CS/Variation-Transformer) (VT; Gao, Reuben, and Collins, ISMIR 2024) with rule-based stages before, during, and after generation. Given one theme MIDI, it outputs instrumented variations and MP3 previews for five game scenes: `calm_town`, `tense_dungeon`, `boss_battle`, `sad_memory`, and `normal_encounter`.

## Usage

```bash
python pipeline/run_pipeline.py my_theme.mid --out output/my_theme
```

Optional flags:

- `--seeds`: random seeds for candidate generation (default: `7 8 9 10 11 12`)
- `--scenes`: path to a custom scene config JSON (default: `pipeline/scenes.json`)
- `--device`: `cuda` or `cpu` (default: `cuda` if available)

Existing files in `<out>/candidates/` are skipped on reruns so you can tweak scene selection or instrumentation without regenerating from VT.

## Pipeline Overview

1. **Pre-transform** (`pretransform.py`, `skeleton_annotate.py`): estimates key and harmony, then builds the parallel-mode version of the theme (major <-> minor) into `<out>/themes/`.
2. **Constrained generation** (`generate.py`, `constrained_vt.py`): samples variations from VT for both modes using grammar/tempo/range masks, soft logit biases (key, strong-beat harmony, density, chord), and per-bar checks with backtracking into `<out>/candidates/`.
3. **Scene selection & dynamics** (`scene_select.py`, `rerank.py`, `dynamics_shape.py`): scores candidates, picks one per scene in `scenes.json` by energy, shapes velocities, shifts registers, and scales tempo into `<out>/scenes/`.
4. **Instrumentation** (`instrument.py`): splits notes into melody, inner harmony, and bass, assigns General MIDI instruments, and adds rule-based percussion for combat scenes into `<out>/instrumented/`.
5. **Audio rendering** (`preview.py`): renders the original theme and each scene variation to MP3 via FluidSynth into `<out>/audio/`.

MIDIs in `scenes/` and `instrumented/` contain the original theme followed by the variation; MP3s in `audio/` contain the theme once and each scene variation on its own.

## Setup

Tested on Windows 11 with CUDA 12.8.

1. **Conda environment**

   ```bash
   conda env create -f environment.yml
   conda activate gamimelody
   ```

2. **NumPy compatibility shim for VT**

   VT and `miditoolkit 0.1.16` still reference `np.int` (removed in NumPy 1.24). Create `sitecustomize.py` inside the environment's `site-packages/` directory (`<env>/Lib/site-packages/` on Windows, `<env>/lib/python3.11/site-packages/` on Linux):

   ```python
   import numpy as np
   np.int = int
   ```

3. **Variation Transformer & checkpoint**

   Clone [Variation-Transformer](https://github.com/ChenyuGAO-CS/Variation-Transformer) into `Variation-Transformer/` and place the pretrained checkpoint at `Variation-Transformer/trained_models/VaTr_vgmidi_epoch_10.pth`.

4. **SoundFont & FluidSynth**

   - Download [GeneralUser GS 2.0.3](https://github.com/mrbumpy409/GeneralUser-GS) and place it at `soundfonts/GeneralUser-GS.sf2`.
   - On Windows, unpack the [FluidSynth 2.6.3](https://github.com/FluidSynth/fluidsynth/releases) release under `tools/fluidsynth/fluidsynth-v2.6.3-win10-x64-cpp11/`. On Linux/macOS, install FluidSynth via your package manager so it is on `PATH`.
   - Make sure `ffmpeg` is available on `PATH`.


## Input Format & Runtime

- **Input MIDI**: 4/4 time, single piano track (`Piano`, `piano`, or `Lead vocal`), 480 ticks per beat, around 8 bars. Themes longer than VT's 512-token limit are truncated after the last complete bar that fits.
- **Test themes**: not included in this repository because the evaluation themes are arrangements of copyrighted game music.
- **Runtime**: roughly 17–19 s per candidate with CUDA 12.8 (~4 minutes for 12 candidates per theme across both modes).


## License

GPL-3.0 (see `LICENSE`), matching Variation Transformer.
