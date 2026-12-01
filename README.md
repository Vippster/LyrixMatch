# LyrixMatch Studio

Desktop app (Electron) for timing lyrics to songs, with a Python helper (`helper/`) that does the
AI work: Whisper speech recognition (faster-whisper) and Demucs vocal isolation.

## Folder layout

| Path | What it is |
| --- | --- |
| `main.js`, `preload.js`, `renderer/`, `vendor/` | The Electron app |
| `helper/align.py`, `matcher.py`, `onsets.py` | The Auto-Align helper (Python 3.12) |
| `helper/qwen_align.py` | Word timings with Qwen3-ForcedAligner-0.6B (used by Add Word Timings) |
| `helper/sofa_refine.py`, `phonemes.py` | EXPERIMENT: syllable and sound timings with SOFA (dev only, own venv in `helper/sofa/`) |
| `helper/tests/` | Automated tests (no models needed) |
| `helper/build_helper.py` | Builds `lyrix-align.exe` with PyInstaller and self-tests it |
| `helper/model/` | Models, not in git (~0.9 GB, plus ~1.8 GB for the Qwen3 aligner) |
| `recovery/` | Evidence from the Dec 2026 source recovery: original bytecode and notes |

## Run the tests

```
cd helper
python -m unittest discover -s tests -v
```

Needs any Python 3.10+ with `numpy`. Takes about a second.

## Rebuild the helper (Windows)

Needs Python 3.12 64-bit (`py -3.12`), about 10 GB of disk for the build environment.

```
cd helper
py -3.12 build_helper.py --setup               # once: .venv + pinned libraries (NVIDIA build)
py -3.12 build_helper.py --models --no-build   # once: copy models from the installed app
py -3.12 build_helper.py --fetch-aligner --no-build   # once: download the Qwen3 word aligner
py -3.12 build_helper.py                       # build dist\lyrix-align + self-test
```

## Run and package the app

Needs Node.js 20+.

```
npm install
npm start          # development: uses helper\dist and helper\model
npm run dist       # installer in dist\
```

## Experiment: SOFA (syllables and held sounds)

Development only - not part of the built app. Sets up a separate environment in `helper\sofa`
(SOFA's code, its own Python packages and the English model, ~4 GB):

```
cd helper
py -3.12 build_helper.py --setup-sofa --no-build
```

Then in the app (`npm start`): Word View -> **SOFA (experimental)**. The English SOFA model is
licensed CC-BY-NC-SA-4.0 (personal, non-commercial use).
