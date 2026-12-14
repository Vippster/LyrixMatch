# LyrixMatch

A Windows desktop app for timing lyrics to songs: line by line, word by word and syllable by
syllable, then exporting synced lyrics (LRC and Enhanced LRC) or embedding them in your music files.
Optional AI add-ons do the first pass for you, entirely on your own computer.

## Install

1. Download `LyrixMatch-Setup-x.y.z.exe` from the [latest release](https://github.com/Vippster/LyrixMatch/releases/latest)
   (about 80 MB) and run it.
2. The installer asks whether you want the AI add-ons. They download the first time the app opens.

**"Windows protected your PC"?** The installer is not code-signed (signing certificates cost money
every year), so Windows SmartScreen does not recognise it yet. Click **More info**, then
**Run anyway**. The source code is all here if you would rather build it yourself.

## What works without the AI

Everything except the automatic timing: syncing by hand with the keyboard, the List, Line Editor
and Word Editor (drag, nudge and hold-to-time words and syllables), lyrics search, import and
export of LRC and Enhanced LRC, and embedding lyrics in your files.

## AI add-ons

Add, switch or remove them at any time in **Settings › AI add-ons**.

| Add-on | What it does | Download |
| --- | --- | --- |
| Line timing | Times every lyric line, writes lyrics from the singing, isolates vocals | ~1.9 GB (any PC) or ~4.2 GB (NVIDIA) |
| Word timing | Times every word and syllable (needs Line timing) | ~1.7 GB more |

Each add-on uses an **AI runtime**, which you choose once:

- **NVIDIA graphics card**: much faster (a song takes well under a minute). Needs a recent NVIDIA driver.
- **Any PC**: runs on the processor; expect a few minutes per song.

Where the files come from: everything comes from its maker except one small zip of our own.
- **AI runtime**: our helper (about 240 MB, on this project's releases) plus PyTorch, which the app
  downloads from PyTorch's own server (download.pytorch.org). The NVIDIA version of PyTorch carries
  NVIDIA's CUDA libraries; they come straight from there, never from this project.
- **Whisper** (speech): Hugging Face, the conversion faster-whisper itself uses.
- **Demucs** (vocal separation): Meta's own server.
- **Qwen3-ForcedAligner** (words): Hugging Face.

Every file is checked against its SHA-256 before it is used. Downloads can be
cancelled and resumed. Add-ons install per user in `%LOCALAPPDATA%\LyrixMatch\addons` and survive
app updates.

**Offline PC?** Download the files listed in `addons.json` on another computer (every `url`
in it: the runtime zip, the PyTorch wheel and the model files), copy them over, and use **Settings › AI add-ons › Install from file…**, then **Install**.

## Building from source

### The app

Needs Node.js 20+.

```
npm install
npm start          # development
npm test           # checks main.js and runs the helper's unit tests
npm run dist       # installer in dist\
```

In development the app uses the same add-ons as an installed copy (install them from Settings),
or `helper\dist` and `helper\model` if you have built those yourself.

### The AI helper (Windows)

Needs Python 3.12 64-bit (`py -3.12`) and about 10 GB of disk per variant.

```
cd helper
py -3.12 build_helper.py --setup               # once: .venv with the pinned libraries (NVIDIA build)
py -3.12 build_helper.py                       # builds dist\lyrix-align and self-tests it
py -3.12 build_helper.py --cpu --setup         # the processor-only variant: .venv-cpu
py -3.12 build_helper.py --cpu                 # builds dist-cpu\lyrix-align
py -3.12 build_helper.py --fetch-aligner --no-build   # the Qwen3 word aligner, for the self-test
```

`requirements.txt` is the helper's complete set of run-time packages, installed with `--no-deps`.
`runtime_check.py` runs a build through every job on a song and compares it with another build.
`release.py` makes the add-on release files and `addons.json`.

### Folder layout

| Path | What it is |
| --- | --- |
| `main.js`, `preload.js`, `renderer/`, `vendor/` | The Electron app |
| `addons.json` | The AI add-ons: every file, where it comes from, its size and SHA-256 |
| `build/installer.nsh` | The installer's AI add-ons page |
| `helper/align.py`, `matcher.py`, `onsets.py` | The AI helper (Python 3.12) |
| `helper/qwen_align.py` | Word and syllable timings with Qwen3-ForcedAligner-0.6B |
| `helper/syllables.py` | Splits words into syllables (CMU Pronouncing Dictionary, spelling rules as backup) |
| `helper/tests/` | Unit tests (no models needed) |

## Licence

MIT (see `LICENSE`). The add-ons and bundled libraries keep their own licences; see
`THIRD_PARTY_NOTICES.md`. In particular, NVIDIA's libraries, which the NVIDIA runtime downloads
from PyTorch, are under NVIDIA's licence, not MIT.
