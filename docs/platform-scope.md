# What macOS, AMD graphics and Linux would take

A scope note only. Nothing here is built. December 2026, LyrixMatch 2.5.0.

## Where things stand

LyrixMatch has two parts:

- **The app** (Electron: `main.js`, `preload.js`, `renderer/`). Almost all of it already runs on any desktop
  system. The Windows-only parts are small and known:
  - the add-on folder comes from `LOCALAPPDATA`;
  - `tar.exe` comes from `System32`;
  - the helper's name ends in `.exe`;
  - the NSIS installer (`build/installer.nsh`) checks for `nvapi.dll` to spot NVIDIA cards.
- **The AI helper** (`helper/`, Python 3.12, frozen with PyInstaller into `lyrix-align`). It runs:
  - faster-whisper on CTranslate2 (hearing the words, dictation);
  - Demucs on PyTorch (pulling the vocals out);
  - the Qwen3 forced aligner on PyTorch with transformers (word and syllable timing).

  It ships as two add-on zips, CPU and NVIDIA CUDA 12.6. PyInstaller can't cross-build, so each system needs
  its own build machine.

## macOS on Apple silicon (M1 and later)

**App** (about 2–3 days):

- Add electron-builder's `mac` target (a dmg for arm64).
- Use `~/Library/Application Support/LyrixMatch/addons` instead of `LOCALAPPDATA`.
- Use the system `tar` (`main.js` already does this when not on Windows).
- Give the window and menu a Mac polish pass (`main.js` already has `isMac` menus).

**Signing:** Apple won't open an unsigned download without warnings, so the app must be signed and notarised.
That needs an Apple Developer account ($99 a year).

**AI on the M-series chip:**

- **Demucs and Qwen3 aligner:** PyTorch's `mps` (Metal) backend runs both on the Apple GPU. The helper would
  pick `mps` where it now picks `cuda`. Expect a few ops to fall back to the CPU; that has to be tested.
- **Whisper (faster-whisper / CTranslate2):** this is the gap. CTranslate2 has no Metal support, so Whisper
  would run on the CPU. On an M-series chip that's usable (int8, a few times slower than an NVIDIA card).
  The alternative is a Mac-only Whisper backend (whisper.cpp with Metal, or MLX Whisper). That means a second
  code path in `align.py` whose word times have to be checked against the current ones.
- **Build:** a Mac (or GitHub's macOS arm64 runners) to build one "Apple silicon" add-on zip. The PyTorch
  Mac wheels already include Metal, so no separate CPU and GPU variants are needed.

**Estimate:** 1–2 weeks, plus Apple account setup and testing on a real M-series Mac. Using CPU Whisper first
keeps it at the low end.

## AMD graphics cards

- **On Windows:** hard today.
  - PyTorch's AMD (ROCm) builds are Linux-only.
  - On Windows the options are torch-directml (behind on PyTorch versions, with gaps in the ops Demucs and
    the Qwen aligner use) or AMD's still-maturing Windows ROCm/HIP preview.
  - CTranslate2 (Whisper) has no AMD support anywhere, so Whisper stays on the CPU either way.

  Realistically: an "AMD" add-on that runs Demucs and the aligner through DirectML, with Whisper on the CPU.
  Every model would need a correctness check, and some speed-up isn't guaranteed. **About 1–2 weeks of
  experiments before knowing whether it's worth shipping.** Until then, AMD users get the CPU add-on, which
  already works.
- **On Linux:** PyTorch's official ROCm builds work on supported Radeon cards. A ROCm add-on is close to the
  CUDA one in effort (a third runtime zip). Whisper is still on the CPU.

## Linux

**App:** electron-builder `AppImage` and `deb` targets (about 1–2 days). Add-ons go under
`~/.local/share/LyrixMatch/addons`. The NVIDIA check uses `app.getGPUInfo` (already used) instead of the
installer's `nvapi.dll` check.

**AI:** the same helper built on Linux in CPU, CUDA (and optionally ROCm) variants. All the Python packages
have Linux wheels. A Linux build machine or CI runner is needed.

**Testing:** distros differ (glibc version, audio codecs in Chromium, the GPU driver). Build on an older
base (e.g. Ubuntu 22.04) so the AppImage runs on most systems.

**Estimate:** about 1 week for CPU and NVIDIA; ROCm adds a few days.

## Common work for any new system

- Make the add-on manifest (`addons.json`) per-platform: runtime zips per system and GPU kind. The model
  downloads (Whisper, Demucs, Qwen3) are shared.
- Make `helper/release.py` and `build_helper.py` build and name the zips per platform.
- Update the app's built-in updater, which only looks for `LyrixMatch-Setup-x.y.z.exe`.
- Add a CI pipeline (GitHub Actions has Windows, macOS arm64 and Linux runners) so releases don't depend on
  one PC.

## Suggested order

1. **Linux, CPU and NVIDIA:** least new code.
2. **macOS on Apple silicon:** Metal for Demucs and the aligner, Whisper on the CPU first.
3. **AMD:** ROCm on Linux, then a DirectML experiment on Windows.
