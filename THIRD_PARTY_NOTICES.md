# Third-party notices

LyrixMatch's own code is under the MIT licence (see `LICENSE`). The app and its optional AI
add-ons also contain other people's work, each under its own licence, listed here. **The MIT
licence does not apply to any of these components**; each stays under the terms named below.

## The app (installer)

| Component | Licence |
| --- | --- |
| Electron and Chromium | MIT (Electron); Chromium's licences are in `LICENSES.chromium.html` next to the app |
| JSZip 3.10.1 (with pako) | MIT (JSZip is dual-licensed MIT or GPLv3; used under MIT) |
| jsmediatags | BSD-3-Clause |

## AI runtime add-on (`lyrixmatch-ai-runtime-cpu` / `-nvidia`)

The runtime is a PyInstaller bundle of Python and these libraries (exact versions in
`helper/requirements.txt`):

| Component | Licence |
| --- | --- |
| Python 3.12 | Python Software Foundation License |
| PyTorch | BSD-3-Clause |
| CTranslate2, faster-whisper | MIT |
| Demucs (code) | MIT |
| Transformers, Accelerate, Tokenizers, Safetensors, Hugging Face Hub | Apache-2.0 |
| qwen-asr | Apache-2.0 |
| PyAV | BSD-3-Clause |
| FFmpeg (inside PyAV) | LGPL-2.1-or-later; source at https://ffmpeg.org. It is loaded as separate DLLs, which you may replace. |
| NumPy, SciPy, scikit-learn, pandas | BSD-3-Clause |
| librosa | ISC |
| nagisa | MIT |
| DyNet | Apache-2.0 |
| cmudict (CMU Pronouncing Dictionary) | BSD-2-Clause (dictionary data under its own permissive terms) |
| Other small Python packages | Each package's own permissive licence (MIT, BSD, Apache-2.0, PSF, ISC) |

### NVIDIA libraries (NVIDIA runtime only)

This project does not host or ship these files: the app downloads them on your PC from PyTorch's
own server (download.pytorch.org), inside PyTorch's official CUDA build.

Once installed, the NVIDIA runtime contains NVIDIA CUDA runtime libraries (cuBLAS, cuBLASLt, cudart, cuFFT,
cuSOLVER, cuSPARSE, NVRTC, nvJitLink, CUPTI) and cuDNN, as shipped inside PyTorch's CUDA build.
They are NVIDIA's property, used unmodified as the runtime part of this application under
the NVIDIA CUDA Toolkit End User License Agreement (https://docs.nvidia.com/cuda/eula/) and the
NVIDIA cuDNN Software License Agreement. **They are not open source and are not covered by
LyrixMatch's MIT licence.** They may be used only as part of LyrixMatch, on systems with NVIDIA
graphics cards. LyrixMatch is not sponsored or endorsed by NVIDIA.

## AI models (downloaded by the add-ons)

| Model | Source | Licence |
| --- | --- | --- |
| Whisper large-v3-turbo (CTranslate2 conversion) | OpenAI; downloaded from Hugging Face (dropbox-dash/faster-whisper-large-v3-turbo) | MIT |
| Demucs htdemucs weights | Meta, downloaded from Meta's server | MIT |
| Qwen3-ForcedAligner-0.6B | Qwen team, downloaded from Hugging Face | Apache-2.0 |
