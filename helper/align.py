#!/usr/bin/env python3
"""LyrixMatch auto-align helper.

Usage:
  lyrix-align --audio SONG.flac --lyrics lyrics.txt --model-dir ./model [--language en]
  lyrix-align --words-json words.json --lyrics lyrics.txt        (skip transcription; for testing)

Prints one JSON object per line on stdout:
  {"type":"progress","stage":"loading"|"separating"|"transcribing"|"matching","percent":0-100 (-1 = unknown)}
  {"type":"result","lines":[{index,time,confidence,interpolated}...],"language":"en","duration":123.4}
  {"type":"error","code":"model_missing"|"audio_failed"|"failed","message":"..."}
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matcher import align_lines, split_into_lines, hallucination_kind, fill_words, fill_slots
from onsets import snap_lines, drop_silent_words, guard_words

global WINDOW, CACHE_DIR, DEVICE, VOCALS_PATH, VOCAL_SAMPLES, SNAP
WINDOW = None        # (start, end) seconds when only part of the song is processed
CACHE_DIR = None     # where each song's isolated vocals are kept
DEVICE = 'auto'      # 'auto' (graphics card if usable) or 'cpu'
VOCALS_PATH = None   # cached vocals file for this song, reported back to the app
USED = {'separate': 'cpu', 'transcribe': 'cpu', 'align': None}
CACHE_VERSION = 'htdemucs-v1'


def add_cuda_library_paths():
    """Make the loader see NVIDIA's runtime DLLs before PyTorch or CTranslate2 open CUDA.
    PyTorch's CUDA build carries cuBLAS and cuDNN in torch/lib; CTranslate2 (Whisper) loads the
    same DLLs from there, so the bundle holds one copy. Older builds and dev setups may also have
    the nvidia-* pip packages (nvidia/*/bin|lib), which are added too."""
    base = getattr(sys, '_MEIPASS', None)
    roots = [base] if base else []
    try:
        import site
        roots += site.getsitepackages()
    except Exception:
        pass
    dirs = []
    for root in roots:
        dirs.append(os.path.join(root, 'torch', 'lib'))
        nv = os.path.join(root, 'nvidia')
        if os.path.isdir(nv):
            dirs += [os.path.join(nv, sub, leaf) for sub in os.listdir(nv) for leaf in ('bin', 'lib')]
    for d in dirs:
        if not os.path.isdir(d):
            continue
        os.environ['PATH'] = d + os.pathsep + os.environ.get('PATH', '')
        if hasattr(os, 'add_dll_directory'):
            try:
                os.add_dll_directory(d)
            except OSError:
                pass


def torch_cuda():
    if DEVICE == 'cpu':
        return False
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def ct2_cuda():
    if DEVICE == 'cpu':
        return False
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def audio_fingerprint(audio_path):
    """Content hash of the decoded audio (8 kHz mono, quantised), so the cache survives renaming,
    moving or re-tagging the file, and a different recording never matches the wrong entry."""
    import hashlib
    import numpy as np
    samples = decode_audio_fallback(audio_path, rate=8000, channels=1)
    q = np.round(samples * 127).astype(np.int8)
    h = hashlib.sha1()
    h.update(CACHE_VERSION.encode())
    h.update(str(len(q)).encode())
    h.update(q.tobytes())
    return h.hexdigest()[:24]


def write_wav16(path, samples):
    import wave
    with wave.open(path, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((samples.clip(-1.0, 1.0) * 32767).astype('<i2').tobytes())


def cached_vocals_path(key):
    return os.path.join(CACHE_DIR, key + '.wav')


def slice_window(samples):
    """Cut 16 kHz samples down to WINDOW (if any)."""
    if not WINDOW:
        return samples
    lo = int(max(0.0, WINDOW[0]) * 16000)
    hi = int(WINDOW[1] * 16000) if WINDOW[1] else len(samples)
    out = samples[lo:hi]
    if len(out) < 16000:
        fail('audio_failed', 'That stretch of the song is too short to listen to.')
    return out


VOCAL_SAMPLES = None  # isolated vocals (16 kHz mono) when --separate was used
SNAP = False          # --snap-onsets


def snap_to_vocals(lines):
    if not SNAP or VOCAL_SAMPLES is None:
        return 0
    try:
        n = snap_lines(lines, VOCAL_SAMPLES, offset=WINDOW[0] if WINDOW else 0.0)
        log(f'snapped {n} of {len(lines)} line starts to the vocal onsets')
        return n
    except Exception as e:
        log(f'onset snapping skipped: {e}')
        return 0


def emit(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + '\n')
    sys.stdout.flush()


_T0 = __import__('time').time()


def log(msg):
    """Timestamped trace line on stderr; the app saves these to helper.log so a stall can be diagnosed."""
    try:
        sys.stderr.write(f"[{__import__('time').time() - _T0:7.1f}s] {msg}\n")
        sys.stderr.flush()
    except Exception:
        pass


def fail(code, message, status=1):
    emit({'type': 'error', 'code': code, 'message': message})
    sys.exit(status)


def decode_audio_fallback(path, rate=16000, channels=1):
    """Decode to float32 samples ourselves, shape (n,) for mono or (channels, n).
    Used when the installed PyAV is incompatible with faster-whisper's own decoder
    (PyAV 19 dropped the `metadata_errors` option it passes), and for Demucs input."""
    import av
    import numpy as np
    layout = 'mono' if channels == 1 else 'stereo'
    resampler = av.audio.resampler.AudioResampler(format='s16', layout=layout, rate=rate)
    chunks = []
    container = av.open(path)
    try:
        stream = next(s for s in container.streams if s.type == 'audio')
        def collect(frames):
            if frames is None:
                return
            if not isinstance(frames, (list, tuple)):
                frames = [frames]
            for fr in frames:
                chunks.append(fr.to_ndarray().reshape(-1, channels))
        for packet in container.demux(stream):
            for frame in packet.decode():
                frame.pts = None
                collect(resampler.resample(frame))
        collect(resampler.resample(None))
    finally:
        container.close()
    if not chunks:
        raise RuntimeError('no audio could be decoded from this file')
    data = np.concatenate(chunks, axis=0).astype(np.float32) / 32768.0
    return data[:, 0] if channels == 1 else data.T


def pin_torch_hub_dir():
    """Force PyTorch's model cache to <TORCH_HOME>/hub (the app's own folder), whatever
    the environment says, and return the checkpoints folder path."""
    import torch
    home = os.environ.get('TORCH_HOME')
    if home:
        torch.hub.set_dir(os.path.join(home, 'hub'))
    return os.path.join(torch.hub.get_dir(), 'checkpoints')


def separate_vocals(audio_path):
    """Isolate the singing with Demucs (htdemucs) and return 16 kHz mono float32 samples.
    Heavy: needs `pip install demucs` (pulls in PyTorch). Uses an NVIDIA card when allowed and
    available, otherwise the CPU. The result is cached per song when a cache folder is given."""
    global VOCALS_PATH
    import tempfile
    import wave
    import numpy as np
    key = None
    if CACHE_DIR:
        try:
            os.makedirs(CACHE_DIR, exist_ok=True)
            key = audio_fingerprint(audio_path)
            hit = cached_vocals_path(key)
            if os.path.isfile(hit) and os.path.getsize(hit) > 4096:
                emit({'type': 'progress', 'stage': 'cached', 'percent': 100})
                USED['separate'] = 'cache'
                VOCALS_PATH = hit
                return slice_window(decode_audio_fallback(hit, rate=16000, channels=1))
        except SystemExit:
            raise
        except Exception:
            key = None
    try:
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
    except Exception as e:
        fail('separation_missing', f'Vocal separation needs Demucs (pip install demucs): {e}')
    emit({'type': 'progress', 'stage': 'separating', 'percent': -1})
    try:
        ckpt_dir = pin_torch_hub_dir()
        # The weights ship with the app; never let Demucs go to the internet for them
        # in the middle of a song.
        if not os.path.isdir(ckpt_dir) or not any(f.endswith('.th') for f in os.listdir(ckpt_dir)):
            fail('separation_missing', f'The built-in Demucs model is missing from {ckpt_dir}.')
        model = get_model('htdemucs')
        model.eval()
        rate = int(model.samplerate)
        wav = decode_audio_fallback(audio_path, rate=rate, channels=2)
        windowed = bool(WINDOW)
        if windowed:
            lo = int(max(0.0, WINDOW[0]) * rate)
            hi = int(WINDOW[1] * rate) if WINDOW[1] else wav.shape[1]
            wav = wav[:, lo:hi]
            if wav.shape[1] < rate:
                fail('audio_failed', 'That stretch of the song is too short to listen to.')
        tensor = torch.from_numpy(np.ascontiguousarray(wav))
        ref = tensor.mean(0)
        tensor = (tensor - ref.mean()) / (ref.std() + 1e-08)
        device = 'cuda' if torch_cuda() else 'cpu'
        with torch.no_grad():
            try:
                out = apply_model(model, tensor[None], device=device, split=True, overlap=0.25, progress=False, num_workers=0)[0]
            except Exception as e:
                if device != 'cuda':
                    raise
                emit({'type': 'progress', 'stage': 'separating', 'percent': -1, 'note': f'graphics card failed ({e}); using the CPU'})
                device = 'cpu'
                model.cpu()
                out = apply_model(model, tensor[None], device='cpu', split=True, overlap=0.25, progress=False, num_workers=0)[0]
        USED['separate'] = device
        out = out * (ref.std() + 1e-08) + ref.mean()
        vocals = out[model.sources.index('vocals')].mean(0).numpy()
        vocals = np.clip(vocals, -1.0, 1.0)
        fd, tmp = tempfile.mkstemp(suffix='.wav')
        os.close(fd)
        try:
            with wave.open(tmp, 'wb') as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(rate)
                w.writeframes((vocals * 32767).astype('<i2').tobytes())
            samples = decode_audio_fallback(tmp, rate=16000, channels=1)
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        if key and not windowed:
            try:
                part = cached_vocals_path(key) + '.part'
                write_wav16(part, samples)
                os.replace(part, cached_vocals_path(key))
                VOCALS_PATH = cached_vocals_path(key)
            except Exception:
                pass
        return samples
    except SystemExit:
        raise
    except Exception as e:
        fail('separation_failed', f'Vocal separation failed: {e}')


def selftest():
    """Imports everything the helper needs and reports what is broken. build_helper.py runs this on the
    finished bundle, so a bundle that cannot start is caught when it is built, not on song number one."""
    errors = {}
    for mod in ('numpy', 'av', 'ctranslate2', 'faster_whisper', 'torch', 'demucs.pretrained', 'demucs.apply', 'qwen_asr'):
        try:
            __import__(mod)
        except BaseException as e:
            errors[mod] = f'{type(e).__name__}: {e}'.strip()[:300]
    emit({'type': 'selftest', 'ok': not errors, 'errors': errors})


def probe():
    """One JSON line: {"type":"probe","demucs":bool}. (Whether the weights are downloaded is
    checked by the app directly — importing PyTorch just to list a folder is slow.)"""
    info = {'type': 'probe', 'demucs': False, 'gpu': False, 'gpuName': '', 'ct2Gpu': False}
    add_cuda_library_paths()
    try:
        import demucs
        import torch
        info['demucs'] = True
        info['torchCuda'] = bool(torch.version.cuda)
        if torch.cuda.is_available():
            info['gpu'] = True
            info['gpuName'] = torch.cuda.get_device_name(0)
    except Exception as e:
        info['error'] = str(e)
    try:
        import ctranslate2
        info['ct2Gpu'] = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        pass
    emit(info)


CKPT_EXTS = ('.th', '.pt', '.pth')
MIN_CKPT_BYTES = 5 * 1024 * 1024


def _find_checkpoints(roots, max_depth=5, max_files=20000):
    """Looks for model checkpoint files under the given folders (bounded walk)."""
    found, seen = [], 0
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        base = root.rstrip('\\/').count(os.sep)
        for dirpath, dirnames, filenames in os.walk(root):
            if dirpath.count(os.sep) - base >= max_depth:
                dirnames[:] = []
            for fn in filenames:
                seen += 1
                if seen > max_files:
                    return found
                if not fn.lower().endswith(CKPT_EXTS): continue
                fp = os.path.join(dirpath, fn)
                try:
                    if os.path.getsize(fp) >= MIN_CKPT_BYTES:
                        found.append(fp)
                except OSError:
                    pass
    return found


def _download_htdemucs_directly(ckpt_dir):
    """Fallback: fetch the htdemucs checkpoint ourselves, using demucs' own file list.
    The expected SHA-256 prefix is part of the filename ('<sig>-<hashprefix>.th'),
    so a wrong URL or a corrupted download is rejected, never installed."""
    import hashlib
    import re
    import urllib.request
    import demucs
    remote = os.path.join(os.path.dirname(demucs.__file__), 'remote')
    sig = '955717e8'
    try:
        with open(os.path.join(remote, 'htdemucs.yaml'), encoding='utf-8') as f:
            m = re.search(r"models:\s*\[\s*['\"]?([0-9a-f]{8})", f.read())
            if m:
                sig = m.group(1)
    except OSError:
        pass
    rel_names = []
    with open(os.path.join(remote, 'files.txt'), encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line.startswith(sig) or ('/' in line and os.path.basename(line).startswith(sig)):
                rel_names.append(line)
    root = (os.environ.get('LYRIX_DEMUCS_ROOT') or 'https://dl.fbaipublicfiles.com/demucs/').rstrip('/') + '/'
    tried = []
    for rel in rel_names:
        base = os.path.basename(rel)
        want = base.rsplit('.', 1)[0].split('-', 1)[-1]
        for url in dict.fromkeys([root + rel, root + 'hybrid_transformer/' + base]):
            tmp = os.path.join(ckpt_dir, base + '.part')
            try:
                os.makedirs(ckpt_dir, exist_ok=True)
                h = hashlib.sha256()
                with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, 'wb') as out:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        h.update(chunk)
                        out.write(chunk)
                if not h.hexdigest().startswith(want):
                    raise RuntimeError('checksum mismatch')
                os.replace(tmp, os.path.join(ckpt_dir, base))
                return [base]
            except Exception as e:
                tried.append(f'{url} ({e})')
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
    raise RuntimeError('direct download failed: ' + '; '.join(tried or ["no matching entry in demucs' file list"]))


def fetch_demucs():
    """Gets the htdemucs weights into <TORCH_HOME>/hub/checkpoints and reports where they went."""
    import shutil
    emit({'type': 'progress', 'stage': 'downloading', 'percent': -1})
    notes = []
    try:
        ckpt_dir = pin_torch_hub_dir()
        from demucs.pretrained import get_model
        get_model('htdemucs')
    except Exception as e:
        fail('failed', f'Could not download the vocal-separation model: {e}')

    def have_files():
        return [f for f in (os.listdir(ckpt_dir) if os.path.isdir(ckpt_dir) else []) if f.endswith(CKPT_EXTS)]

    files = have_files()
    if not files:
        home = os.path.expanduser('~')
        roots = [os.path.join(os.environ.get('XDG_CACHE_HOME') or os.path.join(home, '.cache'), 'torch'),
                 os.path.join(home, '.cache', 'torch'), os.path.join(home, '.cache', 'demucs'),
                 os.environ.get('LOCALAPPDATA') and os.path.join(os.environ['LOCALAPPDATA'], 'torch')]
        for fp in _find_checkpoints([r for r in roots if r]):
            try:
                os.makedirs(ckpt_dir, exist_ok=True)
                shutil.copy2(fp, os.path.join(ckpt_dir, os.path.basename(fp)))
                notes.append(f'copied {fp}')
            except OSError as e:
                notes.append(f'could not copy {fp}: {e}')
        files = have_files()
    if not files:
        try:
            _download_htdemucs_directly(ckpt_dir)
        except Exception as e:
            notes.append(str(e))
        files = have_files()
    if not files:
        try:
            import demucs
            import torch
            info = f"torch {getattr(torch, '__version__', '?')}, demucs at {os.path.dirname(demucs.__file__)}, hub dir {ckpt_dir}"
        except Exception:
            info = f'hub dir {ckpt_dir}'
        fail('failed', f"The model could not be saved ({info}). {' | '.join(notes)}"[:900])
    emit({'type': 'fetched', 'dir': ckpt_dir, 'files': files})


def release_memory():
    """Give back memory a finished model held (above all on the graphics card), so the next model
    in the same run has room: Whisper is dropped before the Qwen3 aligner loads."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def transcribe(audio, model_dir, language, prompt, separate=False):
    if not (model_dir and os.path.isdir(model_dir) and os.path.exists(os.path.join(model_dir, 'model.bin'))):
        fail('model_missing', f'Speech model not found at {model_dir!r}. Run the helper build script to fetch it.')
    emit({'type': 'progress', 'stage': 'loading', 'percent': 0})
    log('importing faster-whisper')
    try:
        from faster_whisper import WhisperModel
    except Exception as e:
        fail('failed', f'faster-whisper is not installed: {e}')
    log('faster-whisper imported')
    if separate:
        log('isolating vocals')
        audio = separate_vocals(audio)
        global VOCAL_SAMPLES
        VOCAL_SAMPLES = audio
        log('vocals ready')
        emit({'type': 'progress', 'stage': 'loading', 'percent': 0})
    threads = max(1, (os.cpu_count() or 4) - 1)
    log('checking for a graphics card')
    attempts = ['cuda', 'cpu'] if ct2_cuda() else ['cpu']
    log(f'will try {attempts}')

    def load(device):
        log(f'loading speech model on {device} from {model_dir}')
        if device == 'cuda':
            m = WhisperModel(model_dir, device='cuda', compute_type='auto')
        else:
            m = WhisperModel(model_dir, device='cpu', compute_type='int8', cpu_threads=threads)
        log('speech model loaded')
        return m

    last_err = None
    for n, device in enumerate(attempts):
        try:
            model = load(device)
            emit({'type': 'progress', 'stage': 'transcribing', 'percent': 0})
            words, info = run_transcription(model, audio, language, prompt)
            USED['transcribe'] = device
            last_err = None
            break
        except SystemExit:
            raise
        except Exception as e:
            last_err = e
            if device == 'cuda':
                emit({'type': 'progress', 'stage': 'loading', 'percent': 0, 'note': f'graphics card failed ({e}); using the CPU'})
                continue
    model = None
    release_memory()
    if last_err is not None:
        fail('audio_failed', f'Could not read or transcribe the audio: {last_err}')
    if separate and not isinstance(audio, str):
        try:
            words, dropped = drop_silent_words(words, audio)
            if dropped:
                log(f'dropped {dropped} word(s) heard over silent stretches of the vocals')
        except Exception as e:
            log(f'silence check skipped: {e}')
    return words, info.language, float(info.duration or 0)


def run_transcription(model, audio, language, prompt):
    import inspect
    try:
        accepts = set(inspect.signature(model.transcribe).parameters)
    except (TypeError, ValueError):
        accepts = set()
    extra = {}
    if 'hallucination_silence_threshold' in accepts:
        extra['hallucination_silence_threshold'] = 1.5
    if 'no_speech_threshold' in accepts:
        extra['no_speech_threshold'] = 0.5
    if 'compression_ratio_threshold' in accepts:
        extra['compression_ratio_threshold'] = 2.2

    def run(source):
        segments, info = model.transcribe(
            source,
            language=language or None,
            word_timestamps=True,
            vad_filter=False,
            condition_on_previous_text=False,
            initial_prompt=prompt or None,
            beam_size=5,
            **extra,
        )
        words = []
        skipped = 0
        total = float(info.duration or 0) or 1.0
        for seg in segments:
            kind = hallucination_kind(getattr(seg, 'text', ''))
            no_speech = float(getattr(seg, 'no_speech_prob', 0.0) or 0.0)
            logprob = float(getattr(seg, 'avg_logprob', 0.0) or 0.0)
            ratio = float(getattr(seg, 'compression_ratio', 0.0) or 0.0)
            invented = (kind == 'credit'
                        or (kind == 'filler' and (no_speech > 0.3 or logprob < -0.6))
                        or (no_speech > 0.7 and logprob < -0.8)
                        or ratio > 2.6)
            if invented:
                skipped += 1
                emit({'type': 'progress', 'stage': 'transcribing', 'percent': min(99, int(100 * float(seg.end) / total))})
                continue
            for w in seg.words or []:
                words.append({'word': w.word, 'start': float(w.start), 'end': float(w.end),
                              'prob': float(getattr(w, 'probability', 1.0) or 0.0)})
            emit({'type': 'progress', 'stage': 'transcribing', 'percent': min(99, int(100 * float(seg.end) / total))})
        if skipped:
            log(f"ignored {skipped} segment(s) that looked invented (credits, 'thank you' over silence, loops)")
        return words, info

    try:
        return run(audio)
    except TypeError as e:
        # PyAV 19 removed the `metadata_errors` option that faster-whisper passes when it
        # decodes a file itself. Only that failure is handled here: decode the audio
        # ourselves and hand Whisper the samples instead of the path.
        if 'metadata_errors' not in str(e) or not isinstance(audio, str):
            raise
        return run(decode_audio_fallback(audio))


def dictate_main(args):
    """Dictation: Whisper (turbo) writes the lyrics from the isolated vocals. Its own word
    times become the line times, so there is no separate timing pass."""
    if args.words_json:
        with open(args.words_json, encoding='utf-8') as f:
            words = json.load(f)
        language, duration = args.language or '', 0.0
    else:
        if not args.audio:
            fail('failed', '--audio is required')
        words, language, duration = transcribe(args.audio, args.model_dir, args.language, None, args.separate)
    if WINDOW and WINDOW[0]:
        words = [{**w, 'start': w['start'] + WINDOW[0], 'end': w['end'] + WINDOW[0]} for w in words]
    emit({'type': 'progress', 'stage': 'matching', 'percent': 99})
    lines = split_into_lines(words, capital_breaks=not language or language.lower().startswith('en'))
    snapped = snap_to_vocals(lines)
    emit({'type': 'result', 'dictation': True, 'snapped': snapped, 'lines': lines, 'language': language,
          'duration': duration, 'wordsHeard': len(words), 'device': USED, 'vocals': VOCALS_PATH})


def isolate_main(args):
    """Make sure this song's vocals are in the cache and report where they are."""
    if not args.audio or not CACHE_DIR:
        fail('failed', '--audio and --cache-dir are required')
    global WINDOW
    WINDOW = None
    separate_vocals(args.audio)
    key = audio_fingerprint(args.audio)
    path = cached_vocals_path(key)
    if not os.path.isfile(path):
        fail('separation_failed', 'The vocals could not be saved to the cache.')
    emit({'type': 'result', 'vocals': path, 'device': USED})


def fill_words_main(args):
    """Word times for lines that are already timed. The line times come from the app and are
    never changed; each line's words are matched only within its own slot of the song."""
    if not args.lines_json:
        fail('failed', '--lines-json is required')
    with open(args.lines_json, encoding='utf-8') as f:
        lines = json.load(f)
    if not lines:
        fail('failed', 'There are no timed lines to add word times to.')
    if args.aligner == 'qwen3' and not args.words_json:
        return fill_words_qwen(args, lines)
    prompt = ' '.join(str(l.get('text', '')).strip() for l in lines if str(l.get('text', '')).strip())[:600]
    if args.words_json:
        with open(args.words_json, encoding='utf-8') as f:
            words = json.load(f)
        language, duration = args.language or '', 0.0
    else:
        if not args.audio:
            fail('failed', '--audio is required')
        words, language, duration = transcribe(args.audio, args.model_dir, args.language, prompt, args.separate)
    if WINDOW and WINDOW[0]:
        words = [{**w, 'start': w['start'] + WINDOW[0], 'end': w['end'] + WINDOW[0]} for w in words]
    emit({'type': 'progress', 'stage': 'matching', 'percent': 99})
    result = fill_words(lines, words, duration or None)
    emit({'type': 'result', 'fill': True, 'lines': result, 'language': language, 'duration': duration,
          'wordsHeard': len(words), 'estimated': sum(1 for l in result if l['estimated']),
          'device': USED, 'vocals': VOCALS_PATH})


def fill_words_qwen(args, lines):
    """--fill-words with Qwen3: word times for lines the app has already timed."""
    if not (args.aligner_dir and os.path.isdir(args.aligner_dir)):
        fail('model_missing', f'The Qwen3 word aligner was not found at {args.aligner_dir!r}.')
    if not args.audio:
        fail('failed', '--audio is required')
    emit({'type': 'progress', 'stage': 'loading', 'percent': 0})
    if args.separate:
        log('isolating vocals')
        samples = separate_vocals(args.audio)
    else:
        samples = slice_window(decode_audio_fallback(args.audio, rate=16000, channels=1))
    try:
        out = qwen_word_pass(args, lines, samples)
    except AlignFailed as e:
        fail('align_failed', str(e))
    emit({'type': 'result', 'fill': True, **out, 'device': USED, 'vocals': VOCALS_PATH})


class AlignFailed(Exception):
    pass


def qwen_word_pass(args, lines, samples):
    """Word (and, with --syllables, syllable) times from Qwen3-ForcedAligner, one line slot at a
    time on `samples` (16 kHz mono, normally the isolated vocals). No speech recognition is needed:
    the words are already known, only their timing is not. Line times are never changed.
    Returns the result fields; raises AlignFailed when no line could be aligned at all."""
    import qwen_align
    offset = WINDOW[0] if WINDOW else 0.0
    duration = offset + len(samples) / 16000.0
    slots = fill_slots(lines, duration)
    language = qwen_align.language_name(args.language)
    attempts = ['cuda', 'cpu'] if torch_cuda() else ['cpu']
    per_line, failures, last_err, aligner, sections, stats = None, 0, None, None, False, {}
    for device in attempts:
        model = None
        try:
            emit({'type': 'progress', 'stage': 'loading_aligner', 'percent': 0})
            log(f'loading Qwen3 aligner on {device} from {args.aligner_dir}')
            model = qwen_align.load_aligner(args.aligner_dir, device)
            log('Qwen3 aligner loaded')
            emit({'type': 'progress', 'stage': 'aligning', 'percent': 0})
            report = lambda p: emit({'type': 'progress', 'stage': 'aligning', 'percent': p})
            # Sections need the aligner's own scores (the real Qwen3 aligner has them; a stand-in
            # that only offers align() is timed one line at a time).
            sections = getattr(args, 'word_align', 'sections') != 'lines' and (
                hasattr(model, 'model') or hasattr(model, 'timestamp_logprobs'))
            if not sections:
                per_line, failures = qwen_align.align_slots(model, slots, samples, offset, language, progress=report)
            else:
                per_line, failures, stats = qwen_align.align_sections(model, slots, samples, offset, language, progress=report)
                log(f"aligned {stats['sections']} section(s), stamps {stats['shift']:+.2f} s from the singing; "
                    f"{stats['undecided']} of {stats['timestamps']} word edges left to their neighbours; "
                    f"{stats['relined']} line(s) re-aligned on their own")
            if slots and failures and not per_line:
                raise RuntimeError(f'none of the {failures} lines could be aligned')
            USED['align'] = device
            last_err = None
            aligner = model
            break
        except SystemExit:
            raise
        except Exception as e:
            last_err, per_line = e, None
            log(f'Qwen3 aligner failed on {device}: {e}')
            if device == 'cuda':
                model = None
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                emit({'type': 'progress', 'stage': 'loading_aligner', 'percent': 0, 'note': f'graphics card failed ({e}); using the CPU'})
                continue
    if per_line is None:
        raise AlignFailed(f'The Qwen3 word aligner failed: {last_err}')
    # Lyrics timed elsewhere (LRCLIB, LRCmux) can be off by the same amount on every line. When the
    # singing shows that clearly, all line times move by it; the words were already decoded with it.
    line_shift = qwen_align.clear_offset(stats.get('shifts') or []) if getattr(args, 'fix_offset', False) else 0.0
    if line_shift:
        for line in lines:
            line['time'] = round(max(0.0, line['time'] + line_shift), 2)
        slots = fill_slots(lines, duration)
        log(f'every line was {abs(line_shift):.2f} s {"early" if line_shift > 0 else "late"}: all line times moved by {line_shift:+.2f} s')
    elif getattr(args, 'fix_offset', False) and stats.get('shifts'):
        sh = sorted(stats['shifts']); med = sh[len(sh) // 2]
        near = sum(1 for x in sh if abs(x - med) <= qwen_align.SHIFT_AGREE)
        log(f'line times kept: {near} of {len(sh)} lines within {qwen_align.SHIFT_AGREE:.2f} s of the {med:+.2f} s median')
    if failures:
        log(f'{failures} line(s) could not be aligned; their words will be spaced evenly')
    guarded = 0
    if sections:
        try:
            guarded, ended = guard_words(per_line, samples, offset)
            log(f'silence guard moved {guarded} word start(s); {ended} line end(s) set from the vocals')
        except Exception as e:
            log(f'silence guard skipped: {e}')
    emit({'type': 'progress', 'stage': 'matching', 'percent': 99})
    result = fill_words(lines, [], duration, per_line=per_line)
    grown = qwen_align.widen_short_words(result, {l['index']: t1 - t0 for l, t0, t1 in fill_slots(lines, duration)})
    if grown:
        log(f'{grown} short word(s) lengthened (at least {qwen_align.MIN_WORD:.2f} s, more in slower lines)')
    if sections:
        # Where the aligner heard each line start. Line times are kept as they are; this is only
        # reported, so the app can tell when a stamp is off from the singing (and could offer to move it).
        for r in result:
            ws = per_line.get(r['index'])
            if ws and not r['estimated']:
                r['heardTime'] = round(ws[0]['start'], 3)
    syllable_words = 0
    if args.syllables:
        # Second pass: syllables inside multi-syllable words. Anything that goes wrong here only
        # means no syllables - the word times from the first pass are already in `result`.
        try:
            import syllables
            cmu = syllables.load_cmu()
            log('syllable pass' + ('' if cmu else ' (no pronouncing dictionary: spelling rules only)'))
            emit({'type': 'progress', 'stage': 'syllables', 'percent': 0})
            syllable_words = qwen_align.add_syllables(
                aligner, result, slots, samples, offset, language, cmu,
                progress=lambda p: emit({'type': 'progress', 'stage': 'syllables', 'percent': p}))
            log(f'syllables timed in {syllable_words} word(s)')
        except Exception as e:
            log(f'syllable pass skipped: {e}')
    return {'aligner': 'qwen3', 'lines': result, 'language': language, 'duration': duration, 'lineShift': line_shift,
            'wordsHeard': sum(len(v) for v in per_line.values()), 'estimated': sum(1 for l in result if l['estimated']),
            'syllableWords': syllable_words}


def qwen_check(model_dir):
    """Build check: load Qwen3-ForcedAligner from `model_dir` and align a short synthetic clip.
    Proves the bundle has everything the aligner needs at run time, not just at import time."""
    import numpy as np
    import qwen_align
    device = 'cuda' if torch_cuda() else 'cpu'
    try:
        model = qwen_align.load_aligner(model_dir, device)
        t = np.arange(2 * 16000) / 16000.0
        clip = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        res = model.align(audio=[(clip, 16000)], text=['hello world'], language=['English'])
        words = qwen_align._to_words(res[0], 0.0, 2.0)
        import syllables
        cmu = syllables.load_cmu()
        sample = syllables.split_word('beautiful', cmu)
        ok = len(words) > 0 and cmu is not None and len(sample) == 3
        emit({'type': 'qwen-check', 'ok': ok, 'device': device, 'words': words, 'syllables': '·'.join(sample),
              **({} if cmu is not None else {'error': 'the CMU pronouncing dictionary (cmudict) is missing from the bundle'})})
    except Exception as e:
        emit({'type': 'qwen-check', 'ok': False, 'device': device, 'error': f'{type(e).__name__}: {e}'})


def watch_parent(pid):
    """Exit if the app that started this helper goes away (closed, crashed or killed), so the helper
    never lingers in the background. Checks the app's process directly; it does not touch stdin."""
    import threading
    import time

    def alive():
        if os.name == 'nt':
            import ctypes
            k32 = ctypes.windll.kernel32
            h = k32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
            if not h:
                return False
            try:
                return k32.WaitForSingleObject(h, 0) == 258  # WAIT_TIMEOUT: still running
            finally:
                k32.CloseHandle(h)
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    def wait():
        while True:
            time.sleep(3)
            try:
                if not alive():
                    os._exit(3)
            except Exception:
                return
    threading.Thread(target=wait, daemon=True).start()


def main():
    # The app reads our JSON as UTF-8; piped stdout on Windows defaults to the ANSI code page.
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('--audio')
    ap.add_argument('--lyrics', required=False, help='text file, one lyric line per line (blank lines kept)')
    ap.add_argument('--model-dir')
    ap.add_argument('--language')
    ap.add_argument('--words-json', help='precomputed [{word,start,end}] — skips transcription')
    ap.add_argument('--separate', action='store_true', help='isolate vocals with Demucs before transcribing (slow)')
    ap.add_argument('--window-start', type=float, help='only process audio from this second (re-align one line)')
    ap.add_argument('--window-end', type=float, help='only process audio up to this second')
    ap.add_argument('--dictate', action='store_true', help='write the lyrics from what is sung (no lyrics needed)')
    ap.add_argument('--cache-dir', help="folder where each song's isolated vocals are remembered")
    ap.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto', help='auto = NVIDIA graphics card if usable')
    ap.add_argument('--isolate', action='store_true', help='only isolate the vocals (and cache them), then exit')
    ap.add_argument('--snap-onsets', action='store_true', help='move each line start to the nearest real vocal onset')
    ap.add_argument('--parent-pid', type=int, default=0, help='exit when this process (the app) goes away')
    ap.add_argument('--selftest', action='store_true', help='check that every library the helper needs loads, then exit')
    ap.add_argument('--probe', action='store_true', help='print what this build supports and exit')
    ap.add_argument('--fetch-demucs', action='store_true', help='download the Demucs weights and exit')
    ap.add_argument('--fill-words', action='store_true', help='add word times to lines that are already timed (line times are kept)')
    ap.add_argument('--lines-json', help='with --fill-words: [{index,time,text}] of the timed lines')
    ap.add_argument('--aligner', choices=['whisper', 'qwen3'], default='whisper', help='with --fill-words: what times the words')
    ap.add_argument('--aligner-dir', help='with --aligner qwen3: folder holding Qwen3-ForcedAligner-0.6B')
    ap.add_argument('--syllables', action='store_true', help='with --aligner qwen3: also time the syllables inside words')
    ap.add_argument('--fix-offset', action='store_true', help='with --fill-words: move every line time when the singing shows they are all off by the same amount')
    ap.add_argument('--word-align', choices=['sections', 'lines'], default='sections',
                    help='with the Qwen3 aligner: sections = runs of lines in one pass, decoded together (default); lines = one line slot at a time (2.1.x)')
    ap.add_argument('--then-words', action='store_true', help='after timing the lines, time their words with --aligner-dir (Qwen3) on the same vocals')
    ap.add_argument('--qwen-check', metavar='DIR', help='build check: load the Qwen3 aligner from DIR and align a test clip')
    args = ap.parse_args()
    global WINDOW, CACHE_DIR, DEVICE, SNAP
    SNAP = bool(args.snap_onsets)
    if args.parent_pid:
        watch_parent(args.parent_pid)
    try:
        import faulthandler
        faulthandler.dump_traceback_later(45, repeat=True, file=sys.stderr)
    except Exception:
        pass
    log('helper started')
    CACHE_DIR = args.cache_dir or None
    DEVICE = 'cpu' if args.device == 'cpu' else 'auto'
    add_cuda_library_paths()
    if args.window_start is not None or args.window_end is not None:
        WINDOW = (args.window_start or 0.0, args.window_end or 0.0)
    if args.selftest:
        return selftest()
    if args.probe:
        return probe()
    if args.fetch_demucs:
        return fetch_demucs()
    if args.qwen_check:
        return qwen_check(args.qwen_check)

    if args.isolate:
        return isolate_main(args)
    if args.dictate:
        return dictate_main(args)
    if args.fill_words:
        return fill_words_main(args)
    if not args.lyrics:
        fail('failed', '--lyrics is required')
    with open(args.lyrics, encoding='utf-8') as f:
        lines = f.read().split('\n')
    # The lyrics themselves make the best prompt: Whisper spells names and slang the same way.
    prompt = ' '.join(l.strip() for l in lines if l.strip())[:600]

    if args.words_json:
        with open(args.words_json, encoding='utf-8') as f:
            words = json.load(f)
        language, duration = args.language or '', 0.0
    else:
        if not args.audio:
            fail('failed', '--audio is required')
        words, language, duration = transcribe(args.audio, args.model_dir, args.language, prompt, args.separate)

    if WINDOW and WINDOW[0]:
        words = [{**w, 'start': w['start'] + WINDOW[0], 'end': w['end'] + WINDOW[0]} for w in words]
    emit({'type': 'progress', 'stage': 'matching', 'percent': 99})
    result = align_lines(lines, words, duration or None)
    snapped = snap_to_vocals(result)
    heard = ''.join(w['word'] if w['word'].startswith(' ') else ' ' + w['word'] for w in words).strip()
    out = {'type': 'result', 'lines': result, 'language': language, 'duration': duration, 'wordsHeard': len(words), 'snapped': snapped, 'heardPreview': heard[:1500]}
    if args.then_words:
        out['words'], out['wordsError'] = then_words(args, lines, result)
    emit({**out, 'device': USED, 'vocals': VOCALS_PATH})


def then_words(args, lines, result):
    """Lines + words in one run: the lines Whisper just timed go straight to the Qwen3 aligner,
    on the vocals already in memory (no second separation, no second helper start). If the word
    pass fails the line times still come back, with the reason. Returns (words result, error)."""
    if not (args.aligner_dir and os.path.isdir(args.aligner_dir)):
        return None, f'The Qwen3 word aligner was not found at {args.aligner_dir!r}.'
    timed = [{'index': r['index'], 'time': r['time'], 'text': lines[r['index']]}
             for r in sorted(result, key=lambda r: r['time'])
             if 0 <= r['index'] < len(lines) and lines[r['index']].strip()]
    if not timed:
        return None, 'No lines were timed, so there are no words to time.'
    samples = VOCAL_SAMPLES
    if samples is None:
        samples = slice_window(decode_audio_fallback(args.audio, rate=16000, channels=1))
    release_memory()
    log(f'word pass on {len(timed)} timed line(s)')
    try:
        return qwen_word_pass(args, timed, samples), None
    except SystemExit:
        raise
    except Exception as e:
        log(f'word pass failed: {e}')
        return None, str(e)


if __name__ == '__main__':
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        fail('failed', str(e))
