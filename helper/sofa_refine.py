"""EXPERIMENTAL: syllable and sound timings with SOFA (Singing-Oriented Forced Aligner).

Runs with the separate SOFA environment (helper\\sofa\\.venv, made by
`build_helper.py --setup-sofa`), not inside lyrix-align.exe. For each timed lyric line it
cuts that line's slot out of the isolated vocals (44.1 kHz, what the English SOFA model was
trained on), lets SOFA time every sound, and turns the result into words with sound-level
parts and syllables. Line times are never changed; lines SOFA cannot do are left out, so the
app keeps their earlier word times.

Prints the same JSON lines as lyrix-align: progress, then one result or error."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import align  # noqa: E402  (decode_audio_fallback, audio_fingerprint, pin_torch_hub_dir, torch_cuda, watch_parent)
import phonemes  # noqa: E402
from matcher import _display_words, fill_slots, tokenize  # noqa: E402

SOFA_RATE = 44100
MAX_CLIP = 29.0      # the English model was trained on pieces of at most 30 s
PAD_BEFORE = 0.15


def emit(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + '\n')
    sys.stdout.flush()


def log(msg):
    sys.stderr.write(f'[sofa] {msg}\n')
    sys.stderr.flush()


def fail(code, message):
    emit({'type': 'error', 'code': code, 'message': message})
    sys.exit(1)


def read_wav_mono(path):
    with wave.open(path, 'rb') as w:
        n, ch, rate = w.getnframes(), w.getnchannels(), w.getframerate()
        data = np.frombuffer(w.readframes(n), dtype='<i2').astype(np.float32) / 32768.0
    return (data.reshape(-1, ch).mean(axis=1) if ch > 1 else data), rate


def write_wav_mono(path, samples, rate):
    with wave.open(path, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(samples, -1.0, 1.0) * 32767).astype('<i2').tobytes())


def vocals_44k(audio_path, cache_dir):
    """Isolated vocals at 44.1 kHz mono, remembered next to the app's own (16 kHz) vocals."""
    cached = None
    if cache_dir:
        try:
            os.makedirs(cache_dir, exist_ok=True)
            cached = os.path.join(cache_dir, align.audio_fingerprint(audio_path) + '-44k.wav')
            if os.path.isfile(cached) and os.path.getsize(cached) > 4096:
                emit({'type': 'progress', 'stage': 'cached', 'percent': 100})
                return read_wav_mono(cached)[0]
        except Exception as e:
            log(f'vocal cache unavailable: {e}')
            cached = None
    emit({'type': 'progress', 'stage': 'separating', 'percent': -1})
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    align.pin_torch_hub_dir()
    model = get_model('htdemucs')
    model.eval()
    rate = int(model.samplerate)
    wav = align.decode_audio_fallback(audio_path, rate=rate, channels=2)
    tensor = torch.from_numpy(np.ascontiguousarray(wav))
    ref = tensor.mean(0)
    tensor = (tensor - ref.mean()) / (ref.std() + 1e-08)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    with torch.no_grad():
        try:
            out = apply_model(model, tensor[None], device=device, split=True, overlap=0.25, progress=False, num_workers=0)[0]
        except Exception as e:
            if device != 'cuda':
                raise
            log(f'graphics card failed ({e}); using the CPU')
            model.cpu()
            out = apply_model(model, tensor[None], device='cpu', split=True, overlap=0.25, progress=False, num_workers=0)[0]
    out = out * (ref.std() + 1e-08) + ref.mean()
    vocals = np.clip(out[model.sources.index('vocals')].mean(0).numpy(), -1.0, 1.0)
    if rate != SOFA_RATE:
        n = int(round(len(vocals) * SOFA_RATE / rate))
        vocals = np.interp(np.linspace(0, len(vocals) - 1, n), np.arange(len(vocals)), vocals).astype(np.float32)
    if cached:
        try:
            write_wav_mono(cached + '.part', vocals, SOFA_RATE)
            os.replace(cached + '.part', cached)
        except Exception as e:
            log(f'could not remember the vocals: {e}')
    return vocals


def load_cmu():
    try:
        import cmudict
        return cmudict.dict()
    except Exception as e:
        fail('separation_missing', f'The CMU pronouncing dictionary is missing from the SOFA environment ({e}). Run build_helper.py --setup-sofa again.')


def prepare(lines, vocals, cmu, work, duration):
    """Writes one .wav + .lab per line into work\\segments\\song and the dictionary SOFA needs.
    Returns (jobs, skipped): jobs = [(line, clip_start, display_words, token_words, name)]."""
    seg_dir = os.path.join(work, 'segments', 'song')
    os.makedirs(seg_dir, exist_ok=True)
    dictionary, jobs, skipped = {}, [], []
    for k, (line, t0, t1) in enumerate(fill_slots(lines, duration)):
        display = _display_words(line['text'])
        tokens = tokenize(line['text'])
        spelled, unknown = [], []
        for tok in tokens:
            hit = phonemes.pronounce(tok, cmu)
            if hit is None:
                unknown.append(tok)
            else:
                spelled.append(hit[0])
                dictionary[hit[0]] = hit[1]
        if unknown:
            skipped.append({'index': line['index'], 'reason': 'not in the pronouncing dictionary: ' + ', '.join(unknown)})
            continue
        a = max(0.0, t0 - PAD_BEFORE)
        b = min(t1, a + MAX_CLIP)
        clip = vocals[int(a * SOFA_RATE):int(b * SOFA_RATE)]
        if len(clip) < int(0.3 * SOFA_RATE):
            skipped.append({'index': line['index'], 'reason': 'too short'})
            continue
        name = f'line_{k:04d}'
        write_wav_mono(os.path.join(seg_dir, name + '.wav'), clip, SOFA_RATE)
        with open(os.path.join(seg_dir, name + '.lab'), 'w', encoding='utf-8') as f:
            f.write(' '.join(spelled))
        jobs.append((line, a, display, spelled, name))
    dict_path = os.path.join(work, 'english-cmu.txt')
    with open(dict_path, 'w', encoding='utf-8') as f:
        for word in sorted(dictionary):
            f.write(f"{word}\t{' '.join(dictionary[word])}\n")
    return jobs, skipped, os.path.join(work, 'segments'), dict_path


def run_sofa(sofa_dir, seg_root, dict_path):
    repo = os.path.join(sofa_dir, 'SOFA')
    ckpt = next((os.path.join(sofa_dir, 'model', f) for f in sorted(os.listdir(os.path.join(sofa_dir, 'model'))) if f.endswith('.ckpt')), None)
    if not ckpt:
        fail('model_missing', f'No SOFA checkpoint (.ckpt) in {os.path.join(sofa_dir, "model")}.')
    launcher = os.path.join(HERE, 'sofa_launch.py')   # infer.py, but reading audio with librosa
    cmd = [sys.executable, launcher, '--ckpt', ckpt, '--folder', seg_root, '--dictionary', dict_path, '--out_formats', 'TextGrid']
    log('running: ' + ' '.join(cmd))
    emit({'type': 'progress', 'stage': 'aligning', 'percent': -1})
    p = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, encoding='utf-8', errors='replace',
                       env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
    for line in (p.stdout + p.stderr).splitlines()[-60:]:
        log('  | ' + line)
    if p.returncode != 0:
        tail = ' / '.join(l for l in (p.stderr or p.stdout).strip().splitlines()[-6:])
        fail('align_failed', f'SOFA stopped with an error (code {p.returncode}): {tail[-700:]}')


def collect(jobs, seg_root):
    grids = {}
    for root, _, files in os.walk(seg_root):
        for f in files:
            if f.lower().endswith('.textgrid'):
                grids[os.path.splitext(f)[0]] = os.path.join(root, f)
    results, skipped = [], []
    for line, clip_start, display, spelled, name in jobs:
        path = grids.get(name)
        if not path:
            skipped.append({'index': line['index'], 'reason': 'SOFA wrote no result for this line'})
            continue
        with open(path, encoding='utf-8', errors='replace') as f:
            sofa_words = phonemes.words_from_textgrid(phonemes.parse_textgrid(f.read()), clip_start)
        words = phonemes.line_words_from_sofa(display, spelled, sofa_words, float(line['time']))
        if not words:
            skipped.append({'index': line['index'], 'reason': f'SOFA returned {len(sofa_words)} words for {len(spelled)}'})
            continue
        results.append({'index': line['index'], 'time': line['time'], 'words': words, 'source': 'sofa'})
    return results, skipped


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--audio', required=True)
    ap.add_argument('--lines-json', required=True)
    ap.add_argument('--sofa-dir', required=True, help='helper\\sofa (holds SOFA\\ and model\\)')
    ap.add_argument('--cache-dir')
    ap.add_argument('--parent-pid', type=int, default=0)
    ap.add_argument('--keep-work', action='store_true', help='keep the temporary folder (for debugging)')
    ap.add_argument('--vocals', help='use this 44.1 kHz vocals .wav instead of isolating them (testing/debugging)')
    args = ap.parse_args()
    if args.parent_pid:
        align.watch_parent(args.parent_pid)
    with open(args.lines_json, encoding='utf-8') as f:
        lines = json.load(f)
    if not lines:
        fail('failed', 'There are no timed lines.')
    cmu = load_cmu()
    vocals = read_wav_mono(args.vocals)[0] if args.vocals else vocals_44k(args.audio, args.cache_dir)
    duration = len(vocals) / SOFA_RATE
    work = tempfile.mkdtemp(prefix='lyrix-sofa-')
    try:
        jobs, skipped, seg_root, dict_path = prepare(lines, vocals, cmu, work, duration)
        if not jobs:
            fail('align_failed', 'No line could be prepared for SOFA. ' + '; '.join(f"line {s['index'] + 1}: {s['reason']}" for s in skipped[:5]))
        log(f'{len(jobs)} line(s) for SOFA, {len(skipped)} skipped')
        run_sofa(args.sofa_dir, seg_root, dict_path)
        emit({'type': 'progress', 'stage': 'matching', 'percent': 99})
        results, more = collect(jobs, seg_root)
        skipped += more
    finally:
        if args.keep_work:
            log(f'work folder kept: {work}')
        else:
            shutil.rmtree(work, ignore_errors=True)
    emit({'type': 'result', 'sofa': True, 'lines': results, 'skipped': skipped, 'device': {'align': 'sofa'}})


if __name__ == '__main__':
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        fail('failed', f'{type(e).__name__}: {e}')
