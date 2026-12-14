"""Release check for a helper build: runs it through the app's three real jobs on one song,
times each job, and compares the results with a reference run of another build.

    python runtime_check.py EXE SONG LYRICS.txt OUT_DIR [--device cpu] [--ref REF_DIR]

Jobs (the same arguments main.js passes):
  isolate  Demucs separates the vocals afresh (compared with the reference vocals by signal-to-noise)
  lines  Whisper line timing, then Qwen3 words and syllables
  dictate  Whisper writes the lyrics from the vocals
  fill  Whisper word times for the lines the first job timed
Demucs shifts the audio by a random amount each run, so the jobs after "isolate" all use one
fixed set of vocals (--vocals-cache, filled by the first run that uses it) to stay comparable.
Each job's result goes to OUT_DIR/<job>.json and the times to OUT_DIR/timings.json.
With --ref, it prints how far each result is from the reference build's.
"""
import argparse
import difflib
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, 'model')


def run_job(exe, args):
    t0 = time.time()
    p = subprocess.run([os.path.abspath(exe), *args], capture_output=True, text=True, encoding='utf-8', errors='replace')
    took = round(time.time() - t0, 1)
    result, errors = None, []
    for line in p.stdout.splitlines():
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if isinstance(msg, dict) and msg.get('type') == 'result':
            result = msg
        elif isinstance(msg, dict) and msg.get('type') == 'error':
            errors.append(msg)
    if result is None or result.get('wordsError'):
        # stderr ends in the helper's 45-second heartbeat tracebacks, so show its own error first.
        sys.exit(f'Job failed ({" ".join(args[:2])}): exit {p.returncode}\n{errors or (result or {}).get("wordsError")}\n'
                 f'{p.stderr[:1500]}\n...\n{p.stderr[-1500:]}')
    return result, took


TIME_KEYS = ('time', 't', 'e', 'start', 'end')


def times(x, out=None):
    """Every time value in a result, in order (lines, words, syllables)."""
    out = [] if out is None else out
    if isinstance(x, dict):
        for k, v in x.items():
            if k in TIME_KEYS and isinstance(v, (int, float)):
                out.append(v)
            elif k not in ('heardPreview', 'vocals', 'device'):
                times(v, out)
    elif isinstance(x, list):
        for v in x:
            times(v, out)
    return out


def compare(job, a, b):
    if job == 'dictate':
        ta = ' '.join(l.get('text', '') for l in a.get('lines', []))
        tb = ' '.join(l.get('text', '') for l in b.get('lines', []))
        return f'{len(a.get("lines", []))} vs {len(b.get("lines", []))} lines, text similarity {difflib.SequenceMatcher(None, ta, tb).ratio():.3f}'
    ta, tb = times(a), times(b)
    if len(ta) != len(tb):
        return f'DIFFERENT SHAPE: {len(ta)} vs {len(tb)} time values'
    d = max((abs(x - y) for x, y in zip(ta, tb)), default=0.0)
    return f'{len(ta)} time values, max diff {d:.3f}s'


def read_wav(path):
    with wave.open(path) as w:
        raw = w.readframes(w.getnframes())
        kind = {2: np.int16, 4: np.int32}[w.getsampwidth()]
        return np.frombuffer(raw, dtype=kind).astype(np.float64)


def snr(a, b):
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    return 10 * np.log10(np.sum(b ** 2) / max(np.sum((a - b) ** 2), 1e-12))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('exe'); ap.add_argument('song'); ap.add_argument('lyrics'); ap.add_argument('out')
    ap.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    ap.add_argument('--ref', help='OUT_DIR of a reference run to compare with')
    ap.add_argument('--vocals-cache', required=True, help='vocal cache folder shared by every build being compared')
    ap.add_argument('--whisper-dir', default=os.path.join(MODEL, 'whisper-turbo'), help='Whisper model to test (default: helper/model/whisper-turbo)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fresh = tempfile.mkdtemp(prefix='lyrix-check-')
    base = ['--audio', a.song, '--model-dir', a.whisper_dir, '--device', a.device]
    common = [*base, '--separate', '--cache-dir', a.vocals_cache, '--snap-onsets']
    timings, results = {}, {}
    results['isolate'], timings['isolate'] = run_job(a.exe, ['--isolate', *base, '--cache-dir', fresh])
    vocals = read_wav(results['isolate']['vocals'])
    np.save(os.path.join(a.out, 'vocals.npy'), vocals.astype(np.float32))
    results['lines'], timings['lines'] = run_job(a.exe, ['--lyrics', a.lyrics, *common, '--then-words',
                                                         '--aligner-dir', os.path.join(MODEL, 'qwen3-forced-aligner'), '--syllables'])
    results['dictate'], timings['dictate'] = run_job(a.exe, ['--dictate', *common])
    text = open(a.lyrics, encoding='utf-8').read().splitlines()
    lines = [{'index': l['index'], 'time': l['time'], 'text': text[l['index']]} for l in results['lines']['lines']
             if isinstance(l.get('time'), (int, float)) and text[l['index']].strip()]
    lines_json = os.path.join(fresh, 'lines.json')
    with open(lines_json, 'w', encoding='utf-8') as f:
        json.dump(lines, f)
    results['fill'], timings['fill'] = run_job(a.exe, ['--fill-words', '--lines-json', lines_json, *common, '--aligner', 'whisper'])
    for job, res in results.items():
        with open(os.path.join(a.out, f'{job}.json'), 'w', encoding='utf-8') as f:
            json.dump(res, f, indent=1)
    with open(os.path.join(a.out, 'timings.json'), 'w', encoding='utf-8') as f:
        json.dump(timings, f)
    print('seconds:', timings)
    print('devices:', {job: res.get('device') for job, res in results.items()})
    if a.ref:
        ref_t = json.load(open(os.path.join(a.ref, 'timings.json'), encoding='utf-8'))
        print(f"isolate: {timings['isolate']}s vs {ref_t['isolate']}s reference; vocals {snr(vocals, np.load(os.path.join(a.ref, 'vocals.npy')).astype(np.float64)):.1f} dB SNR")
        for job in ('lines', 'dictate', 'fill'):
            ref = json.load(open(os.path.join(a.ref, f'{job}.json'), encoding='utf-8'))
            print(f'{job}: {timings[job]}s vs {ref_t[job]}s reference; {compare(job, results[job], ref)}')


if __name__ == '__main__':
    main()
