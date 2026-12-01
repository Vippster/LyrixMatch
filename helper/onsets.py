"""Snap line start times to where the singing really begins.

Whisper places word times from where its attention peaks, which for sung words is often a few tenths
of a second before the voice comes in (inside the silence or the previous note's tail). The isolated
vocals are available, so each line start is moved to the nearest real onset in them.
Pure numpy; no models."""
import numpy as np

HOP = 160    # 10 ms at 16 kHz
FRAME = 320  # 20 ms analysis window


def loudness_db(samples):
    """Smoothed loudness envelope in dB, one value per 10 ms."""
    x = np.asarray(samples, dtype=np.float32)
    n = max(0, (len(x) - FRAME) // HOP + 1)
    if n < 10:
        return np.zeros(0, dtype=np.float32)
    sq = x * x
    c = np.concatenate(([0.0], np.cumsum(sq, dtype=np.float64)))
    idx = np.arange(n) * HOP
    rms = np.sqrt((c[idx + FRAME] - c[idx]) / FRAME)
    db = 20.0 * np.log10(rms + 1e-06)
    k = np.ones(3) / 3.0
    return np.convolve(np.pad(db, 1, mode='edge'), k, mode='valid').astype(np.float32)


def find_onsets(db, min_gap=0.12, min_voiced=0.12):
    """Times (s) where the voice starts after at least min_gap of quiet and stays on for min_voiced."""
    if len(db) == 0:
        return np.zeros(0)
    floor, peak = np.percentile(db, 10), np.percentile(db, 95)
    if peak - floor < 12:
        return np.zeros(0)
    thr = floor + 0.3 * (peak - floor)
    on = db > thr
    gap, keep = int(min_gap * 100), int(min_voiced * 100)
    out = []
    i = 1
    while i < len(on):
        if on[i] and not on[i - 1]:
            if i >= gap and on[i - gap:i].any():
                i += 1
                continue
            if on[i:i + keep].all():
                out.append(i / 100.0)
        i += 1
    return np.array(out)


def snap_lines(lines, samples, offset=0.0, before=0.5, after=0.8, min_shift=0.04):
    """Move each timed line's start to the nearest vocal onset. Word times keep their absolute
    positions. Returns how many lines moved. `offset` is where `samples` starts in the song."""
    db = loudness_db(samples)
    onsets = find_onsets(db) + float(offset)
    if len(onsets) == 0:
        return 0
    moved = 0
    timed = [l for l in lines if l.get('time') is not None and not l.get('interpolated')]
    for k, line in enumerate(timed):
        t = float(line['time'])
        lo = t - before
        hi = t + after
        if k > 0:
            lo = max(lo, float(timed[k - 1]['time']) + 0.3)
        if k + 1 < len(timed):
            hi = min(hi, float(timed[k + 1]['time']) - 0.1)
        cand = onsets[(onsets >= lo) & (onsets <= hi)]
        if len(cand) == 0:
            continue
        best = float(cand[np.argmin(np.abs(cand - t))])
        d = best - t
        if abs(d) < min_shift:
            continue
        line['time'] = round(best, 2)
        for w in line.get('words') or []:
            w['t'] = round(max(0.0, w['t'] - d), 2)
            w['e'] = round(max(w['t'], w['e'] - d), 2)
        moved += 1
    return moved


def drop_silent_words(words, samples, min_voiced=0.3, offset=0.0):
    """Remove words that sit where the isolated vocals are silent. Whisper invents text ("thank you",
    caption credits) over instrumentals; real singing always has vocal energy under it.
    words: [{"word","start","end"}] in seconds relative to `samples`. Returns (kept, dropped_count)."""
    db = loudness_db(samples)
    if len(db) == 0:
        return words, 0
    floor, peak = np.percentile(db, 10), np.percentile(db, 95)
    if peak - floor < 12:
        return words, 0
    voiced = db > floor + 0.2 * (peak - floor)
    kept = []
    for w in words:
        a = max(0, int((float(w['start']) - offset) * 100))
        b = min(len(voiced), max(a + 1, int((float(w['end']) - offset) * 100)))
        frac = float(voiced[a:b].mean()) if b > a else 1.0
        if frac >= min_voiced:
            kept.append(w)
    return kept, len(words) - len(kept)
