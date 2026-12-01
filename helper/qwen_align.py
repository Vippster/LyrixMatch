"""Word timings with Qwen3-ForcedAligner (Qwen/Qwen3-ForcedAligner-0.6B, Apache-2.0).

A forced aligner is given the words and the audio and only has to say *when* each word is sung,
which is what Whisper's own word times are weakest at. Each timed lyric line is aligned on its
own slot of the isolated vocals (from its stamp to the next line's), so the aligner never sees
more than one line and repeated choruses cannot be mixed up. The line times are never changed.

The heavy imports (torch, qwen_asr) happen inside load_aligner(), so this module (and its
tests, which use a stand-in model) works without them."""

RATE = 16000
PAD_BEFORE = 0.3    # listen a little before the stamp, in case the line was stamped late
PAD_AFTER = 0.2     # ... and a little past the next line's stamp
MAX_SLOT = 30.0     # a slot that runs into a long instrumental is cut to this many seconds
MIN_CLIP = 0.25     # anything shorter cannot be aligned
BATCH = 8

LANGUAGES = {
    'en': 'English', 'zh': 'Chinese', 'yue': 'Cantonese', 'fr': 'French', 'de': 'German',
    'it': 'Italian', 'ja': 'Japanese', 'ko': 'Korean', 'pt': 'Portuguese', 'ru': 'Russian', 'es': 'Spanish',
}


def language_name(code):
    """Whisper-style code ('en') or a name ('English') -> the name Qwen3 expects. English if unknown."""
    if not code:
        return 'English'
    c = str(code).strip()
    if c.lower() in LANGUAGES:
        return LANGUAGES[c.lower()]
    for name in LANGUAGES.values():
        if c.lower() == name.lower():
            return name
    return 'English'


def load_aligner(model_dir, device):
    """Loads the aligner from a local folder (never the internet) on 'cuda' or 'cpu'."""
    import torch
    from qwen_asr import Qwen3ForcedAligner
    if device == 'cuda':
        return Qwen3ForcedAligner.from_pretrained(model_dir, dtype=torch.bfloat16, device_map='cuda:0')
    return Qwen3ForcedAligner.from_pretrained(model_dir, dtype=torch.float32, device_map='cpu')


def _field(item, name):
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


def _to_words(items, clip_start, clip_len):
    """Aligner output -> [{"word","start","end"}] in song seconds. Accepts objects or dicts with
    text/start_time/end_time; times that are clearly milliseconds are converted."""
    rows = []
    for it in items or []:
        text, s, e = _field(it, 'text'), _field(it, 'start_time'), _field(it, 'end_time')
        if text is None or s is None or e is None:
            continue
        rows.append((str(text), float(s), float(e)))
    if not rows:
        return []
    if max(e for _, _, e in rows) > clip_len * 5 + 1:   # e.g. 2350 for a 4 s clip: milliseconds
        rows = [(t, s / 1000.0, e / 1000.0) for t, s, e in rows]
    return [{'word': t, 'start': clip_start + s, 'end': clip_start + max(e, s)} for t, s, e in rows]


def clip_for_slot(samples, t0, t1, offset=0.0):
    """(clip, clip_start_seconds) for one line's slot. `offset` is where `samples` starts in the song."""
    a = max(offset, t0 - PAD_BEFORE)
    b = min(t1 + PAD_AFTER, t0 + MAX_SLOT)
    lo = max(0, int(round((a - offset) * RATE)))
    hi = min(len(samples), int(round((b - offset) * RATE)))
    return samples[lo:hi], lo / RATE + offset


def align_slots(model, slots, samples, offset=0.0, language='English', progress=None, batch=BATCH):
    """slots: [(line, t0, t1)] (see matcher.fill_slots). Returns ({line index: words}, failures).
    A batch that fails is retried one line at a time, so one bad line cannot sink the rest;
    a line that still fails is simply left out (it gets estimated word times later)."""
    jobs = []
    for line, t0, t1 in slots:
        clip, start = clip_for_slot(samples, t0, t1, offset)
        if len(clip) >= int(MIN_CLIP * RATE):
            jobs.append((line['index'], line['text'], clip, start))
    per_line, failures = {}, 0

    def run(chunk):
        res = model.align(audio=[(c, RATE) for _, _, c, _ in chunk], text=[t for _, t, _, _ in chunk],
                          language=[language] * len(chunk))
        if len(res) != len(chunk):
            raise RuntimeError(f'aligner returned {len(res)} results for {len(chunk)} lines')
        for (idx, _, clip, start), items in zip(chunk, res):
            per_line[idx] = _to_words(items, start, len(clip) / RATE)

    for k in range(0, len(jobs), batch):
        chunk = jobs[k:k + batch]
        try:
            run(chunk)
        except Exception:
            for job in chunk:
                try:
                    run([job])
                except Exception:
                    failures += 1
        if progress:
            progress(min(99, int(100 * min(len(jobs), k + batch) / max(1, len(jobs)))))
    return per_line, failures
