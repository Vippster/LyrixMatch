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


# ── Second pass: syllables ────────────────────────────────────────────────────

MIN_OVERLAP = 0.5    # the syllable pass must put a word at least half on top of where pass 1 did
MIN_SYLLABLE = 0.03  # shortest syllable kept (seconds)


def _clean_unit(text):
    """What Qwen3 itself keeps of a piece of text (letters, digits, apostrophes)."""
    import unicodedata
    return ''.join(ch for ch in text if ch == "'" or unicodedata.category(ch)[0] in 'LN')


def _syllable_plan(words, cmu):
    """[(display syllables, unit texts)] per word, and the line's syllable text for Qwen3.
    A word whose syllables cannot all be sent on their own is sent whole."""
    import syllables
    plan, units = [], []
    for w in words:
        parts = syllables.split_word(w['w'], cmu)
        texts = [_clean_unit(p) for p in parts]
        if len(parts) < 2 or not all(texts):
            parts, texts = [w['w']], [_clean_unit(w['w'])]
        plan.append((parts, texts))
        units += [t for t in texts if t]
    return plan, ' '.join(units)


def _boundaries(w0, w1, unit_times):
    """Inner syllable boundaries for one word, in song seconds, or None if not plausible.
    w0/w1: the word's span from pass 1 (kept). unit_times: [(start, end)] from the syllable pass."""
    starts = [s for s, _ in unit_times]
    if any(b < a for a, b in zip(starts, starts[1:])):
        return None
    inner = starts[1:]
    if all(w0 + MIN_SYLLABLE <= b <= w1 - MIN_SYLLABLE for b in inner):
        return inner
    # The syllable pass placed the word a little differently: keep its proportions, inside pass 1's span.
    u0, u1 = unit_times[0][0], max(e for _, e in unit_times)
    overlap = min(u1, w1) - max(u0, w0)
    if u1 - u0 <= 0 or w1 - w0 <= 0 or overlap < MIN_OVERLAP * (w1 - w0):
        return None
    return [w0 + (b - u0) / (u1 - u0) * (w1 - w0) for b in inner]


def add_syllables(model, result, slots, samples, offset=0.0, language='English', cmu=None, progress=None, batch=BATCH):
    """Second pass: times the syllables of multi-syllable words. Each word keeps its start and
    end from pass 1; only the boundaries inside it come from this pass, and a word whose syllable
    times are not plausible is left as it was. Adds "parts" and "syl" ([{"x","t","e"}], times
    relative to the line like the word's own) to those words. Returns how many words got them."""
    slot_of = {line['index']: (t0, t1) for line, t0, t1 in slots}
    jobs, plans = [], {}
    for r in result:
        if r.get('estimated') or not r.get('words') or r['index'] not in slot_of:
            continue
        plan, text = _syllable_plan(r['words'], cmu)
        if not any(len(parts) > 1 for parts, _ in plan):
            continue
        t0, t1 = slot_of[r['index']]
        jobs.append(({'index': r['index'], 'text': text}, t0, t1))
        plans[r['index']] = (r, plan)
    if not jobs:
        return 0
    per_line, _ = align_slots(model, jobs, samples, offset, language, progress=progress, batch=batch)
    done = 0
    for idx, (r, plan) in plans.items():
        items = per_line.get(idx)
        if not items or len(items) != sum(len(texts) for _, texts in plan):
            continue
        line_time, k = float(r['time']), 0
        for w, (parts, texts) in zip(r['words'], plan):
            unit_times = [(it['start'], it['end']) for it in items[k:k + len(texts)]]
            k += len(texts)
            if len(parts) < 2:
                continue
            w0, w1 = line_time + w['t'], line_time + w['e']
            inner = _boundaries(w0, w1, unit_times)
            if inner is None:
                continue
            edges = [w0] + inner + [w1]
            pieces = [{'x': p, 't': round(edges[j] - line_time, 2), 'e': round(edges[j + 1] - line_time, 2)}
                      for j, p in enumerate(parts)]
            w['parts'] = pieces
            w['syl'] = [dict(p) for p in pieces]
            done += 1
    return done
