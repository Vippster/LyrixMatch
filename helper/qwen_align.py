"""Word timings with Qwen3-ForcedAligner (Qwen/Qwen3-ForcedAligner-0.6B, Apache-2.0).

A forced aligner is given the words and the audio and only has to say *when* each word is sung,
which is what Whisper's own word times are weakest at. Words are aligned section by section
(align_sections: runs of lines in one clip of the isolated vocals, decoded together), so a line
stamped a little early or late still gets its own words; a line a section cannot place is tried
again on its own slot. align_slots (one line per clip) is the 2.1.x way, still used for the
syllable pass and with --word-align lines. The line times are never changed.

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


# ── Sections: several lines in one pass, decoded jointly ──────────────────────
#
# The per-line pass above trusts each line's stamp to bound its words: a line stamped late loses
# its first word to the line before, and the aligner has to put every word somewhere inside the
# slot even when the slot also holds ad-libs or backing vocals. Here a run of lines (a section) is
# aligned in one clip with room on both sides, and instead of taking each timestamp's single most
# likely time (and repairing the ones that come out of order afterwards), all of the section's
# timestamps are decoded together: the most likely set of times that never go backwards. Any
# timestamp may also be left undecided at a fixed cost (CATCH_ALL), so a word the model has no
# real idea about is not dragged onto ad-libs; it is placed between its neighbours instead.

SECTION_GAP = 8.0     # a gap this long between two line stamps starts a new section
MAX_SECTION = 90.0    # longer sections are split at their largest gap between lines
SECTION_BEFORE = 2.5  # each section's clip starts this far before its first stamp
SECTION_AFTER = 1.5   # ... and ends this far after its last line's slot
LAST_LINE = 8.0       # how long the last line of a section may run, at most
CATCH_ALL = 2.5       # cost (log-probability) of leaving one timestamp undecided (tuned on charted songs)
SEGMENT = 0.08        # seconds per Qwen3 timestamp class
PRIOR_TOL = 1.0       # second decode: a word may sit this far outside its line's (shifted) slot for free
PRIOR_SLOPE = 3.0     # ... and each second beyond that costs this much log-probability
UNSURE_LINE = 0.75    # a line with more than this share of its word edges undecided is left out
SMOOTH = 1            # 1: the decode scores each class with half of each neighbour's probability


def sections_of(slots, gap=SECTION_GAP, max_len=MAX_SECTION):
    """slots: [(line, t0, t1)] in time order (matcher.fill_slots). Returns [[slot, ...], ...]:
    runs of lines with no gap over `gap` between stamps, split at their largest inner gap until
    each spans at most `max_len` seconds (or is a single line)."""
    groups = []
    for slot in slots:
        if groups and slot[1] - groups[-1][-1][1] <= gap:
            groups[-1].append(slot)
        else:
            groups.append([slot])
    out, todo = [], groups[::-1]
    while todo:
        g = todo.pop()
        if len(g) > 1 and section_span(g)[1] - section_span(g)[0] > max_len:
            k = max(range(len(g) - 1), key=lambda i: g[i + 1][1] - g[i][1])
            todo += [g[k + 1:], g[:k + 1]]
        else:
            out.append(g)
    return out


def section_span(group):
    """(start, end) in song seconds of the audio one section is aligned on."""
    t0 = group[0][1]
    last_line, last_t0, last_t1 = group[-1]
    return t0 - SECTION_BEFORE, min(last_t1, last_t0 + LAST_LINE) + SECTION_AFTER


def clip_for_span(samples, a, b, offset=0.0):
    lo = max(0, int(round((a - offset) * RATE)))
    hi = min(len(samples), int(round((b - offset) * RATE)))
    return samples[lo:hi], lo / RATE + offset


def line_words(model, text, language):
    """The units Qwen3 will time in one line's text (its own tokenizer, so they match exactly)."""
    proc = getattr(model, 'aligner_processor', None)
    if proc is None:   # stand-in models in the tests
        return [w for w in (_clean_unit(t) for t in text.split()) if w]
    words, _ = proc.encode_timestamp(text, language)
    return list(words)


def timestamp_logprobs(model, clip, words, language):
    """log P(time class) for each of the 2 * len(words) timestamps (start, end per word),
    over the classes that lie inside the clip: array [2 * len(words), classes]."""
    fake = getattr(model, 'timestamp_logprobs', None)
    if fake is not None:
        return fake(clip, words, language)
    import numpy as np
    import torch
    from qwen_asr.inference.utils import normalize_audios
    text = '<|audio_start|><|audio_pad|><|audio_end|>' + '<timestamp><timestamp>'.join(words) + '<timestamp><timestamp>'
    inputs = model.processor(text=[text], audio=normalize_audios([(clip, RATE)]), return_tensors='pt', padding=True)
    inputs = inputs.to(model.model.device).to(model.model.dtype)
    with torch.inference_mode():
        logits = model.model.thinker(**inputs).logits[0]
    rows = logits[inputs['input_ids'][0] == model.timestamp_token_id].float()
    seg = float(getattr(model, 'timestamp_segment_time', SEGMENT * 1000)) / 1000.0
    classes = min(rows.shape[-1], int(len(clip) / RATE / seg) + 1)
    return torch.log_softmax(rows[:, :classes], dim=-1).cpu().numpy().astype(np.float64)


def viterbi(logp, catch_all=CATCH_ALL):
    """Best times that never go backwards: a class (or None, undecided) per row of logp
    [timestamps, classes]. Choosing class c for row i scores logp[i, c]; leaving row i undecided
    scores -catch_all. Times may repeat (a word's end can equal the next word's start)."""
    import numpy as np
    n, T = logp.shape
    if n == 0 or T == 0:
        return [None] * n
    score = np.zeros(T)                 # best total so far, by the class of the last decided row
    score[1:] = -np.inf                 # before any row is decided, "last class" is 0
    placed = np.zeros((n, T), dtype=bool)
    came = np.zeros((n, T), dtype=np.int32)
    idx = np.arange(T)
    for i in range(n):
        best = np.maximum.accumulate(score)
        arg = np.maximum.accumulate(np.where(score >= best, idx, 0))
        place = best + logp[i]
        stay = score - catch_all
        placed[i] = place >= stay
        came[i] = arg
        score = np.where(placed[i], place, stay)
    out, c = [None] * n, int(np.argmax(score))
    for i in range(n - 1, -1, -1):
        if placed[i, c]:
            out[i] = c
            c = int(came[i, c])
    return out


def smooth(logp, width=SMOOTH):
    """Each class also counts half the probability of its neighbours (`width` 1) on each side.
    Qwen3 spreads a confident time over neighbouring 80 ms classes, so the catch-all is compared
    with the probability of "about here", not of one exact class. The centre keeps full weight,
    so a sharp peak stays where it is."""
    import numpy as np
    if not width or logp.size == 0:
        return logp
    p = np.exp(logp)
    out = p.copy()
    out[:, 1:] += 0.5 * p[:, :-1]
    out[:, :-1] += 0.5 * p[:, 1:]
    return np.log(out + 1e-12)


def _fill_undecided(classes):
    """Undecided timestamps (None) get times between their decided neighbours, spread evenly.
    Returns (times as floats in classes, how many were undecided); None if nothing was decided."""
    known = [i for i, c in enumerate(classes) if c is not None]
    if not known:
        return None, len(classes)
    out = [float(c) if c is not None else None for c in classes]
    for i in range(known[0]):
        out[i] = out[known[0]]
    for i in range(known[-1] + 1, len(out)):
        out[i] = out[known[-1]]
    for a, b in zip(known, known[1:]):
        for i in range(a + 1, b):
            out[i] = out[a] + (out[b] - out[a]) * (i - a) / (b - a)
    return out, len(classes) - len(known)


def slot_prior(jobs, shift, n_classes_of, tol=None, slope=None):
    """Soft version of the per-line slots, for the second decode. Each word of a line should lie
    between its stamp and the next line's (both moved by `shift`, the song's own offset between
    stamps and singing), give or take `tol` seconds; every second further out costs `slope`.
    jobs: what the first pass aligned (see align_sections). Returns one array per job."""
    import numpy as np
    tol = PRIOR_TOL if tol is None else tol
    slope = PRIOR_SLOPE if slope is None else slope
    out = []
    for job in jobs:
        T = n_classes_of(job)
        t = job['start'] + np.arange(T) * SEGMENT
        rows = []
        for idx in job['owner']:
            lo, hi = job['bounds'][idx]
            lo, hi = lo + shift - tol, hi + shift + tol
            cost = -slope * (np.maximum(0.0, lo - t) + np.maximum(0.0, t - hi))
            rows += [cost, cost]
        out.append(np.stack(rows) if rows else np.zeros((0, T)))
    return out


def align_sections(model, slots, samples, offset=0.0, language='English', progress=None, catch_all=CATCH_ALL,
                   prior=True):
    """Like align_slots, but section by section with a joint (Viterbi) decode. Returns
    ({line index: [{"word","start","end"}]}, failures, stats). A section that fails is retried
    line by line the same way, so one bad stretch cannot sink the rest.

    Two decodes of the same scores (the model runs once): the first, free, gives the song's offset
    between line stamps and singing (the median over lines); the second keeps each line's words
    near its own slot moved by that offset (slot_prior). Without it a long, unclear section can
    squeeze several lines into a moment; with it, stamps that are all a bit early or late still
    cost nothing."""
    import numpy as np
    failures = 0
    stats = {'sections': 0, 'timestamps': 0, 'undecided': 0, 'shift': 0.0}
    groups = sections_of(slots)
    jobs = []

    def score(group, floor):
        a, b = section_span(group)
        a = max(a, offset, floor)
        clip, start = clip_for_span(samples, a, b, offset)
        if len(clip) < int(MIN_CLIP * RATE):
            raise RuntimeError('clip too short')
        owner, words, bounds = [], [], {}
        for line, t0, t1 in group:
            ws = line_words(model, line['text'], language)
            words += ws
            owner += [line['index']] * len(ws)
            bounds[line['index']] = (t0, t1)
        if not words:
            return
        logp = timestamp_logprobs(model, clip, words, language)
        if logp.shape[0] != 2 * len(words):
            raise RuntimeError(f'aligner returned {logp.shape[0]} timestamps for {len(words)} words')
        jobs.append({'group': group, 'start': start, 'words': words, 'owner': owner, 'bounds': bounds,
                     'logp': smooth(logp)})

    prev_t0 = None
    for n, group in enumerate(groups):
        # A section split off a longer one may sit close to the line before it: its clip never
        # reaches back past halfway to that line's stamp.
        floor = (prev_t0 + group[0][1]) / 2 if prev_t0 is not None else float('-inf')
        try:
            score(group, floor)
        except Exception:
            if len(group) == 1:
                failures += 1
            else:
                for k, slot in enumerate(group):
                    f = floor if k == 0 else (group[k - 1][1] + slot[1]) / 2
                    try:
                        score([slot], f)
                    except Exception:
                        failures += 1
        prev_t0 = group[-1][1]
        if progress:
            progress(min(99, int(100 * (n + 1) / max(1, len(groups)))))

    def decode(biases):
        per_line, undecided, total = {}, 0, 0
        for job, bias in zip(jobs, biases):
            classes = viterbi(job['logp'] + bias if bias is not None else job['logp'], catch_all)
            times, und = _fill_undecided(classes)
            if times is None:
                continue
            undecided += und
            total += len(times)
            unsure = {}
            for line, _, _ in job['group']:
                per_line[line['index']] = []
            for k, (w, idx) in enumerate(zip(job['words'], job['owner'])):
                s, e = job['start'] + times[2 * k] * SEGMENT, job['start'] + times[2 * k + 1] * SEGMENT
                per_line[idx].append({'word': w, 'start': s, 'end': max(e, s)})
                n, u = unsure.get(idx, (0, 0))
                unsure[idx] = (n + 2, u + (classes[2 * k] is None) + (classes[2 * k + 1] is None))
            # A line the model could place almost none of is left out: its words are spread
            # evenly (and marked estimated) instead of being made up from its neighbours.
            for idx, (n, u) in unsure.items():
                if u > UNSURE_LINE * n:
                    del per_line[idx]
        return per_line, undecided, total

    per_line, undecided, total = decode([None] * len(jobs))
    if prior and per_line:
        stamps = {line['index']: t0 for job in jobs for line, t0, _ in job['group']}
        shifts = [ws[0]['start'] - stamps[i] for i, ws in per_line.items() if ws]
        shift = float(np.median(shifts)) if shifts else 0.0
        stats['shift'] = round(shift, 3)
        stats['shifts'] = shifts
        per_line, undecided, total = decode(slot_prior(jobs, shift, lambda job: job['logp'].shape[1]))
    stats['sections'] = len(jobs)
    stats['timestamps'] = total
    stats['undecided'] = undecided
    # Lines a section could not place (or that failed with it) get one more try on their own short
    # clip, their slot moved by the song's offset: a long clip can blur a line a short one hears.
    shift = stats['shift']
    stats['relined'] = 0
    for line, t0, t1 in slots:
        if line['index'] in per_line:
            continue
        try:
            words = line_words(model, line['text'], language)
            clip, start = clip_for_slot(samples, t0 + shift, t1 + shift, offset)
            if not words or len(clip) < int(MIN_CLIP * RATE):
                raise RuntimeError('nothing to align')
            classes = viterbi(smooth(timestamp_logprobs(model, clip, words, language)), catch_all)
            times, _ = _fill_undecided(classes)
            if times is None or sum(c is None for c in classes) > UNSURE_LINE * len(classes):
                raise RuntimeError('could not be placed')
            per_line[line['index']] = [{'word': w, 'start': start + times[2 * k] * SEGMENT,
                                        'end': start + max(times[2 * k + 1], times[2 * k]) * SEGMENT}
                                       for k, w in enumerate(words)]
            stats['relined'] += 1
        except Exception:
            failures += 1
    return per_line, failures, stats


SHIFT_MIN_LINES = 8     # a whole-song offset needs at least this many lines heard,
SHIFT_MIN = 0.5         # must be at least this big (songs measure up to about ±0.35 s as they are),
SHIFT_AGREE = 0.35      # and most lines must sit this close to it:
SHIFT_SHARE = 0.65      # this share of them.


def clear_offset(shifts):
    """The amount every line stamp is off from the singing, when the evidence is clear: enough
    lines, a big enough median, and most lines agreeing with it (a few misheard lines don't
    matter). Else 0.0. shifts: per line, where its first word was heard minus its stamp."""
    if len(shifts) < SHIFT_MIN_LINES:
        return 0.0
    ordered = sorted(shifts)
    median = ordered[len(ordered) // 2] if len(ordered) % 2 else (ordered[len(ordered) // 2 - 1] + ordered[len(ordered) // 2]) / 2
    if abs(median) < SHIFT_MIN:
        return 0.0
    agree = sum(1 for x in shifts if abs(x - median) <= SHIFT_AGREE)
    return round(median, 2) if agree >= SHIFT_SHARE * len(shifts) else 0.0


# ── Second pass: syllables ────────────────────────────────────────────────────

MIN_WORD = 0.15     # shortest a word may be (seconds): the aligner's 0.08 s steps often leave "a", "in", "to" one step long, or none
WORD_SHARE = 0.6    # ... and at least this share of an average syllable in its line, so slow songs give short words more
MAX_FLOOR = 0.35    # ... but never asking for more than this


def _syllable_count(word):
    import re
    return max(1, len(re.findall(r'[aeiouy]+', word.lower())))


def widen_short_words(lines, spans, min_len=MIN_WORD, share=WORD_SHARE, cap=MAX_FLOOR):
    """Makes every word long enough to be seen and heard, and returns how many grew. Works on the
    finished lines ([{"index", "words": [{"w","t","e"}]}], times from each line's stamp; changed in
    place), each line inside its own slot (0 to spans[index]), so no word ever leaves its line.
    In a line the words are first put in lyric order with no overlaps (a word can never sit inside
    another). Each then gets at least a floor: min_len, or `share` of the line's median syllable
    if that is longer (up to `cap`), less if the line has no room. A short word first takes
    the silence after it, then before it, then borrows from whichever neighbour has the most to
    spare above its own floor; words that are still short (a run of them squeezed together) are
    then spaced out at min_len within the line."""
    grown = 0
    for line in lines:
        ws, room = line.get('words') or [], spans.get(line.get('index'))
        if not ws or room is None or room <= 0:
            continue
        for i, w in enumerate(ws):
            w['t'] = min(max(0.0, w['t']), room)
            if i and w['t'] < ws[i - 1]['e']:
                w['t'] = ws[i - 1]['e']
            w['e'] = min(max(w['e'], w['t']), room)
        before = [w['e'] - w['t'] for w in ws]
        # pace from the median syllable, so one held note at the end doesn't slow the whole line
        pace = sorted((w['e'] - w['t']) / _syllable_count(w['w']) for w in ws)[len(ws) // 2]
        floor = min(max(min_len, share * pace), cap, room / len(ws))
        least = min(min_len, floor)
        spare = lambda v: max(0.0, (v['e'] - v['t']) - floor)
        for i, w in enumerate(ws):
            need = floor - (w['e'] - w['t'])
            if need <= 1e-9:
                continue
            prev = ws[i - 1] if i else None
            nxt = ws[i + 1] if i + 1 < len(ws) else None
            take = min(need, max(0.0, (nxt['t'] if nxt else room) - w['e']))
            w['e'] += take; need -= take
            take = min(need, max(0.0, w['t'] - (prev['e'] if prev else 0.0)))
            w['t'] -= take; need -= take
            for v in sorted((x for x in (prev, nxt) if x), key=spare, reverse=True):
                take = min(need, spare(v))
                if take <= 0:
                    continue
                if v is nxt and abs(v['t'] - w['e']) < 1e-6:
                    v['t'] += take; w['e'] += take; need -= take
                elif v is prev and abs(v['e'] - w['t']) < 1e-6:
                    v['e'] -= take; w['t'] -= take; need -= take
        if any(w['e'] - w['t'] < least - 1e-6 for w in ws):
            # a squeezed run: space it out at the plain minimum, moving as little as possible
            for i, w in enumerate(ws):                     # push later where needed...
                w['t'] = max(w['t'], ws[i - 1]['e'] if i else 0.0)
                w['e'] = max(w['e'], w['t'] + least)
            limit = room
            for w in reversed(ws):                         # ...then pull back inside the line
                w['e'] = min(w['e'], limit)
                w['t'] = max(0.0, min(w['t'], w['e'] - least))
                limit = w['t']
        for w, b in zip(ws, before):
            w['t'], w['e'] = round(w['t'], 2), round(max(w['e'], w['t']), 2)
            grown += (w['e'] - w['t']) > b + 0.005
    return grown


MIN_OVERLAP = 0.5    # the syllable pass must put a word at least half on top of where pass 1 did
MIN_SYLLABLE = 0.03  # shortest syllable kept (seconds)
SYL_SHARE = 0.5      # and no syllable under half of an even share of its word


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
    if not all(w0 + MIN_SYLLABLE <= b <= w1 - MIN_SYLLABLE for b in inner):
        # The syllable pass placed the word a little differently: keep its proportions, inside pass 1's span.
        u0, u1 = unit_times[0][0], max(e for _, e in unit_times)
        overlap = min(u1, w1) - max(u0, w0)
        if u1 - u0 <= 0 or w1 - w0 <= 0 or overlap < MIN_OVERLAP * (w1 - w0):
            return None
        inner = [w0 + (b - u0) / (u1 - u0) * (w1 - w0) for b in inner]
    # The aligner often runs out at a word's end and leaves the last syllable with (almost) no time,
    # so its marker sits on the word's end: give every syllable a fair minimum, inside the word.
    n = len(inner) + 1
    least = min(max(MIN_SYLLABLE, SYL_SHARE * (w1 - w0) / n), (w1 - w0) / n)
    edges = [w0] + list(inner) + [w1]
    for j in range(1, n):
        edges[j] = max(edges[j], edges[j - 1] + least)
    for j in range(n - 1, 0, -1):
        edges[j] = min(edges[j], edges[j + 1] - least)
    return edges[1:-1]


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
